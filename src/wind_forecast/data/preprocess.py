"""数据清洗与时空对齐：SCADA 质控、重采样、短缺测插值；ERA5 派生量与 NWP 代理；SEAS5 防泄露对齐。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wind_forecast.config import QCConfig
from wind_forecast.data.schema import CURTAIL, FARM, POWER, TEMP, TIME, WD, WS
from wind_forecast.data.synthetic import _ar1
from wind_forecast.physics import air_density, shear_exponent, wind_direction_from
from wind_forecast.utils.seed import derived_rng

SCADA_NUMERIC = [WS, POWER, TEMP, "scada_wd_sin", "scada_wd_cos"]
NWP_COLUMNS = ["nwp_ws100", "nwp_ws10", "nwp_wd_sin", "nwp_wd_cos", "nwp_rho", "nwp_shear", "nwp_t2m"]
SEAS5_FEATURES = ["seas5_ws100_anom", "seas5_t2m_anom", "seas5_ws100_spread"]


def make_grid(start: pd.Timestamp, end: pd.Timestamp, freq: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq=freq, inclusive="left", name=TIME).as_unit("ns")


def _run_lengths(mask: pd.Series) -> pd.Series:
    """每个元素所在连续 True 段的长度（False 处为 0）。"""
    grp = mask.ne(mask.shift()).cumsum()
    return mask.groupby(grp).transform("size").where(mask, 0)


def clean_scada(scada: pd.DataFrame, farms: pd.DataFrame, qc: QCConfig, freq: str,
                start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """规则化时间网格 + 物理范围/死值质控。返回清洗后数据与逐场站质控统计。"""
    cap_map = farms.set_index(FARM)["capacity_mw"]
    grid = make_grid(start, end, freq)
    out, stats = [], {}
    for fid, g in scada.groupby(FARM, sort=True):
        g = g.drop_duplicates(TIME).set_index(TIME).sort_index()
        g.index = g.index.as_unit("ns")
        g = g.reindex(grid)
        g[FARM] = fid
        cap = float(cap_map[fid])
        n_missing_rows = int(g[POWER].isna().sum())

        bad_ws = (g[WS] < 0) | (g[WS] > qc.max_wind_speed)
        g.loc[bad_ws, [WS, WD]] = np.nan

        pu = g[POWER] / cap
        bad_p = (pu < qc.min_power_pu) | (pu > qc.max_power_pu)
        g.loc[bad_p, POWER] = np.nan
        g[POWER] = g[POWER].clip(0.0, cap)

        g[CURTAIL] = g[CURTAIL].fillna(0).astype("int8")
        same = g[POWER].diff().eq(0) | g[POWER].diff(-1).eq(0)
        stuck = (_run_lengths(same) >= qc.stuck_steps) & (g[POWER] > 0) & (g[CURTAIL] == 0)
        g.loc[stuck, POWER] = np.nan

        rad = np.radians(g[WD])
        g["scada_wd_sin"], g["scada_wd_cos"] = np.sin(rad), np.cos(rad)
        stats[fid] = {
            "rows": len(g),
            "missing_ratio": n_missing_rows / len(g),
            "ws_invalid": int(bad_ws.sum()),
            "power_invalid": int(bad_p.sum()),
            "power_stuck": int(stuck.sum()),
            "curtailed_ratio": float(g[CURTAIL].mean()),
        }
        out.append(g.drop(columns=[WD]).reset_index())
    return pd.concat(out, ignore_index=True), stats


def resample_scada(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """降采样到建模分辨率：数值取均值，限电标志取最大值（区间内任一时刻限电即视为限电）。"""
    out = []
    for fid, g in df.groupby(FARM, sort=True):
        g = g.set_index(TIME)
        r = g[SCADA_NUMERIC].resample(freq).mean()
        r[CURTAIL] = g[CURTAIL].resample(freq).max().fillna(0).astype("int8")
        r[FARM] = fid
        out.append(r.reset_index())
    return pd.concat(out, ignore_index=True)


def interpolate_short_gaps(df: pd.DataFrame, cols: list[str], max_steps: int) -> pd.DataFrame:
    """只填补长度 <= max_steps 的内部缺口；长缺口保持 NaN，交由下游样本筛选处理。"""
    if max_steps <= 0:
        return df
    df = df.copy()
    for _, idx in df.groupby(FARM, sort=False).groups.items():
        block = df.loc[idx, cols]
        filled = block.interpolate(method="linear", limit_area="inside")
        for c in cols:
            short = _run_lengths(block[c].isna()) <= max_steps
            df.loc[idx, c] = block[c].where(~short, filled[c])
    return df


def prepare_era5(era5: pd.DataFrame, freq: str, start: pd.Timestamp, end: pd.Timestamp,
                 nwp_error_std: float, seed: int) -> pd.DataFrame:
    """ERA5 派生量（风速/风向/切变/空气密度）+ NWP 代理误差 + 插值到建模网格。

    ERA5 是"事后"再分析，直接当未来预报会高估可预报性；因此叠加与预报误差统计特性
    相近的相对误差（AR(1), 逐时相关），作为 NWP 代理。生产环境可替换为真实 NWP。
    """
    grid = make_grid(start, end, freq)
    out = []
    for fid, g in era5.groupby(FARM, sort=True):
        g = g.drop_duplicates(TIME).set_index(TIME).sort_index()
        g.index = g.index.as_unit("ns")
        rng = derived_rng(seed, fid, "nwp_error")
        n = len(g)
        err = nwp_error_std * _ar1(n, 0.95, rng)
        dir_err = 10.0 * _ar1(n, 0.95, rng)
        ws100 = np.hypot(g["u100"], g["v100"]).to_numpy()
        ws10 = np.hypot(g["u10"], g["v10"]).to_numpy()
        wd = np.radians(wind_direction_from(g["u100"].to_numpy(), g["v100"].to_numpy()) + dir_err)
        met = pd.DataFrame({
            "nwp_ws100": np.clip(ws100 * (1 + err), 0, None),
            "nwp_ws10": np.clip(ws10 * (1 + err), 0, None),
            "nwp_wd_sin": np.sin(wd),
            "nwp_wd_cos": np.cos(wd),
            "nwp_rho": air_density(g["sp"].to_numpy(), g["t2m"].to_numpy()),
            "nwp_shear": shear_exponent(ws100, ws10),
            "nwp_t2m": g["t2m"].to_numpy() - 273.15,
        }, index=g.index)
        met = met.reindex(met.index.union(grid)).interpolate(method="time").reindex(grid).ffill().bfill()
        met[FARM] = fid
        out.append(met.reset_index())
    return pd.concat(out, ignore_index=True)


def attach_seas5(df: pd.DataFrame, seas5: pd.DataFrame, publication_lag_days: int) -> pd.DataFrame:
    """为每个时刻匹配"当时已发布"的最新一期 SEAS5 对应目标月的预报。

    起报月 = (t - 发布延迟) 所在月；预见期 lead = 目标月 - 起报月 + 1。
    """
    t = df[TIME]
    issue = (t - pd.Timedelta(days=publication_lag_days)).dt.to_period("M").dt.to_timestamp()
    lead = (t.dt.year - issue.dt.year) * 12 + (t.dt.month - issue.dt.month) + 1
    key = pd.DataFrame({FARM: df[FARM].to_numpy(), "issue_time": issue.astype("datetime64[ns]").to_numpy(),
                        "lead_month": lead.to_numpy()})
    s = seas5.assign(issue_time=seas5["issue_time"].astype("datetime64[ns]"))
    s = s.rename(columns={"ws100_anom": "seas5_ws100_anom", "t2m_anom": "seas5_t2m_anom",
                          "ws100_spread": "seas5_ws100_spread"})
    merged = key.merge(s, on=[FARM, "issue_time", "lead_month"], how="left")
    df = df.copy()
    for c in SEAS5_FEATURES:
        df[c] = merged[c].fillna(0.0).to_numpy()
    return df
