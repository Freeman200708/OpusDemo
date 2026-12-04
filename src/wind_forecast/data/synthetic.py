"""按真实数据 Schema 合成 SCADA / ERA5 / SEAS5（演示用，替代受限的真实数据）。

物理链路：ERA5 100m 风矢量（天气尺度 AR 过程 + 季节/日变化）
    -> 插值到 10min、轮毂高度切变修正、叠加中尺度误差与湍流
    -> 空气密度修正 + 功率曲线 + 可用率 -> 场站出力
    -> 注入限电、缺测、死值、离群点等真实 SCADA 常见问题。
SEAS5 由 ERA5 真实月距平 + 随预见期增大的误差构造，具备有限技巧。
所有随机性由 (seed, farm_id, 数据类型) 派生，结果完全可复现。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from wind_forecast.config import SyntheticConfig
from wind_forecast.data.schema import CURTAIL, FARM, POWER, TEMP, TIME, WD, WS
from wind_forecast.physics import air_density, power_curve, wind_direction_from
from wind_forecast.utils.seed import derived_rng

# (省份, 纬度, 经度, 平均海拔m)
_PROVINCES = [
    ("内蒙古", 41.5, 111.0, 1300), ("新疆", 44.0, 87.0, 900), ("甘肃", 39.5, 98.0, 1600),
    ("河北", 41.0, 115.0, 1400), ("宁夏", 37.5, 106.0, 1500), ("山西", 39.0, 112.5, 1600),
    ("吉林", 44.5, 124.0, 250), ("黑龙江", 46.5, 127.0, 300), ("辽宁", 42.0, 122.0, 200),
    ("山东", 37.0, 119.5, 100), ("云南", 25.5, 102.5, 2200), ("江苏", 33.5, 120.5, 10),
]


def _ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    """单位方差平稳 AR(1) 序列。"""
    eps = rng.standard_normal(n) * np.sqrt(1.0 - phi**2)
    x0 = rng.standard_normal()
    y, _ = lfilter([1.0], [1.0, -phi], eps, zi=[phi * x0])
    return y


def generate_farm_registry(n_farms: int, seed: int) -> pd.DataFrame:
    rng = derived_rng(seed, "registry")
    rows = []
    for i in range(n_farms):
        prov, lat0, lon0, elev0 = _PROVINCES[i % len(_PROVINCES)]
        fid = f"WF{i + 1:03d}"
        rows.append({
            FARM: fid,
            "farm_name": f"天润{prov}{i + 1:03d}风电场",
            "province": prov,
            "lat": round(lat0 + rng.uniform(-1.5, 1.5), 4),
            "lon": round(lon0 + rng.uniform(-2.0, 2.0), 4),
            "capacity_mw": float(rng.choice([49.5, 99.0, 100.0, 148.5, 200.0])),
            "hub_height_m": float(rng.choice([80, 90, 100, 110, 120])),
            "elevation_m": round(max(0.0, elev0 + rng.uniform(-300, 300)), 1),
            "rated_ws": round(rng.uniform(10.5, 12.5), 2),
            "cut_in_ws": 3.0,
            "cut_out_ws": float(rng.choice([20.0, 25.0])),
            "design_mean_ws": round(rng.uniform(5.8, 8.5), 2),
            "prevailing_dir_deg": round(rng.uniform(260, 360) % 360, 1),
        })
    return pd.DataFrame(rows)


def _ws_climatology(farm: pd.Series, times: pd.DatetimeIndex) -> np.ndarray:
    """100m 风速气候态：设计风速 × 季节因子(春季大) × 日变化因子(夜间大)。"""
    doy = times.day_of_year.to_numpy()
    hour = times.hour.to_numpy()
    base = farm["design_mean_ws"] * (100.0 / farm["hub_height_m"]) ** 0.14
    seasonal = 1.0 + 0.15 * np.cos(2 * np.pi * (doy - 90) / 365.25)
    diurnal = 1.0 + 0.08 * np.cos(2 * np.pi * (hour - 22) / 24)
    return base * seasonal * diurnal


def _t2m_climatology(farm: pd.Series, times: pd.DatetimeIndex) -> np.ndarray:
    doy = times.day_of_year.to_numpy()
    hour = times.hour.to_numpy()
    t_mean = 288.15 - 0.6 * (farm["lat"] - 30.0) - 6.5e-3 * farm["elevation_m"]
    return t_mean + 14.0 * np.sin(2 * np.pi * (doy - 105) / 365.25) + 5.0 * np.cos(2 * np.pi * (hour - 15) / 24)


def generate_era5(farm: pd.Series, start: pd.Timestamp, end: pd.Timestamp, seed: int) -> pd.DataFrame:
    times = pd.date_range(start, end, freq="1h", inclusive="left")
    n = len(times)
    rng = derived_rng(seed, farm[FARM], "era5")

    # 风矢量 = 主导风向分量 + 天气尺度(~33h) + 中尺度(~5h) 扰动
    theta = np.radians(farm["prevailing_dir_deg"])
    a1 = _ar1(n, 0.97, rng) + 0.35 * _ar1(n, 0.8, rng)
    a2 = _ar1(n, 0.97, rng) + 0.35 * _ar1(n, 0.8, rng)
    u = 0.8 * -np.sin(theta) + a1
    v = 0.8 * -np.cos(theta) + a2
    r = np.hypot(u, v)
    slow = _ar1(n, 0.9995, rng)  # 季节内低频距平（SEAS5 的可预报信号）
    ws100 = np.clip(_ws_climatology(farm, times) * (1.0 + 0.08 * slow) * r / r.mean(), 0.1, None)
    u100, v100 = ws100 * u / r, ws100 * v / r

    alpha = 0.16 + 0.06 * np.cos(2 * np.pi * (times.hour.to_numpy() - 2) / 24)
    reduction = (10.0 / 100.0) ** alpha
    doy = times.day_of_year.to_numpy()
    t2m = _t2m_climatology(farm, times) + 2.0 * _ar1(n, 0.999, rng) + 1.0 * _ar1(n, 0.9, rng)
    sp = (101325.0 * np.exp(-farm["elevation_m"] / 8434.0)
          + 400.0 * np.cos(2 * np.pi * (doy - 15) / 365.25) + 600.0 * _ar1(n, 0.98, rng))
    return pd.DataFrame({
        TIME: times, FARM: farm[FARM],
        "u100": u100, "v100": v100, "u10": u100 * reduction, "v10": v100 * reduction,
        "t2m": t2m, "sp": sp,
    })


def generate_scada(farm: pd.Series, era5: pd.DataFrame, seed: int, cfg: SyntheticConfig,
                   freq: str = "10min") -> pd.DataFrame:
    rng = derived_rng(seed, farm[FARM], "scada")
    t0 = era5[TIME].iloc[0]
    times = pd.date_range(t0, era5[TIME].iloc[-1] + pd.Timedelta("1h"), freq=freq, inclusive="left")
    n = len(times)
    x_src = (era5[TIME] - t0).dt.total_seconds().to_numpy()
    x_dst = (times - t0).total_seconds().to_numpy()
    interp = {c: np.interp(x_dst, x_src, era5[c].to_numpy()) for c in ("u100", "v100", "t2m", "sp")}

    ws100 = np.hypot(interp["u100"], interp["v100"])
    meso_err = 0.10 * _ar1(n, 0.985, rng)   # ERA5 无法解析的中尺度偏差（~11h 记忆）
    turbulence = 0.05 * _ar1(n, 0.7, rng)
    local_bias = rng.uniform(0.93, 1.07)
    ws_hub = np.clip(ws100 * (farm["hub_height_m"] / 100.0) ** 0.14 * local_bias
                     * (1.0 + meso_err + turbulence), 0.0, None)
    wd = np.mod(wind_direction_from(interp["u100"], interp["v100"]) + 5.0 * rng.standard_normal(n), 360)

    rho = air_density(interp["sp"], interp["t2m"])
    ws_eq = ws_hub * (rho / 1.225) ** (1.0 / 3.0)
    curve = power_curve(ws_eq, farm["cut_in_ws"], farm["rated_ws"], farm["cut_out_ws"])
    availability = np.clip(0.97 + 0.03 * _ar1(n, 0.999, rng), 0.85, 1.0)
    cap = farm["capacity_mw"]
    power = np.clip(cap * curve * availability * (1 + 0.015 * rng.standard_normal(n)), 0.0, cap)

    # 调度限电：按月泊松发生，每次 2~12h，限值 30%~70% 装机
    flag = np.zeros(n, dtype=np.int8)
    steps_per_month = int(pd.Timedelta("30D") / pd.Timedelta(freq))
    for _ in range(rng.poisson(cfg.curtailment_events_per_month * n / steps_per_month)):
        s = int(rng.integers(0, n))
        e = min(n, s + int(rng.integers(12, 73)))
        power[s:e] = np.minimum(power[s:e], rng.uniform(0.3, 0.7) * cap)
        flag[s:e] = 1

    df = pd.DataFrame({
        TIME: times, FARM: farm[FARM],
        WS: ws_hub * (1 + 0.02 * rng.standard_normal(n)),
        WD: wd,
        POWER: power,
        TEMP: interp["t2m"] - 273.15 + 0.5 * rng.standard_normal(n),
        CURTAIL: flag,
    })
    return _inject_anomalies(df, cap, cfg, rng)


def _inject_anomalies(df: pd.DataFrame, cap: float, cfg: SyntheticConfig,
                      rng: np.random.Generator) -> pd.DataFrame:
    n = len(df)
    drop_mask = np.zeros(n, dtype=bool)
    budget = int(cfg.missing_rate * n)
    while budget > 0:  # 通讯中断：一半置 NaN，一半整行缺失
        length = int(min(budget, rng.integers(1, 37)))
        s = int(rng.integers(0, max(1, n - length)))
        if rng.random() < 0.5:
            df.loc[s:s + length - 1, [WS, WD, POWER, TEMP]] = np.nan
        else:
            drop_mask[s:s + length] = True
        budget -= length

    power = df[POWER].to_numpy().copy()
    ws = df[WS].to_numpy().copy()
    for _ in range(max(1, int(cfg.outlier_rate * n / 20))):  # 死值
        s = int(rng.integers(0, n - 30))
        if power[s] > 0:
            power[s:s + int(rng.integers(12, 25))] = power[s]
    idx = rng.choice(n, size=int(cfg.outlier_rate * n), replace=False)  # 离群点
    half = len(idx) // 2
    power[idx[:half]] = -0.2 * cap
    ws[idx[half:]] = 99.0
    df[POWER] = power
    df[WS] = ws
    return df.loc[~drop_mask].reset_index(drop=True)


def generate_seas5(farm: pd.Series, era5: pd.DataFrame, seed: int, n_leads: int = 6) -> pd.DataFrame:
    rng = derived_rng(seed, farm[FARM], "seas5")
    times = pd.DatetimeIndex(era5[TIME])
    monthly = pd.DataFrame({
        "ws": np.hypot(era5["u100"], era5["v100"]).to_numpy(),
        "ws_clim": _ws_climatology(farm, times),
        "t": era5["t2m"].to_numpy(),
        "t_clim": _t2m_climatology(farm, times),
    }, index=times.to_period("M")).groupby(level=0).mean()
    true_ws = monthly["ws"] / monthly["ws_clim"] - 1.0
    true_t = monthly["t"] - monthly["t_clim"]

    rows = []
    for issue in pd.period_range(monthly.index[0] - 1, monthly.index[-1], freq="M"):
        for lead in range(1, n_leads + 1):
            target = issue + (lead - 1)
            if target not in monthly.index:
                continue
            skill = max(0.0, 0.8 - 0.12 * (lead - 1))
            ws_noise = 0.02 + 0.008 * lead
            rows.append({
                FARM: farm[FARM],
                "issue_time": issue.to_timestamp(),
                "lead_month": lead,
                "ws100_anom": skill * true_ws[target] + rng.normal(0, ws_noise),
                "t2m_anom": skill * true_t[target] + rng.normal(0, 0.3 + 0.1 * lead),
                "ws100_spread": 1.5 * ws_noise,
            })
    return pd.DataFrame(rows)
