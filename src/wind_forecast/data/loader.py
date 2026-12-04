"""数据集装配：数据接入 -> 质控 -> 重采样 -> 多源对齐 -> 基础特征，输出"建模基础表"。

建模基础表（每行 = 场站 × 时刻，规则网格）包含：
    SCADA 观测（wind_speed / active_power / ambient_temp / scada_wd_*）、限电标志、
    NWP 代理（nwp_*）、SEAS5 距平（seas5_*）、场站静态属性、日历特征、
    p_pu（出力标幺值，作输入）与 target_pu（监督目标，限电/异常时段为 NaN）。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from wind_forecast.config import AppConfig
from wind_forecast.data.preprocess import (
    SCADA_NUMERIC,
    attach_seas5,
    clean_scada,
    interpolate_short_gaps,
    prepare_era5,
    resample_scada,
)
from wind_forecast.data.schema import (
    CURTAIL,
    ERA5_COLUMNS,
    FARM,
    P_PU,
    POWER,
    SCADA_COLUMNS,
    SEAS5_COLUMNS,
    TARGET,
    TIME,
    validate_columns,
)
from wind_forecast.data.sources import DataSource, build_source
from wind_forecast.features.engineering import add_calendar_features
from wind_forecast.logging_utils import get_logger, log_duration

logger = get_logger(__name__)

STATIC_COLUMNS = ["capacity_mw", "hub_height_m", "elevation_m", "lat", "lon", "rated_ws"]


@dataclass
class BaseFrame:
    frame: pd.DataFrame
    farms: pd.DataFrame
    qc_stats: dict[str, dict[str, float]]
    freq: str


def build_base_frame(cfg: AppConfig, freq: str, source: DataSource | None = None) -> BaseFrame:
    d = cfg.data
    source = source or build_source(cfg)
    start, end = d.start_ts, d.end_ts

    with log_duration(logger, f"数据接入 [{d.source}] {len(d.farm_ids)} 场站 {d.start}~{d.end}"):
        farms = source.load_farms()
        unknown = set(d.farm_ids) - set(farms[FARM])
        if unknown:
            raise KeyError(f"台账中不存在的场站: {sorted(unknown)}")
        farms = farms[farms[FARM].isin(d.farm_ids)].reset_index(drop=True)
        scada = source.load_scada(d.farm_ids, start, end)
        era5 = source.load_era5(d.farm_ids, start, end)
        seas5 = source.load_seas5(d.farm_ids, start, end)
        for df, cols, name in ((scada, SCADA_COLUMNS, "SCADA"), (era5, ERA5_COLUMNS, "ERA5"),
                               (seas5, SEAS5_COLUMNS, "SEAS5")):
            validate_columns(df, cols, name)
        logger.info("原始记录数 SCADA=%d ERA5=%d SEAS5=%d", len(scada), len(era5), len(seas5))

    with log_duration(logger, f"清洗与对齐 -> {freq}"):
        scada, qc_stats = clean_scada(scada, farms, d.qc, d.scada_freq, start, end)
        for fid, s in qc_stats.items():
            logger.info("QC %s 缺测率=%.2f%% 风速异常=%d 功率异常=%d 死值=%d 限电占比=%.2f%%", fid,
                        100 * s["missing_ratio"], s["ws_invalid"], s["power_invalid"], s["power_stuck"],
                        100 * s["curtailed_ratio"])
        scada = resample_scada(scada, freq)
        scada = interpolate_short_gaps(scada, SCADA_NUMERIC, d.qc.max_interp_steps)
        met = prepare_era5(era5, freq, start, end, d.nwp_proxy_error_std, cfg.project.seed)
        df = scada.merge(met, on=[FARM, TIME], how="left")
        df = attach_seas5(df, seas5, d.seas5_publication_lag_days)
        df = df.merge(farms[[FARM, *STATIC_COLUMNS]], on=FARM, how="left")

    df[P_PU] = df[POWER] / df["capacity_mw"]
    df[TARGET] = df[P_PU].where(df[CURTAIL] == 0) if d.qc.mask_curtailment else df[P_PU]
    df = add_calendar_features(df).sort_values([FARM, TIME]).reset_index(drop=True)
    logger.info("建模基础表: %d 行 × %d 列，有效目标占比 %.1f%%", len(df), df.shape[1],
                100 * df[TARGET].notna().mean())
    return BaseFrame(df, farms, qc_stats, freq)
