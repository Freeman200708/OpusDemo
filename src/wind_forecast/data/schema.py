"""数据契约：各数据源的字段定义。真实数据接入时只需对齐这些列名与单位。"""

from __future__ import annotations

import pandas as pd

TIME = "time"
FARM = "farm_id"

# 场站台账（静态属性）
FARM_COLUMNS = [
    FARM, "farm_name", "province", "lat", "lon", "capacity_mw", "hub_height_m", "elevation_m",
    "rated_ws", "cut_in_ws", "cut_out_ws", "design_mean_ws", "prevailing_dir_deg",
]

# SCADA（场站级聚合，10min）
WS = "wind_speed"            # m/s，轮毂高度测风（机舱风速场站均值）
WD = "wind_direction"        # deg，来向
POWER = "active_power"       # MW，并网点有功
TEMP = "ambient_temp"        # ℃
CURTAIL = "curtailment_flag" # 0/1，调度限电标志
SCADA_COLUMNS = [TIME, FARM, WS, WD, POWER, TEMP, CURTAIL]

# ERA5（场站最近格点插值，1h）：100m/10m 风矢量 m/s、2m 气温 K、地面气压 Pa
ERA5_COLUMNS = [TIME, FARM, "u100", "v100", "u10", "v10", "t2m", "sp"]

# SEAS5（月尺度季节预报，集合平均距平）
SEAS5_COLUMNS = [FARM, "issue_time", "lead_month", "ws100_anom", "t2m_anom", "ws100_spread"]

# 派生列
P_PU = "p_pu"                # 出力标幺值 = active_power / capacity
TARGET = "target_pu"         # 监督目标（限电/异常时段为 NaN）


def validate_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} 缺少必要字段: {missing}")
