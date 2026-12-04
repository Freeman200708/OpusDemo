"""表格型特征（主要服务 GBDT）。约定：起报时刻 t 的观测已可用，lag k 表示 t-k 步。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wind_forecast.data.schema import FARM, TARGET, TIME


def add_calendar_features(df: pd.DataFrame, time_col: str = TIME) -> pd.DataFrame:
    t = df[time_col].dt
    hour = t.hour + t.minute / 60.0
    doy = t.day_of_year
    return df.assign(
        hour_sin=np.sin(2 * np.pi * hour / 24), hour_cos=np.cos(2 * np.pi * hour / 24),
        doy_sin=np.sin(2 * np.pi * doy / 365.25), doy_cos=np.cos(2 * np.pi * doy / 365.25),
    )


def add_lag_features(df: pd.DataFrame, cols: list[str], lags: list[int]) -> tuple[pd.DataFrame, list[str]]:
    g = df.groupby(FARM, sort=False)
    new = {f"{c}_lag{k}": g[c].shift(k) for c in cols for k in lags}
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1), list(new)


def add_rolling_features(df: pd.DataFrame, cols: list[str], windows: list[int]) -> tuple[pd.DataFrame, list[str]]:
    new = {}
    g = df.groupby(FARM, sort=False)
    for c in cols:
        for w in windows:
            roll = g[c].rolling(w, min_periods=max(1, w // 2))
            new[f"{c}_rmean{w}"] = roll.mean().reset_index(level=0, drop=True)
            new[f"{c}_rstd{w}"] = roll.std().reset_index(level=0, drop=True)
        new[f"{c}_diff1"] = g[c].diff(1)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1), list(new)


def lead_features(df: pd.DataFrame, cols: list[str], h: int) -> pd.DataFrame:
    """t+h 时刻的预报型协变量（NWP），起报时刻即已知。列名不含 h，便于各步模型共享 Schema。"""
    lead = df.groupby(FARM, sort=False)[cols].shift(-h)
    return lead.rename(columns={c: f"{c}_lead" for c in cols})


def future_target(df: pd.DataFrame, h: int) -> pd.Series:
    return df.groupby(FARM, sort=False)[TARGET].shift(-h)
