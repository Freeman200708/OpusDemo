"""滑动窗口样本构造（服务序列/融合模型）。

以起报时刻 t（第 i 行）为锚点：
    * past_cols   取 [t-L+1, t]，未来段补 0（未来不可观测）
    * future_cols 取 [t-L+1, t+H]（NWP / SEAS5 / 日历等起报时已知的协变量）
    * static_cols 在整个序列上广播
    * 目标 y      取 (t, t+H] 共 H 步
无 future/static 列时序列长度为 L，否则为 L+H 并追加一列 is_future 指示位。
窗口严格在单场站内构造，不会跨场站拼接。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from wind_forecast.data.schema import FARM, TIME


@dataclass
class WindowedDataset:
    X: np.ndarray            # (N, T, F) float32
    y: np.ndarray            # (N, H)    float32，NaN 表示该步无有效监督
    issue_times: np.ndarray  # (N,) datetime64[ns]
    farm_ids: np.ndarray     # (N,)
    feature_names: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.X)

    def subset(self, mask: np.ndarray) -> WindowedDataset:
        return WindowedDataset(self.X[mask], self.y[mask], self.issue_times[mask], self.farm_ids[mask],
                               self.feature_names)


def make_windows(
    df: pd.DataFrame,
    past_cols: list[str],
    target_col: str,
    lookback: int,
    horizon: int,
    stride: int = 1,
    future_cols: list[str] | None = None,
    static_cols: list[str] | None = None,
    max_missing_ratio: float = 1.0,
    issue_times: list[pd.Timestamp] | None = None,
    require_target: bool = True,
) -> WindowedDataset:
    future_cols, static_cols = list(future_cols or []), list(static_cols or [])
    with_future = bool(future_cols or static_cols)
    seq_len = lookback + horizon if with_future else lookback
    names = past_cols + future_cols + static_cols + (["is_future"] if with_future else [])
    wanted = None if issue_times is None else pd.DatetimeIndex(issue_times).as_unit("ns")

    xs, ys, ts, fs = [], [], [], []
    for fid, g in df.groupby(FARM, sort=True):
        g = g.sort_values(TIME)
        n = len(g)
        if n < lookback + horizon:
            continue
        times = g[TIME].to_numpy().astype("datetime64[ns]")
        origins = np.arange(lookback - 1, n - horizon)
        if wanted is None:
            origins = origins[::stride]
        else:
            origins = origins[np.isin(times[origins], wanted.to_numpy())]
        if len(origins) == 0:
            continue

        past = g[past_cols].to_numpy(np.float32)
        row_nan = np.isnan(past).any(axis=1).astype(np.float32)
        miss = sliding_window_view(row_nan, lookback).mean(axis=1)[origins - lookback + 1]
        tgt = g[target_col].to_numpy(np.float32)
        y = sliding_window_view(tgt[1:], horizon)[origins]

        keep = miss <= max_missing_ratio
        if require_target:
            keep &= ~np.isnan(y).all(axis=1)
        origins, y = origins[keep], y[keep]
        if len(origins) == 0:
            continue

        starts = origins - lookback + 1
        past_win = sliding_window_view(past, lookback, axis=0)[starts].transpose(0, 2, 1)
        if with_future:
            parts = [np.concatenate([past_win, np.zeros((len(starts), horizon, len(past_cols)), np.float32)], 1)]
            if future_cols:
                fut = g[future_cols].to_numpy(np.float32)
                parts.append(sliding_window_view(fut, seq_len, axis=0)[starts].transpose(0, 2, 1))
            if static_cols:
                static = g[static_cols].iloc[0].to_numpy(np.float32)
                parts.append(np.broadcast_to(static, (len(starts), seq_len, len(static_cols))))
            flag = np.r_[np.zeros(lookback), np.ones(horizon)].astype(np.float32)
            parts.append(np.broadcast_to(flag[None, :, None], (len(starts), seq_len, 1)))
            x = np.concatenate(parts, axis=2)
        else:
            x = np.ascontiguousarray(past_win)

        xs.append(np.nan_to_num(x, nan=0.0))
        ys.append(y.astype(np.float32))
        ts.append(times[origins])
        fs.append(np.full(len(origins), fid, dtype=object))

    if not xs:
        return WindowedDataset(np.empty((0, seq_len, len(names)), np.float32), np.empty((0, horizon), np.float32),
                               np.empty(0, "datetime64[ns]"), np.empty(0, object), names)
    return WindowedDataset(np.concatenate(xs).astype(np.float32), np.concatenate(ys), np.concatenate(ts),
                           np.concatenate(fs), names)
