"""按时间顺序切分训练/验证/测试集（所有场站共用同一组时间切点）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wind_forecast.config import SplitConfig


@dataclass(frozen=True)
class TimeSplit:
    start: pd.Timestamp
    train_end: pd.Timestamp
    val_end: pd.Timestamp
    end: pd.Timestamp

    @classmethod
    def from_config(cls, start: pd.Timestamp, end: pd.Timestamp, cfg: SplitConfig, freq: str) -> TimeSplit:
        span = end - start
        train_end = (start + span * cfg.train_ratio).floor(freq)
        val_end = (start + span * (cfg.train_ratio + cfg.val_ratio)).floor(freq)
        return cls(start, train_end, val_end, end)

    def assign(self, issue_times: np.ndarray | pd.Series, horizon: pd.Timedelta) -> np.ndarray:
        """按起报时刻分配样本归属；目标窗口跨越切点的样本标为 'gap' 并丢弃，避免泄露。"""
        t = pd.to_datetime(pd.Series(issue_times)).to_numpy()
        t_end = t + horizon.to_timedelta64()
        tr, ve, end = self.train_end.to_datetime64(), self.val_end.to_datetime64(), self.end.to_datetime64()
        out = np.full(len(t), "gap", dtype=object)
        out[t_end <= tr] = "train"
        out[(t >= tr) & (t_end <= ve)] = "val"
        out[(t >= ve) & (t_end < end)] = "test"
        return out

    def describe(self) -> dict[str, str]:
        return {"train": f"[{self.start}, {self.train_end})", "val": f"[{self.train_end}, {self.val_end})",
                "test": f"[{self.val_end}, {self.end})"}
