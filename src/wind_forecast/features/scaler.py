"""可序列化的标准化器：仅在训练集上拟合，随模型一起保存以保证推理一致。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wind_forecast.utils.io import load_json, save_json


class StandardScaler:
    def __init__(self, columns: list[str] | None = None):
        self.columns = list(columns or [])
        self.mean_: dict[str, float] = {}
        self.std_: dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> StandardScaler:
        for c in self.columns:
            s = df[c].astype(float)
            std = float(s.std())
            self.mean_[c] = float(s.mean())
            self.std_[c] = std if np.isfinite(std) and std > 1e-8 else 1.0
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in self.columns:
            out[c] = (out[c].astype(float) - self.mean_[c]) / self.std_[c]
        return out

    def save(self, path: Path) -> None:
        save_json({"columns": self.columns, "mean": self.mean_, "std": self.std_}, path)

    @classmethod
    def load(cls, path: Path) -> StandardScaler:
        d = load_json(path)
        obj = cls(d["columns"])
        obj.mean_, obj.std_ = d["mean"], d["std"]
        return obj
