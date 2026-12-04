"""超短期链路：15min 分辨率、0~4h，LightGBM / XGBoost 直接多步。

特征 = 起报时刻的 SCADA 实况 + 滞后/滚动统计 + 当前 NWP + t+h 时刻 NWP + 日历 + 场站类别。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wind_forecast.data.loader import BaseFrame
from wind_forecast.data.schema import FARM, P_PU, TIME
from wind_forecast.features.engineering import (
    add_lag_features,
    add_rolling_features,
    future_target,
    lead_features,
)
from wind_forecast.features.split import TimeSplit
from wind_forecast.models.gbdt import XY, MultiHorizonGBDT
from wind_forecast.pipelines.base import BasePipeline, to_long

CALENDAR = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]


class UltraShortPipeline(BasePipeline):
    name = "ultra_short"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.model: MultiHorizonGBDT | None = None
        self._cache: tuple[int, pd.DataFrame, list[str]] | None = None

    def _features(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        if self._cache is not None and self._cache[0] == id(frame):
            return self._cache[1], self._cache[2]
        p = self.pcfg
        df, lag_cols = add_lag_features(frame, p.lag_columns, p.lags)
        df, roll_cols = add_rolling_features(df, p.lag_columns, p.rolling_windows)
        df["farm_cat"] = pd.Categorical(df[FARM], categories=sorted(self.cfg.data.farm_ids))
        cols = ["farm_cat", P_PU, *dict.fromkeys(p.current_columns), *lag_cols, *roll_cols, *CALENDAR]
        self._cache = (id(frame), df, cols)
        return df, cols

    def _design(self, df: pd.DataFrame, cols: list[str], h: int, rows: np.ndarray) -> XY:
        X = pd.concat([df.loc[rows, cols], lead_features(df, self.pcfg.lead_columns, h).loc[rows]], axis=1)
        return X, future_target(df, h).loc[rows]

    def _xy_by_horizon(self, df: pd.DataFrame, cols: list[str], rows: np.ndarray) -> dict[int, XY]:
        out = {}
        for h in range(1, self.pcfg.horizon + 1):
            X, y = self._design(df, cols, h, rows)
            ok = y.notna().to_numpy()
            out[h] = (X.loc[ok], y.loc[ok])
        return out

    def fit(self, base: BaseFrame, split: TimeSplit, run_dir: Path) -> np.ndarray:
        df, cols = self._features(base.frame)
        part = split.assign(df[TIME], self.horizon_delta)
        train = self._xy_by_horizon(df, cols, part == "train")
        val = self._xy_by_horizon(df, cols, part == "val")
        self.logger.info("特征数=%d（基础 %d + NWP 前瞻 %d），h=1 训练样本=%d",
                         train[1][0].shape[1], len(cols), len(self.pcfg.lead_columns), len(train[1][0]))

        p = self.pcfg
        self.model = MultiHorizonGBDT(p.model, p.gbdt, p.horizon, self.cfg.project.seed).fit(train, val)
        self.model.save(run_dir / "model.joblib")
        imp = self.model.feature_importance()
        imp.to_csv(run_dir / "feature_importance.csv", index=False)
        self.logger.info("Top10 特征: %s", ", ".join(imp["feature"].head(10)))
        return df.loc[part == "test", TIME].unique()

    def predict_at(self, base: BaseFrame, issue_times: np.ndarray) -> pd.DataFrame:
        df, cols = self._features(base.frame)
        rows = df[TIME].isin(pd.DatetimeIndex(issue_times)).to_numpy()
        X, Y = {}, []
        for h in range(1, self.pcfg.horizon + 1):
            X[h], y = self._design(df, cols, h, rows)
            Y.append(y.to_numpy())
        y_pred = self.model.predict(X)
        return to_long(df.loc[rows, TIME].to_numpy(), df.loc[rows, FARM].to_numpy(), np.column_stack(Y), y_pred,
                       self.step)

    def load_artifacts(self, run_dir: Path) -> None:
        self.model = MultiHorizonGBDT.load(run_dir / "model.joblib")
