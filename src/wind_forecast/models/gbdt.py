"""超短期 GBDT：直接多步（Direct）策略，每个预见步 h 训练一个独立回归器。

相比递归策略无误差累积；各步模型可并行训练/推理，单步推理为毫秒级，满足 15min 滚动时效。
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from wind_forecast.config import GBDTParams
from wind_forecast.logging_utils import get_logger

logger = get_logger(__name__)

XY = tuple[pd.DataFrame, pd.Series]


def _make_regressor(backend: str, p: GBDTParams, seed: int):
    if backend == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            objective="regression", n_estimators=p.n_estimators, learning_rate=p.learning_rate,
            num_leaves=p.num_leaves, max_depth=p.max_depth, min_child_samples=p.min_child_samples,
            subsample=p.subsample, subsample_freq=1, colsample_bytree=p.colsample_bytree,
            reg_lambda=p.reg_lambda, random_state=seed, n_jobs=p.n_jobs, verbose=-1,
        )
    if backend == "xgboost":
        import xgboost as xgb

        return xgb.XGBRegressor(
            n_estimators=p.n_estimators, learning_rate=p.learning_rate,
            max_depth=6 if p.max_depth <= 0 else p.max_depth, min_child_weight=max(1, p.min_child_samples // 10),
            subsample=p.subsample, colsample_bytree=p.colsample_bytree, reg_lambda=p.reg_lambda,
            tree_method="hist", enable_categorical=True, early_stopping_rounds=p.early_stopping_rounds,
            random_state=seed, n_jobs=p.n_jobs,
        )
    raise ValueError(f"未知 GBDT 后端: {backend}")


class MultiHorizonGBDT:
    def __init__(self, backend: str, params: GBDTParams, horizon: int, seed: int = 42):
        self.backend = backend
        self.params = params
        self.horizon = horizon
        self.seed = seed
        self.models: dict[int, object] = {}
        self.feature_names: list[str] = []

    def fit(self, train: Mapping[int, XY], val: Mapping[int, XY]) -> MultiHorizonGBDT:
        for h in range(1, self.horizon + 1):
            (xt, yt), (xv, yv) = train[h], val[h]
            model = _make_regressor(self.backend, self.params, self.seed + h)
            if self.backend == "lightgbm":
                import lightgbm as lgb

                eval_kw = ({"eval_X": (xv,), "eval_y": (yv,)}
                           if "eval_X" in inspect.signature(model.fit).parameters else {"eval_set": [(xv, yv)]})
                model.fit(xt, yt, callbacks=[lgb.early_stopping(self.params.early_stopping_rounds, verbose=False)],
                          **eval_kw)
                best = model.best_iteration_
            else:
                model.fit(xt, yt, eval_set=[(xv, yv)], verbose=False)
                best = model.best_iteration
            self.models[h] = model
            logger.info("  h=%2d  train=%d val=%d best_iter=%s", h, len(xt), len(xv), best)
        self.feature_names = list(train[1][0].columns)
        return self

    def predict(self, X: Mapping[int, pd.DataFrame]) -> np.ndarray:
        """X[h] 为第 h 步的特征表（各步行数一致、行序对应同一批起报时刻），返回 (N, H)。"""
        return np.column_stack([self.models[h].predict(X[h]) for h in range(1, self.horizon + 1)])

    def feature_importance(self) -> pd.DataFrame:
        imp = np.mean([m.feature_importances_ for m in self.models.values()], axis=0)
        return (pd.DataFrame({"feature": self.feature_names, "importance": imp})
                .sort_values("importance", ascending=False).reset_index(drop=True))

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> MultiHorizonGBDT:
        return joblib.load(path)
