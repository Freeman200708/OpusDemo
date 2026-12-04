"""深度学习链路：短期（LSTM/GRU/TCN）与多特征融合（CNN-LSTM/Transformer）。

二者共享"标准化 -> 滑窗 -> 训练 -> 推理"流程，差异仅在窗口规格（见 window_spec）：
    短期  : 仅历史段 L=168h，输入 (B, L, F)
    融合  : 历史段 L=72h + 未来段 H=48h，输入 (B, L+H, F)，含 NWP/SEAS5/静态属性
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wind_forecast.data.loader import BaseFrame
from wind_forecast.data.schema import TARGET, TIME
from wind_forecast.features.scaler import StandardScaler
from wind_forecast.features.split import TimeSplit
from wind_forecast.features.windowing import WindowedDataset, make_windows
from wind_forecast.models.registry import build_kwargs
from wind_forecast.models.trainer import TorchForecaster
from wind_forecast.pipelines.base import BasePipeline, to_long
from wind_forecast.utils.io import save_json


class _TorchPipeline(BasePipeline):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.model: TorchForecaster | None = None
        self.scaler: StandardScaler | None = None

    def window_spec(self) -> tuple[list[str], list[str], list[str]]:
        """返回 (past_features, future_features, static_features)。"""
        raise NotImplementedError

    def _windows(self, frame: pd.DataFrame, **kwargs) -> WindowedDataset:
        past, future, static = self.window_spec()
        p = self.pcfg
        return make_windows(self.scaler.transform(frame), past, TARGET, p.lookback, p.horizon,
                            future_cols=future, static_cols=static, **kwargs)

    def fit(self, base: BaseFrame, split: TimeSplit, run_dir: Path) -> np.ndarray:
        p, frame = self.pcfg, base.frame
        cols = list(dict.fromkeys(sum(self.window_spec(), [])))
        self.scaler = StandardScaler(cols).fit(frame.loc[frame[TIME] < split.train_end])

        ds = self._windows(frame, stride=p.stride, max_missing_ratio=p.max_missing_ratio)
        part = split.assign(ds.issue_times, self.horizon_delta)
        train, val = ds.subset(part == "train"), ds.subset(part == "val")
        self.logger.info("滑窗样本: 总计=%d train=%d val=%d test=%d，单样本形状 %s，特征=%s", len(ds), len(train),
                         len(val), int((part == "test").sum()), tuple(ds.X.shape[1:]), ds.feature_names)

        self.model = TorchForecaster(p.model, ds.X.shape[2], p.horizon, build_kwargs(p.model, p.net), p.train,
                                     self.cfg.project.seed)
        rf = getattr(self.model.model, "receptive_field", None)
        if rf is not None and rf < ds.X.shape[1]:
            self.logger.warning("TCN 感受野 %d < 序列长度 %d，可增加 tcn_channels 层数", rf, ds.X.shape[1])
        self.model.fit(train, val)

        self.model.save(run_dir / "model.pt")
        self.scaler.save(run_dir / "scaler.json")
        save_json({"feature_names": ds.feature_names, "seq_len": ds.X.shape[1]}, run_dir / "window_spec.json")
        pd.DataFrame(self.model.history).to_csv(run_dir / "training_history.csv", index=False)
        return np.unique(ds.issue_times[part == "test"])

    def predict_at(self, base: BaseFrame, issue_times: np.ndarray) -> pd.DataFrame:
        ds = self._windows(base.frame, issue_times=list(pd.DatetimeIndex(issue_times)), require_target=False)
        if len(ds) == 0:
            raise ValueError("给定起报时刻无法构造完整窗口（历史长度或未来 NWP 覆盖不足）")
        return to_long(ds.issue_times, ds.farm_ids, ds.y, self.model.predict(ds.X), self.step)

    def load_artifacts(self, run_dir: Path) -> None:
        self.model = TorchForecaster.load(run_dir / "model.pt")
        self.scaler = StandardScaler.load(run_dir / "scaler.json")


class ShortTermPipeline(_TorchPipeline):
    name = "short_term"

    def window_spec(self):
        return list(self.pcfg.past_features), [], []


class FusionPipeline(_TorchPipeline):
    name = "fusion"

    def window_spec(self):
        p = self.pcfg
        return list(p.past_features), list(p.future_features), list(p.static_features)
