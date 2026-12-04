"""链路编排基类：统一"数据 -> 特征 -> 训练 -> 预测 -> 评估 -> 产物"的模板流程（模板方法模式）。

子类只需实现三件事：
    fit(base, split, run_dir)      训练并保存模型产物，返回测试集起报时刻
    predict_at(base, issue_times)  给定起报时刻输出多步预测（训练评估与在线预测共用）
    load_artifacts(run_dir)        从运行目录恢复模型，用于离线/在线推理
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from wind_forecast import __version__
from wind_forecast.config import AppConfig, save_config
from wind_forecast.data.loader import BaseFrame, build_base_frame
from wind_forecast.data.schema import FARM, P_PU, TIME
from wind_forecast.evaluation.metrics import evaluate_predictions, per_horizon_metrics
from wind_forecast.features.split import TimeSplit
from wind_forecast.logging_utils import file_logging, get_logger, log_duration
from wind_forecast.utils.io import make_run_dir, save_json
from wind_forecast.utils.seed import set_seed


@dataclass
class RunResult:
    pipeline: str
    model: str
    run_dir: Path
    metrics: dict


def to_long(issue_times: np.ndarray, farm_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
            step: pd.Timedelta) -> pd.DataFrame:
    """(N, H) 矩阵 -> 长表：每行一个 (场站, 起报时刻, 预见步)。"""
    n, h = y_pred.shape
    steps = np.tile(np.arange(1, h + 1), n)
    issue = np.repeat(np.asarray(issue_times, dtype="datetime64[ns]"), h)
    return pd.DataFrame({
        FARM: np.repeat(farm_ids, h),
        "issue_time": issue,
        "target_time": issue + steps * step.to_timedelta64(),
        "step": steps,
        "y_true_pu": np.asarray(y_true, float).ravel(),
        "y_pred_pu": np.asarray(y_pred, float).ravel(),
    })


class BasePipeline(ABC):
    name: ClassVar[str]

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.pcfg = cfg.pipeline(self.name)
        self.logger = get_logger(f"pipelines.{self.name}")

    @property
    def step(self) -> pd.Timedelta:
        return pd.Timedelta(pd.tseries.frequencies.to_offset(self.pcfg.freq))

    @property
    def horizon_delta(self) -> pd.Timedelta:
        return self.step * self.pcfg.horizon

    # ------------------------------------------------------------------ 子类实现
    @abstractmethod
    def fit(self, base: BaseFrame, split: TimeSplit, run_dir: Path) -> np.ndarray: ...

    @abstractmethod
    def predict_at(self, base: BaseFrame, issue_times: np.ndarray) -> pd.DataFrame: ...

    @abstractmethod
    def load_artifacts(self, run_dir: Path) -> None: ...

    # ------------------------------------------------------------------ 模板流程
    def run(self, base: BaseFrame | None = None) -> RunResult:
        cfg, p = self.cfg, self.pcfg
        set_seed(cfg.project.seed, cfg.project.deterministic)
        run_dir = make_run_dir(cfg.project.output_dir, self.name, p.model)
        with file_logging(run_dir / "run.log"):
            self.logger.info("=" * 70)
            self.logger.info("链路=%s 模型=%s 分辨率=%s 预见步数=%d(%s) 输出目录=%s", self.name, p.model, p.freq,
                             p.horizon, self.horizon_delta, run_dir)
            save_config(cfg, run_dir / "config.yaml")
            save_json({"pipeline": self.name, "model": p.model, "version": __version__}, run_dir / "meta.json")

            if base is None or base.freq != p.freq:
                base = build_base_frame(cfg, p.freq)
            split = TimeSplit.from_config(cfg.data.start_ts, cfg.data.end_ts, cfg.data.split, p.freq)
            self.logger.info("时间切分 %s", split.describe())

            with log_duration(self.logger, "特征工程与模型训练"):
                test_issue_times = self.fit(base, split, run_dir)

            with log_duration(self.logger, f"测试集滚动预测（{len(np.unique(test_issue_times))} 个起报时刻）"):
                t0 = time.perf_counter()
                pred = self.predict_at(base, test_issue_times)
                latency_ms = (time.perf_counter() - t0) * 1000 / max(1, pred["issue_time"].nunique())
            pred = self.finalize(pred, base)

            metrics = evaluate_predictions(pred)
            metrics["inference_ms_per_issue_time"] = latency_ms
            metrics["split"] = split.describe()
            metrics["qc"] = base.qc_stats
            save_json(metrics, run_dir / "metrics.json")
            per_horizon_metrics(pred).to_csv(run_dir / "metrics_by_horizon.csv", index=False)
            pred.to_csv(run_dir / "predictions_test.csv", index=False)
            self._log_summary(metrics)
        return RunResult(self.name, p.model, run_dir, metrics)

    def finalize(self, pred: pd.DataFrame, base: BaseFrame) -> pd.DataFrame:
        """后处理：物理约束裁剪、持续法基线、换算为 MW。"""
        pred = pred.copy()
        pred["y_pred_pu"] = pred["y_pred_pu"].clip(0.0, 1.0)
        obs = base.frame[[FARM, TIME, P_PU]].copy()
        obs[P_PU] = obs.groupby(FARM)[P_PU].ffill()
        obs = obs.rename(columns={TIME: "issue_time", P_PU: "y_persist_pu"})
        pred = pred.merge(obs, on=[FARM, "issue_time"], how="left")
        cap = pred[FARM].map(base.farms.set_index(FARM)["capacity_mw"])
        minutes = (pred["step"] * self.step.total_seconds() // 60).astype(int)
        pred["lead_time"] = (minutes // 60).map("{:02d}".format) + ":" + (minutes % 60).map("{:02d}".format)
        for col in ("y_true", "y_pred", "y_persist"):
            pred[f"{col}_mw"] = pred[f"{col}_pu"] * cap
        return pred.sort_values([FARM, "issue_time", "step"]).reset_index(drop=True)

    def _log_summary(self, m: dict) -> None:
        o, b = m["overall"], m["persistence_baseline"]
        self.logger.info("测试集结果: RMSE=%.4f MAE=%.4f 准确率=%.2f%% | 持续法 RMSE=%.4f 准确率=%.2f%% | "
                         "技巧评分=%.3f | 单次起报推理 %.2f ms", o["rmse"], o["mae"], o["accuracy_pct"], b["rmse"],
                         b["accuracy_pct"], o["skill_vs_persistence"], m["inference_ms_per_issue_time"])
