"""链路注册与离线推理入口。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from wind_forecast.config import load_config
from wind_forecast.data.loader import build_base_frame
from wind_forecast.pipelines.base import BasePipeline, RunResult
from wind_forecast.pipelines.deep import FusionPipeline, ShortTermPipeline
from wind_forecast.pipelines.ultra_short import UltraShortPipeline
from wind_forecast.utils.io import load_json

PIPELINES: dict[str, type[BasePipeline]] = {
    UltraShortPipeline.name: UltraShortPipeline,
    ShortTermPipeline.name: ShortTermPipeline,
    FusionPipeline.name: FusionPipeline,
}


def forecast_from_run(run_dir: Path, issue_time: str, overrides: list[str] | None = None) -> pd.DataFrame:
    """加载已训练的运行目录，在指定起报时刻生成多步预测。"""
    meta = load_json(run_dir / "meta.json")
    cfg = load_config(run_dir / "config.yaml", overrides)
    pipe = PIPELINES[meta["pipeline"]](cfg)
    pipe.load_artifacts(run_dir)
    base = build_base_frame(cfg, pipe.pcfg.freq)
    t = pd.Timestamp(issue_time)
    return pipe.finalize(pipe.predict_at(base, [t]), base)


__all__ = ["PIPELINES", "BasePipeline", "RunResult", "forecast_from_run"]
