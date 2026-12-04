from __future__ import annotations

from pathlib import Path

import pytest

from wind_forecast.config import AppConfig, load_config
from wind_forecast.logging_utils import setup_logging

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def _logging():
    setup_logging("WARNING")


@pytest.fixture(scope="session")
def tiny_cfg(tmp_path_factory) -> AppConfig:
    """基于 smoke.yaml 的极小配置：2 场站 × 6 周，产物写入临时目录。"""
    tmp = tmp_path_factory.mktemp("wf")
    return load_config(ROOT / "configs" / "smoke.yaml", [
        "data.end=2024-02-12",
        f"data.cache_dir={(tmp / 'cache').as_posix()}",
        f"data.raw_dir={(tmp / 'raw').as_posix()}",
        f"project.output_dir={(tmp / 'outputs').as_posix()}",
        "project.log_level=WARNING",
        "pipelines.ultra_short.gbdt.n_estimators=20",
        "pipelines.short_term.train.epochs=1",
        "pipelines.fusion.train.epochs=1",
    ])
