"""统一日志：控制台 + 每次运行独立的文件日志。"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
ROOT_LOGGER = "wind_forecast"


def setup_logging(level: str = "INFO") -> logging.Logger:
    """初始化包级 logger（幂等）。第三方库日志保持静默。"""
    logger = logging.getLogger(ROOT_LOGGER)
    logger.setLevel(level)
    if not any(getattr(h, "_wf_console", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
        handler._wf_console = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    if not name.startswith(ROOT_LOGGER):
        name = f"{ROOT_LOGGER}.{name}"
    return logging.getLogger(name)


@contextmanager
def file_logging(path: Path) -> Iterator[None]:
    """在上下文内把包日志额外写入 ``path``（用于每个 run 目录下的 run.log）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    logger = logging.getLogger(ROOT_LOGGER)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()


@contextmanager
def log_duration(logger: logging.Logger, what: str) -> Iterator[None]:
    t0 = time.perf_counter()
    logger.info("%s ...", what)
    yield
    logger.info("%s 完成，用时 %.1fs", what, time.perf_counter() - t0)
