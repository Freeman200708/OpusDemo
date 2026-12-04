"""文件读写与运行目录管理。"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HAS_PARQUET = importlib.util.find_spec("pyarrow") is not None
TABLE_SUFFIX = ".parquet" if HAS_PARQUET else ".csv"
_DATETIME_COLUMNS = ("time", "issue_time", "target_time")


def write_table(df: pd.DataFrame, path: Path) -> Path:
    """按扩展名写表；无 pyarrow 时自动降级为 CSV。返回实际写入路径。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet" and not HAS_PARQUET:
        path = path.with_suffix(".csv")
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    df = pd.read_csv(path)
    for col in _DATETIME_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


def find_table(stem: Path) -> Path | None:
    """在 parquet / csv 中查找存在的文件（stem 不含扩展名）。"""
    for suffix in (".parquet", ".csv"):
        p = stem.with_suffix(suffix)
        if p.exists():
            return p
    return None


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp, datetime, Path)):
            return str(o)
        return super().default(o)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, cls=_NumpyEncoder), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def make_run_dir(output_dir: Path, pipeline: str, model: str) -> Path:
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{model}"
    run_dir = output_dir / pipeline / run_id
    suffix = 1
    while run_dir.exists():
        run_dir = output_dir / pipeline / f"{run_id}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    return run_dir
