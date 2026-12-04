"""集中配置：YAML -> Pydantic 强类型对象。

加载顺序（后者覆盖前者）：
    1. ``_base_`` 指向的父配置（可递归）
    2. 当前 YAML 文件
    3. 命令行 ``--set a.b.c=value``（value 按 YAML 语法解析）
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PipelineName = Literal["ultra_short", "short_term", "fusion"]
PIPELINE_NAMES: tuple[str, ...] = ("ultra_short", "short_term", "fusion")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectConfig(_Strict):
    name: str = "wind-power-forecast-demo"
    seed: int = 42
    deterministic: bool = True
    output_dir: Path = Path("outputs")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class QCConfig(_Strict):
    max_wind_speed: float = 40.0
    min_power_pu: float = -0.02
    max_power_pu: float = 1.05
    stuck_steps: int = Field(6, ge=2)
    max_interp_steps: int = Field(4, ge=0)
    mask_curtailment: bool = True


class SyntheticConfig(_Strict):
    missing_rate: float = Field(0.01, ge=0, lt=0.5)
    outlier_rate: float = Field(0.002, ge=0, lt=0.1)
    curtailment_events_per_month: float = Field(3.0, ge=0)


class SplitConfig(_Strict):
    train_ratio: float = Field(0.7, gt=0, lt=1)
    val_ratio: float = Field(0.15, gt=0, lt=1)

    @model_validator(mode="after")
    def _check_sum(self) -> SplitConfig:
        if self.train_ratio + self.val_ratio >= 1:
            raise ValueError("train_ratio + val_ratio 必须 < 1，剩余部分作为测试集")
        return self


class DataConfig(_Strict):
    source: Literal["synthetic", "file"] = "synthetic"
    raw_dir: Path = Path("data/raw")
    cache_dir: Path = Path("data/cache")
    use_cache: bool = True
    n_farms_universe: int = Field(100, ge=1)
    farm_ids: list[str]
    start: str
    end: str
    scada_freq: str = "10min"
    seas5_publication_lag_days: int = Field(5, ge=0)
    nwp_proxy_error_std: float = Field(0.12, ge=0)
    qc: QCConfig = QCConfig()
    synthetic: SyntheticConfig = SyntheticConfig()
    split: SplitConfig = SplitConfig()

    @field_validator("start", "end", mode="before")
    @classmethod
    def _date_to_str(cls, v: Any) -> str:
        return str(pd.Timestamp(v)) if not isinstance(v, str) else v

    @model_validator(mode="after")
    def _check_range(self) -> DataConfig:
        if pd.Timestamp(self.start) >= pd.Timestamp(self.end):
            raise ValueError(f"data.start({self.start}) 必须早于 data.end({self.end})")
        if not self.farm_ids:
            raise ValueError("data.farm_ids 不能为空")
        return self

    @property
    def start_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.start)

    @property
    def end_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.end)


class GBDTParams(_Strict):
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = -1
    min_child_samples: int = 40
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 30
    n_jobs: int = -1


class TrainConfig(_Strict):
    epochs: int = Field(15, ge=1)
    batch_size: int = Field(128, ge=1)
    lr: float = 1e-3
    weight_decay: float = 0.0
    patience: int = Field(4, ge=1)
    grad_clip: float = 1.0
    device: Literal["auto", "cpu", "cuda"] = "auto"


class _PipelineBase(_Strict):
    freq: str
    horizon: int = Field(ge=1)

    @field_validator("freq")
    @classmethod
    def _valid_freq(cls, v: str) -> str:
        pd.tseries.frequencies.to_offset(v)
        return v


class UltraShortConfig(_PipelineBase):
    model: Literal["lightgbm", "xgboost"] = "lightgbm"
    freq: str = "15min"
    horizon: int = 16
    lags: list[int] = [1, 2, 3, 4, 6, 8, 12, 16]
    rolling_windows: list[int] = [4, 8, 16]
    lag_columns: list[str] = ["p_pu", "wind_speed"]
    current_columns: list[str] = ["wind_speed", "nwp_ws100", "nwp_wd_sin", "nwp_wd_cos", "nwp_rho"]
    lead_columns: list[str] = ["nwp_ws100", "nwp_wd_sin", "nwp_wd_cos", "nwp_rho"]
    gbdt: GBDTParams = GBDTParams()


class SequenceNetConfig(_Strict):
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    tcn_channels: list[int] = [32, 32, 32, 32, 32, 32]
    kernel_size: int = 3


class ShortTermConfig(_PipelineBase):
    model: Literal["lstm", "gru", "tcn"] = "lstm"
    freq: str = "1h"
    lookback: int = Field(168, ge=1)
    horizon: int = 72
    stride: int = Field(1, ge=1)
    max_missing_ratio: float = Field(0.1, ge=0, le=1)
    past_features: list[str]
    net: SequenceNetConfig = SequenceNetConfig()
    train: TrainConfig = TrainConfig()


class FusionNetConfig(_Strict):
    cnn_channels: int = 32
    kernel_size: int = 3
    lstm_hidden: int = 64
    lstm_layers: int = 2
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ff_dim: int = 128
    dropout: float = 0.1

    @model_validator(mode="after")
    def _heads_divide(self) -> FusionNetConfig:
        if self.d_model % self.n_heads:
            raise ValueError("d_model 必须能被 n_heads 整除")
        return self


class FusionConfig(_PipelineBase):
    model: Literal["cnn_lstm", "transformer"] = "cnn_lstm"
    freq: str = "1h"
    lookback: int = Field(72, ge=1)
    horizon: int = 48
    stride: int = Field(1, ge=1)
    max_missing_ratio: float = Field(0.1, ge=0, le=1)
    past_features: list[str]
    future_features: list[str]
    static_features: list[str]
    net: FusionNetConfig = FusionNetConfig()
    train: TrainConfig = TrainConfig()


class PipelinesConfig(_Strict):
    ultra_short: UltraShortConfig
    short_term: ShortTermConfig
    fusion: FusionConfig


class AppConfig(_Strict):
    project: ProjectConfig = ProjectConfig()
    data: DataConfig
    pipelines: PipelinesConfig

    def pipeline(self, name: str) -> UltraShortConfig | ShortTermConfig | FusionConfig:
        return getattr(self.pipelines, name)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# --------------------------------------------------------------------------- 加载


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml_with_base(path: Path, _seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"配置继承出现循环: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    base_ref = raw.pop("_base_", None)
    if base_ref is None:
        return raw
    base = _load_yaml_with_base(path.parent / base_ref, _seen | {path})
    return _deep_merge(base, raw)


def apply_overrides(raw: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """应用 ``a.b.c=value`` 形式的覆盖项，value 按 YAML 解析（支持数字/布尔/列表）。"""
    out = copy.deepcopy(raw)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"覆盖项格式应为 key.path=value，收到: {item!r}")
        key, value = item.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ValueError(f"覆盖路径 {key!r} 中的 {p!r} 不是映射节点")
        node[parts[-1]] = yaml.safe_load(value)
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> AppConfig:
    raw = _load_yaml_with_base(Path(path))
    return AppConfig.model_validate(apply_overrides(raw, overrides))


def save_config(cfg: AppConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, allow_unicode=True, sort_keys=False)
