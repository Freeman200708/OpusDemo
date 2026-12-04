from __future__ import annotations

import pytest
from pydantic import ValidationError

from wind_forecast.config import apply_overrides, load_config

from .conftest import ROOT


def test_default_config_loads():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.pipelines.ultra_short.model in {"lightgbm", "xgboost"}
    assert cfg.pipelines.short_term.lookback > cfg.pipelines.fusion.lookback
    assert cfg.pipelines.ultra_short.freq == "15min"


def test_base_inheritance_and_override():
    cfg = load_config(ROOT / "configs" / "smoke.yaml", ["pipelines.short_term.model=gru", "data.farm_ids=[WF009]"])
    assert cfg.data.farm_ids == ["WF009"]
    assert cfg.pipelines.short_term.model == "gru"
    assert cfg.pipelines.short_term.lookback == 48            # 来自 smoke.yaml
    assert cfg.pipelines.short_term.past_features[0] == "p_pu"  # 继承自 default.yaml


def test_unknown_key_rejected():
    with pytest.raises(ValidationError):
        load_config(ROOT / "configs" / "default.yaml", ["pipelines.fusion.not_a_field=1"])


def test_invalid_model_rejected():
    with pytest.raises(ValidationError):
        load_config(ROOT / "configs" / "default.yaml", ["pipelines.short_term.model=random_forest"])


def test_split_ratio_validated():
    with pytest.raises(ValidationError):
        load_config(ROOT / "configs" / "default.yaml", ["data.split.train_ratio=0.9", "data.split.val_ratio=0.2"])


def test_apply_overrides_parses_yaml_types():
    out = apply_overrides({"a": {"b": 1}}, ["a.b=2.5", "a.c=true", "x.y=[1, 2]"])
    assert out == {"a": {"b": 2.5, "c": True}, "x": {"y": [1, 2]}}
