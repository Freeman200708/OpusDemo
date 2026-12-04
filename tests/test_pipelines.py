"""端到端冒烟：三条链路在极小数据上跑通 训练 -> 评估 -> 产物 -> 离线推理。"""

from __future__ import annotations

import pandas as pd
import pytest

from wind_forecast.config import PIPELINE_NAMES
from wind_forecast.pipelines import PIPELINES, forecast_from_run
from wind_forecast.utils.io import load_json

pytestmark = pytest.mark.slow

ALT_MODEL = {"ultra_short": "xgboost", "short_term": "tcn", "fusion": "transformer"}


@pytest.mark.parametrize("name", PIPELINE_NAMES)
@pytest.mark.parametrize("alt", [False, True], ids=["default_model", "alt_model"])
def test_pipeline_end_to_end(tiny_cfg, name, alt):
    cfg = tiny_cfg
    if alt:
        cfg = tiny_cfg.model_copy(deep=True)
        cfg.pipeline(name).model = ALT_MODEL[name]
    result = PIPELINES[name](cfg).run()
    d = result.run_dir
    for f in ("config.yaml", "meta.json", "metrics.json", "metrics_by_horizon.csv", "predictions_test.csv", "run.log"):
        assert (d / f).exists(), f

    pred = pd.read_csv(d / "predictions_test.csv", parse_dates=["issue_time", "target_time"])
    p = cfg.pipeline(name)
    assert pred["step"].max() == p.horizon
    assert pred["y_pred_pu"].between(0, 1).all()
    assert (pred["issue_time"] >= pd.Timestamp(load_json(d / "metrics.json")["split"]["test"][1:20])).all()
    assert result.metrics["overall"]["n"] > 0

    issue = pred["issue_time"].iloc[0]
    fc = forecast_from_run(d, str(issue))
    assert len(fc) == p.horizon * len(cfg.data.farm_ids)
    same = pred[pred["issue_time"] == issue].sort_values(["farm_id", "step"])["y_pred_pu"].to_numpy()
    assert fc.sort_values(["farm_id", "step"])["y_pred_pu"].to_numpy() == pytest.approx(same, abs=1e-5)
