from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from wind_forecast.config import FusionNetConfig, GBDTParams, SequenceNetConfig, TrainConfig
from wind_forecast.evaluation.metrics import point_metrics
from wind_forecast.features.windowing import WindowedDataset
from wind_forecast.models.gbdt import MultiHorizonGBDT
from wind_forecast.models.registry import build_kwargs, build_model
from wind_forecast.models.trainer import TorchForecaster, masked_mse


@pytest.mark.parametrize("name,net", [
    ("lstm", SequenceNetConfig(hidden_size=8, num_layers=1)),
    ("gru", SequenceNetConfig(hidden_size=8, num_layers=2)),
    ("tcn", SequenceNetConfig(tcn_channels=[8, 8])),
    ("cnn_lstm", FusionNetConfig(cnn_channels=4, lstm_hidden=8, lstm_layers=1)),
    ("transformer", FusionNetConfig(d_model=8, n_heads=2, n_layers=1, ff_dim=16)),
])
def test_model_output_shape(name, net):
    model = build_model(name, n_features=5, horizon=6, **build_kwargs(name, net))
    out = model(torch.randn(3, 20, 5))
    assert out.shape == (3, 6)


def test_tcn_is_causal():
    torch.manual_seed(0)
    model = build_model("tcn", 2, 1, **build_kwargs("tcn", SequenceNetConfig(tcn_channels=[4, 4], dropout=0.0)))
    model.eval()
    x = torch.randn(1, 16, 2)
    h1 = model.tcn(x.transpose(1, 2))[..., :8]
    x2 = x.clone()
    x2[:, 8:] += 10.0
    h2 = model.tcn(x2.transpose(1, 2))[..., :8]
    assert torch.allclose(h1, h2)  # 修改未来不影响过去的表示


def test_masked_mse_ignores_nan():
    pred = torch.tensor([[1.0, 2.0]])
    tgt = torch.tensor([[1.0, float("nan")]])
    assert masked_mse(pred, tgt).item() == 0.0


def test_torch_forecaster_learns_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((256, 10, 2)).astype(np.float32)
    y = np.repeat(X[:, -1:, 0], 3, axis=1).astype(np.float32)
    ds = WindowedDataset(X, y, np.zeros(256, "datetime64[ns]"), np.zeros(256, object))
    f = TorchForecaster("gru", 2, 3, {"hidden_size": 16, "num_layers": 1, "dropout": 0.0},
                        TrainConfig(epochs=30, batch_size=32, lr=0.01, patience=30, device="cpu"))
    f.fit(ds, ds)
    assert f.history[-1]["val_loss"] < 0.3 * f.history[0]["val_loss"]
    f.save(tmp_path / "m.pt")
    g = TorchForecaster.load(tmp_path / "m.pt")
    assert np.allclose(f.predict(X), g.predict(X), atol=1e-6)


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
def test_gbdt_multi_horizon(backend, tmp_path):
    rng = np.random.default_rng(0)
    n = 400
    data = {}
    for h in (1, 2):
        X = pd.DataFrame({"a": rng.standard_normal(n), "b": rng.standard_normal(n)})
        data[h] = (X, X["a"] * h + 0.01 * rng.standard_normal(n))
    val = {h: (X.copy(), y.copy()) for h, (X, y) in data.items()}
    m = MultiHorizonGBDT(backend, GBDTParams(n_estimators=50, min_child_samples=5), horizon=2).fit(data, val)
    pred = m.predict({h: data[h][0] for h in (1, 2)})
    assert pred.shape == (n, 2)
    assert point_metrics(data[2][1], pred[:, 1])["corr"] > 0.9
    m.save(tmp_path / "g.joblib")
    assert np.allclose(MultiHorizonGBDT.load(tmp_path / "g.joblib").predict({h: data[h][0] for h in (1, 2)}), pred)


def test_metrics_perfect_and_nan():
    m = point_metrics(np.array([0.1, 0.5, np.nan]), np.array([0.1, 0.5, 0.3]))
    assert m["n"] == 2 and m["rmse"] == 0 and m["accuracy_pct"] == 100
