"""模型注册表：配置中的模型名 -> 网络构造函数。新增模型只需在此注册。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import nn

from wind_forecast.config import FusionNetConfig, SequenceNetConfig
from wind_forecast.models.fusion import CNNLSTMForecaster, TransformerForecaster
from wind_forecast.models.sequence import RNNForecaster, TCNForecaster

_BUILDERS: dict[str, Callable[..., nn.Module]] = {
    "lstm": lambda **kw: RNNForecaster(cell="lstm", **kw),
    "gru": lambda **kw: RNNForecaster(cell="gru", **kw),
    "tcn": TCNForecaster,
    "cnn_lstm": CNNLSTMForecaster,
    "transformer": TransformerForecaster,
}


def available_models() -> list[str]:
    return sorted(_BUILDERS)


def build_kwargs(name: str, net: SequenceNetConfig | FusionNetConfig) -> dict[str, Any]:
    """从网络配置中抽取对应模型的超参数。"""
    if name in ("lstm", "gru"):
        return {"hidden_size": net.hidden_size, "num_layers": net.num_layers, "dropout": net.dropout}
    if name == "tcn":
        return {"channels": list(net.tcn_channels), "kernel_size": net.kernel_size, "dropout": net.dropout}
    if name == "cnn_lstm":
        return {"cnn_channels": net.cnn_channels, "kernel_size": net.kernel_size, "lstm_hidden": net.lstm_hidden,
                "lstm_layers": net.lstm_layers, "dropout": net.dropout}
    if name == "transformer":
        return {"d_model": net.d_model, "n_heads": net.n_heads, "n_layers": net.n_layers, "ff_dim": net.ff_dim,
                "dropout": net.dropout}
    raise KeyError(f"未注册的模型: {name}，可选 {available_models()}")


def build_model(name: str, n_features: int, horizon: int, **kwargs: Any) -> nn.Module:
    if name not in _BUILDERS:
        raise KeyError(f"未注册的模型: {name}，可选 {available_models()}")
    return _BUILDERS[name](n_features=n_features, horizon=horizon, **kwargs)
