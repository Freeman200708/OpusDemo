"""短期预测网络：LSTM / GRU / TCN，输入 (B, L, F) 历史序列，一次性输出 (B, H) 多步预测（MIMO）。"""

from __future__ import annotations

import torch
from torch import nn


class RNNForecaster(nn.Module):
    def __init__(self, n_features: int, horizon: int, hidden_size: int = 64, num_layers: int = 2,
                 dropout: float = 0.1, cell: str = "lstm"):
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(n_features, hidden_size, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_size, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class _CausalBlock(nn.Module):
    """TCN 残差块：两层膨胀因果卷积（左侧补零 + 裁剪，保证不看未来）。"""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(c_in, c_out, kernel_size, padding=self.pad, dilation=dilation))
        self.conv2 = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(c_out, c_out, kernel_size, padding=self.pad, dilation=dilation))
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU()
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(self.act(self.conv1(x)[..., : -self.pad]))
        out = self.drop(self.act(self.conv2(out)[..., : -self.pad]))
        return self.act(out + self.down(x))


class TCNForecaster(nn.Module):
    def __init__(self, n_features: int, horizon: int, channels: list[int], kernel_size: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        layers, c_in = [], n_features
        for i, c in enumerate(channels):
            layers.append(_CausalBlock(c_in, c, kernel_size, 2**i, dropout))
            c_in = c
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, horizon)
        self.receptive_field = 1 + 2 * (kernel_size - 1) * (2 ** len(channels) - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tcn(x.transpose(1, 2))
        return self.head(h[..., -1])
