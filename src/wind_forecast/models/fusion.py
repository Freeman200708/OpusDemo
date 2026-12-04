"""多特征融合网络：CNN-LSTM / Transformer。

输入为"历史段 + 未来段"拼接的 (B, L+H, F) 张量（见 features/windowing.py）：
SCADA 观测只出现在历史段，NWP/SEAS5/日历在两段都有，静态属性全程广播。
网络在整条序列上做特征融合，取未来段 H 个位置的输出逐步回归出力。
"""

from __future__ import annotations

import math

import torch
from torch import nn


class CNNLSTMForecaster(nn.Module):
    """1D-CNN 提取局部多变量耦合模式（如风速突变-功率爬坡），LSTM 建模时间演化。"""

    def __init__(self, n_features: int, horizon: int, cnn_channels: int = 32, kernel_size: int = 3,
                 lstm_hidden: int = 64, lstm_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.horizon = horizon
        pad = kernel_size // 2
        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, cnn_channels, kernel_size, padding=pad), nn.BatchNorm1d(cnn_channels), nn.ReLU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size, padding=pad), nn.BatchNorm1d(cnn_channels), nn.ReLU(),
        )
        self.lstm = nn.LSTM(cnn_channels + n_features, lstm_hidden, lstm_layers, batch_first=True,
                            dropout=dropout if lstm_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(lstm_hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(torch.cat([local, x], dim=-1))
        return self.head(out[:, -self.horizon:]).squeeze(-1)


class _SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerForecaster(nn.Module):
    """Encoder-only Transformer：自注意力直接建立未来时刻与任意历史时刻/协变量的关联。"""

    def __init__(self, n_features: int, horizon: int, d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
                 ff_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.horizon = horizon
        self.proj = nn.Linear(n_features, d_model)
        self.pe = _SinusoidalPE(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.pe(self.proj(x)))
        return self.head(h[:, -self.horizon:]).squeeze(-1)
