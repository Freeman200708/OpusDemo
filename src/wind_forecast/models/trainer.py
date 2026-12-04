"""PyTorch 模型的统一训练/推理/持久化封装（序列与融合链路共用）。"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wind_forecast.config import TrainConfig
from wind_forecast.features.windowing import WindowedDataset
from wind_forecast.logging_utils import get_logger
from wind_forecast.models.registry import build_model

logger = get_logger(__name__)


def masked_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """忽略 NaN 目标（限电/缺测）的 MSE。"""
    mask = ~torch.isnan(target)
    if not mask.any():
        return pred.sum() * 0.0
    return ((pred[mask] - target[mask]) ** 2).mean()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class TorchForecaster:
    def __init__(self, model_name: str, n_features: int, horizon: int, model_kwargs: dict[str, Any],
                 train_cfg: TrainConfig, seed: int = 42):
        self.model_name = model_name
        self.n_features = n_features
        self.horizon = horizon
        self.model_kwargs = model_kwargs
        self.train_cfg = train_cfg
        self.seed = seed
        self.device = resolve_device(train_cfg.device)
        self.model = build_model(model_name, n_features, horizon, **model_kwargs).to(self.device)
        self.history: list[dict[str, float]] = []

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _loader(self, ds: WindowedDataset, shuffle: bool) -> DataLoader:
        tensors = TensorDataset(torch.from_numpy(ds.X), torch.from_numpy(ds.y))
        gen = torch.Generator().manual_seed(self.seed)
        return DataLoader(tensors, batch_size=self.train_cfg.batch_size, shuffle=shuffle, generator=gen)

    def _run_epoch(self, loader: DataLoader, optimizer: torch.optim.Optimizer | None) -> float:
        train = optimizer is not None
        self.model.train(train)
        total, count = 0.0, 0
        with torch.set_grad_enabled(train):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                loss = masked_mse(self.model(xb), yb)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    if self.train_cfg.grad_clip > 0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip)
                    optimizer.step()
                total += loss.item() * len(xb)
                count += len(xb)
        return total / max(count, 1)

    def fit(self, train: WindowedDataset, val: WindowedDataset) -> TorchForecaster:
        cfg = self.train_cfg
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=max(1, cfg.patience // 2))
        train_loader, val_loader = self._loader(train, True), self._loader(val, False)
        logger.info("模型 %s 参数量=%d 设备=%s 训练样本=%d 验证样本=%d 输入形状=%s",
                    self.model_name, self.n_params, self.device, len(train), len(val), tuple(train.X.shape[1:]))

        best_loss, best_state, bad_epochs = float("inf"), None, 0
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.perf_counter()
            tr_loss = self._run_epoch(train_loader, optimizer)
            va_loss = self._run_epoch(val_loader, None)
            scheduler.step(va_loss)
            self.history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                                 "lr": optimizer.param_groups[0]["lr"]})
            improved = va_loss < best_loss - 1e-6
            logger.info("  epoch %2d/%d  train_mse=%.5f  val_mse=%.5f  %.1fs%s", epoch, cfg.epochs, tr_loss,
                        va_loss, time.perf_counter() - t0, "  *" if improved else "")
            if improved:
                best_loss, best_state, bad_epochs = va_loss, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    logger.info("  早停：验证集 %d 轮未改善", cfg.patience)
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        self.model.eval()
        outs = [self.model(torch.from_numpy(X[i:i + batch_size]).to(self.device)).cpu().numpy()
                for i in range(0, len(X), batch_size)]
        return np.concatenate(outs) if outs else np.empty((0, self.horizon), np.float32)

    def save(self, path: Path) -> None:
        torch.save({
            "model_name": self.model_name, "n_features": self.n_features, "horizon": self.horizon,
            "model_kwargs": self.model_kwargs, "train_cfg": self.train_cfg.model_dump(), "seed": self.seed,
            "state_dict": self.model.state_dict(), "history": self.history,
        }, path)

    @classmethod
    def load(cls, path: Path) -> TorchForecaster:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(ckpt["model_name"], ckpt["n_features"], ckpt["horizon"], ckpt["model_kwargs"],
                  TrainConfig(**ckpt["train_cfg"]), ckpt["seed"])
        obj.model.load_state_dict(ckpt["state_dict"])
        obj.history = ckpt["history"]
        return obj
