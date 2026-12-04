"""可复现性：统一设置 Python / NumPy / PyTorch 随机种子。"""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def derived_rng(seed: int, *keys: object) -> np.random.Generator:
    """由全局种子 + 业务键（如场站ID、数据类型）派生独立且稳定的随机数发生器。

    与调用顺序无关：同一 (seed, keys) 永远得到同一序列，便于按场站并行/增量生成。
    """
    digest = hashlib.sha256("|".join(map(str, (seed, *keys))).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))
