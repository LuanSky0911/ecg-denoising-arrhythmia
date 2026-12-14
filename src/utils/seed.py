"""Cố định seed để thí nghiệm tái lập được."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Cố định seed cho `random`, `numpy`, `torch` (CPU + CUDA).

    Args:
        seed: giá trị seed.
        deterministic: bật `cudnn.deterministic` và tắt `cudnn.benchmark`.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
