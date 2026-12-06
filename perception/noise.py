"""深度噪声注入：仿真深度为确定性输出（exp01 否定性结论），
必须显式注入传感器噪声模型，标定/阈值实验才有意义。

模型：σ(z) = k · z²（二次增长，ToF/结构光典型），逐像素独立高斯。
k=0.005 → 1m 处 σ=5mm，2m 处 σ=20mm。
"""
from __future__ import annotations

import numpy as np


def inject_depth_noise(real_depth: np.ndarray, rng: np.random.Generator,
                       k: float = 0.005) -> np.ndarray:
    sigma = k * real_depth ** 2
    return real_depth + rng.normal(0.0, 1.0, real_depth.shape) * sigma
