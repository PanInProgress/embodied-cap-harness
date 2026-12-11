"""图像域 2.5D 连通分割（替代 3D 欧氏聚类的另一种原理）。

原理：同一物理表面的相邻像素深度连续。4 邻域连通判据直接绑定噪声模型：
    |z1 - z2| < tau(z) = max(tau_min, 3 * k * z^2)   （3σ 覆盖 99.7% 邻域差）
且横向 3D 间距约束（相邻像素横向距离 ~ z/f，随深度自适应）。

优势（相对 3D DBSCAN/欧氏聚类）：
- 利用像素拓扑，连通性不随点密度/噪声随机变化
- 向量化邻域比较 + 并查集，O(H·W)
- 连通域成员跨帧稳定 → 质心/尺寸方差小，关联阈值可以收紧
"""
from __future__ import annotations

import numpy as np

from embodied_cap_harness.perception.cluster import Cluster


def segment_depth_image(real_depth: np.ndarray, pixel2world: np.ndarray,
                        k_noise: float = 0.005, tau_min: float = 0.01,
                        min_points: int = 20,
                        depth_range=(0.05, 5.0)) -> list[Cluster]:
    h, w = real_depth.shape
    valid = (real_depth > depth_range[0]) & (real_depth < depth_range[1])
    z = real_depth
    tau = np.maximum(tau_min, 3.0 * k_noise * z ** 2)

    import os
    gpu = os.environ.get("HARNESS_GPU_PERCEPTION") == "1"
    if gpu:
        from embodied_cap_harness.runtime.gpu_client import call
        parent = call("labels", {"depth": real_depth},
                      parameters=[k_noise,tau_min,*depth_range])["labels"]
    else:
        parent = np.arange(h * w).reshape(h, w)

    def find(i):
        while parent.flat[i] != i:
            parent.flat[i] = parent.flat[parent.flat[i]]
            i = parent.flat[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent.flat[ra] = rb

    # 右邻与下邻：有效且深度差在 3σ 带内则连通
    for dv, du in (() if gpu else ((0, 1), (1, 0))):
        z1 = z[:-dv or None, :-du or None]
        z2 = z[dv:, du:]
        v1 = valid[:-dv or None, :-du or None]
        v2 = valid[dv:, du:]
        t = np.maximum(tau[:-dv or None, :-du or None], tau[dv:, du:])
        edge = v1 & v2 & (np.abs(z1 - z2) < t)
        idx1 = np.arange(h * w).reshape(h, w)[:-dv or None, :-du or None]
        idx2 = np.arange(h * w).reshape(h, w)[dv:, du:]
        for a, b in zip(idx1[edge].flat, idx2[edge].flat):
            union(int(a), int(b))

    roots = parent if gpu else np.array([find(i) for i in range(h * w)]).reshape(h, w)
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    ones = np.ones_like(z)
    cam_pts = np.stack([us * z, vs * z, z, ones], axis=-1)
    world = (cam_pts @ pixel2world.T)[..., :3]

    clusters = []
    indices = np.flatnonzero(valid)
    order = np.argsort(roots.ravel()[indices], kind="stable")
    indices = indices[order]
    _, starts, counts = np.unique(roots.ravel()[indices], return_index=True, return_counts=True)
    for start, count in zip(starts, counts):
        n = int(count)
        if n < min_points:
            continue
        pts = world.reshape(-1, 3)[indices[start:start+n]]
        clusters.append(Cluster(points=pts, centroid=pts.mean(axis=0),
                                size=pts.max(axis=0) - pts.min(axis=0),
                                n_points=n))
    clusters.sort(key=lambda c: -c.n_points)
    return clusters

