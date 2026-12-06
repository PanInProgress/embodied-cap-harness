"""欧氏点云聚类：cKDTree 邻域 + 并查集（DBSCAN 的密度连通核心，无 min_samples 噪声项）。

eps 来自噪声标定（典型 3σ 量级），不硬编码。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Cluster:
    points: np.ndarray        # (M,3)
    centroid: np.ndarray      # (3,)
    size: np.ndarray          # (3,) 轴对齐包围盒尺寸
    n_points: int


def cluster_points(points: np.ndarray, eps: float,
                   min_points: int = 20) -> list[Cluster]:
    if len(points) < min_points:
        return []
    tree = cKDTree(points)
    pairs = tree.query_pairs(eps, output_type='ndarray')
    parent = np.arange(len(points))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    roots = np.array([find(i) for i in range(len(points))])
    clusters = []
    for root in np.unique(roots):
        idx = roots == root
        if idx.sum() < min_points:
            continue
        pts = points[idx]
        clusters.append(Cluster(
            points=pts, centroid=pts.mean(axis=0),
            size=pts.max(axis=0) - pts.min(axis=0), n_points=int(idx.sum())))
    clusters.sort(key=lambda c: -c.n_points)
    return clusters
