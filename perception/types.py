"""感知层核心类型：Verdict 四态、Slot、生命周期。

设计约束（见 project_memory）：
- 语义标签延迟加载，默认 unknown，不进入几何核心状态
- slot 丢失标 unknown 保留 last_known_pose，不删除、不做自动 ReID
- 时间一律用步序号；秒仅用于本进程超时预算
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np


class VerdictState(enum.Enum):
    HOLDS = "holds"                       # 成立
    VIOLATED = "violated"                 # 不成立
    INSUFFICIENT_EVIDENCE = "insufficient"  # 证据不足
    UNKNOWN = "unknown"                   # 未知（无相关记录）


@dataclass(frozen=True)
class Verdict:
    state: VerdictState
    reason: str = ""          # 原因码，如 "no_observation" / "margin_below_3sigma"
    margin: float = 0.0       # 裕度：距判定边界的距离，单位随查询而定
    version: int = -1         # 依据的快照版本号


class Lifecycle(enum.Enum):
    TENTATIVE = "tentative"   # 新出现，未满确认帧数
    ACTIVE = "active"         # 稳定跟踪中
    LOST = "lost"             # 丢失，保留 last_known_pose，标 unknown
    RETIRED = "retired"       # 裂变/聚合后作废，编号永不再用


@dataclass(frozen=True)
class Pose6D:
    position: np.ndarray      # (3,) 世界系
    rotation: np.ndarray      # (3,3) 旋转矩阵
    covariance: np.ndarray    # (6,6) [xyz, rpy]

    @staticmethod
    def identity(position=None) -> "Pose6D":
        p = np.zeros(3) if position is None else np.asarray(position, dtype=float)
        return Pose6D(p, np.eye(3), np.eye(6) * 1e-2)


@dataclass(frozen=True)
class Slot:
    """对象槽：一个聚类/物体的世界记录条目。不可变，更新即替换（写时复制）。"""
    slot_id: int
    pose: Pose6D
    size: np.ndarray                    # (3,) 包围盒尺寸
    lifecycle: Lifecycle = Lifecycle.TENTATIVE
    last_seen_step: int = 0
    last_known_pose: Optional[Pose6D] = None
    label: str = "unknown"              # 语义标签，异步贴附，默认 unknown
    label_version: int = -1             # 贴标签时依据的快照版本
    confirm_frames: int = 0             # 连续稳定观测帧数（确认门计数）
    n_points: int = 0                   # 最近一次聚类点数
    surface_points: tuple = ()         # 代表性实测表面点，世界系
    centroid_var: float = 0.0           # 质心时间方差（噪声标定写入）

    def with_update(self, **kw) -> "Slot":
        return replace(self, **kw)


@dataclass(frozen=True)
class Event:
    """事件日志条目，只追加。类型：appear/disappear/split/merge/pose_update/label"""
    step: int
    kind: str
    slot_ids: tuple
    detail: str = ""
    version: int = -1


class ReasonCode:
    NO_OBSERVATION = "no_observation"
    STALE = "stale_observation"
    LOW_CONFIDENCE = "low_confidence"
    MARGIN_BELOW_SIGMA = "margin_below_3sigma"
    VERSION_MISMATCH = "version_mismatch"
    OK = "ok"
