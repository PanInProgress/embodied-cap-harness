"""相机观测 → 世界系点云。统一走 robosuite 官方变换，避免坐标系手写 bug。"""
from __future__ import annotations

import numpy as np
import robosuite.utils.camera_utils as CU


def calibrated_world_to_pixel(sim, camera_name, camera_height, camera_width):
    """Integer-index pixel centers for the MuJoCo raster (calibration v2).

    robosuite K uses width/2,height/2 at raster edges; actual pixel centers
    are i+.5,j+.5. Shift the projection so existing integer unprojection and
    nearest-center sampling use the same convention, including CAD rays.
    """
    projection = CU.get_camera_transform_matrix(sim,camera_name,camera_height,camera_width).copy()
    projection[0] -= .5*projection[2]
    projection[1] -= .5*projection[2]
    return projection


def depth_to_world_points(sim, camera_name: str, depth_img: np.ndarray,
                          height: int, width: int,
                          depth_range=(0.05, 5.0)) -> np.ndarray:
    """深度图 → (N,3) 世界系点云。depth_img 为 sim 原始深度 buffer。"""
    depth = np.squeeze(depth_img)
    real_depth = CU.get_real_depth_map(sim, depth)          # 归一化 buffer → 米
    return real_depth_to_world_points(sim, camera_name, real_depth,
                                      depth_range=depth_range)


def real_depth_to_world_points(sim, camera_name: str, real_depth: np.ndarray,
                               depth_range=(0.05, 5.0)) -> np.ndarray:
    """真实深度（米）→ (N,3) 世界系点云。噪声注入在 real_depth 域进行。"""
    h, w = real_depth.shape
    # 注意：robosuite 该函数名为 transform，实为 world→pixel 投影矩阵，
    # 反投影需取其逆（与 CU.transform_from_pixels_to_world 内部约定一致：
    # 齐次相机向量 [u*z, v*z, z, 1]，z 为沿光轴距离）
    world2pixel = calibrated_world_to_pixel(
        sim=sim, camera_name=camera_name, camera_height=h, camera_width=w)
    pixel2world = np.linalg.inv(world2pixel)
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    z = real_depth
    ones = np.ones_like(z)
    cam_pts = np.stack([us * z, vs * z, z, ones], axis=-1)   # (H,W,4)
    points = cam_pts @ pixel2world.T                          # (H,W,4)
    mask = (real_depth > depth_range[0]) & (real_depth < depth_range[1])
    return np.asarray(points[..., :3][mask], dtype=float)
