"""Linear Algebra & Coordinate Frame Transformations for nuScenes 3D Detection.

Implements explicit SO(3) / SE(3) transformations following nuScenes conventions:
- Quaternions are ordered as q = [w, x, y, z] (scalar-first).
- Sensor -> Ego Vehicle -> Global -> Ego Vehicle (t') -> Target Sensor.
- Analytic SE(3) inversion: T^{-1} = [[R^T, -R^T t], [0, 1]] (avoids matrix inv instability).
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple
import numpy as np


def quaternion_to_rotation_matrix(q: Sequence[float]) -> np.ndarray:
    """Convert a nuScenes quaternion [w, x, y, z] into a 3x3 rotation matrix R in SO(3).

    Formula:
        R = [[1 - 2(y^2 + z^2),     2(xy - wz),         2(xz + wy)    ],
             [    2(xy + wz),   1 - 2(x^2 + z^2),       2(yz - wx)    ],
             [    2(xz - wy),       2(yz + wx),     1 - 2(x^2 + y^2)  ]]
    """
    q_arr = np.asarray(q, dtype=np.float64).reshape(4)
    norm = np.linalg.norm(q_arr)
    if norm < 1e-12:
        raise ValueError("Quaternion norm must be non-zero.")
    w, x, y, z = q_arr / norm

    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def yaw_to_quaternion(yaw_rad: float) -> np.ndarray:
    """Convert a Z-axis yaw angle (in radians) to quaternion [w, x, y, z]."""
    half = 0.5 * float(yaw_rad)
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


def build_se3_matrix(
    translation: Sequence[float],
    rotation_quat: Sequence[float],
) -> np.ndarray:
    """Build a 4x4 homogeneous transformation matrix T in SE(3) from t (3,) and q [w,x,y,z]."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quaternion_to_rotation_matrix(rotation_quat)
    T[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return T


def invert_se3_matrix(T: np.ndarray) -> np.ndarray:
    """Analytically invert a rigid-body 4x4 matrix T in SE(3).

    Uses R^{-1} = R^T for R in SO(3), yielding:
        T^{-1} = [[R^T, -R^T @ t],
                  [ 0 ,     1   ]]
    More numerically accurate and faster than general LU-based np.linalg.inv(T).
    """
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    R_T = R.T
    T_inv[:3, :3] = R_T
    T_inv[:3, 3] = -(R_T @ t)
    return T_inv


def apply_se3_transform(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply 4x4 SE(3) matrix T to 3D points of shape (N, C) where C >= 3.

    Columns 0:3 (x, y, z) are rotated and translated; any extra columns
    (e.g., intensity, ring index, relative timestamp dt) are preserved intact.
    """
    pts = np.asarray(points)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected points of shape (N, C>=3), got {pts.shape}.")

    out = pts.copy()
    if pts.shape[0] == 0:
        return out

    xyz = pts[:, :3].astype(np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    transformed_xyz = xyz @ R.T + t
    out[:, :3] = transformed_xyz.astype(pts.dtype if np.issubdtype(pts.dtype, np.floating) else np.float32)
    return out


def compute_sensor_to_sensor_transform(
    src_calib: Dict[str, Sequence[float]],
    src_ego_pose: Dict[str, Sequence[float]],
    dst_calib: Dict[str, Sequence[float]],
    dst_ego_pose: Dict[str, Sequence[float]],
) -> np.ndarray:
    """Compute the 4x4 matrix mapping 3D coordinates from `src` sensor at t_src to `dst` sensor at t_dst.

    Chain of transformations (nuScenes standard):
        P_dst = T_{ego_dst <- dst}^{-1}
              @ T_{global  <- ego_dst}^{-1}
              @ T_{global  <- ego_src}
              @ T_{ego_src <- src}
              @ P_src

    Each dict must contain keys `"translation"` ([x, y, z]) and `"rotation"` ([w, x, y, z]).
    Works both for:
      1) LiDAR (t_l) -> Camera_i (t_c) cross-sensor projection (accounting for rolling timestamp diff!)
      2) Past LiDAR sweep (t_k) -> Current keyframe LiDAR (t_ref) ego-motion compensation.
    """
    T_ego_src_from_src = build_se3_matrix(src_calib["translation"], src_calib["rotation"])
    T_global_from_ego_src = build_se3_matrix(src_ego_pose["translation"], src_ego_pose["rotation"])
    T_global_from_ego_dst = build_se3_matrix(dst_ego_pose["translation"], dst_ego_pose["rotation"])
    T_ego_dst_from_dst = build_se3_matrix(dst_calib["translation"], dst_calib["rotation"])

    T_dst_from_ego_dst = invert_se3_matrix(T_ego_dst_from_dst)
    T_ego_dst_from_global = invert_se3_matrix(T_global_from_ego_dst)

    return T_dst_from_ego_dst @ T_ego_dst_from_global @ T_global_from_ego_src @ T_ego_src_from_src


def aggregate_lidar_sweeps(
    ref_points: np.ndarray,
    ref_timestamp_us: int,
    ref_calib: Dict[str, Sequence[float]],
    ref_ego_pose: Dict[str, Sequence[float]],
    past_sweeps: Iterable[Tuple[np.ndarray, int, Dict[str, Sequence[float]], Dict[str, Sequence[float]]]],
    min_self_radius: float = 1.5,
) -> np.ndarray:
    """Aggregate reference LiDAR keyframe + multiple past sweeps with Ego-motion compensation.

    Why nuScenes 3D detectors (PointPillars / CenterPoint / BEVFusion) use 10 sweeps:
      - A single 32-beam LiDAR scan is sparse (~30k points); 10 sweeps (~0.5s window at 20Hz)
        densify the scene ~10x (~250k-300k points).
      - Appending the relative time lag `dt` (in seconds) as the 5th feature channel `[x, y, z, intensity, dt]`
        enables the network to regress object velocity vectors `(vx, vy)` directly from static/moving trails!

    Args:
        ref_points: Keyframe point cloud (N0, >=4) with `[x, y, z, intensity, ...]`.
        ref_timestamp_us: Reference keyframe timestamp in microseconds.
        ref_calib: Reference LiDAR calibrated_sensor dict (`translation`, `rotation`).
        ref_ego_pose: Reference ego_pose dict (`translation`, `rotation`).
        past_sweeps: Iterable of `(sweep_points, sweep_timestamp_us, sweep_calib, sweep_ego_pose)`.
        min_self_radius: Drop points within this XY radius (meters) on each sweep to remove ego-vehicle hits.

    Returns:
        Aggregated float32 array of shape `(N_total, 5)` with columns `[x, y, z, intensity, dt_seconds]`.
    """
    def _filter_ego(pts: np.ndarray) -> np.ndarray:
        if min_self_radius <= 0.0 or pts.shape[0] == 0:
            return pts
        r2 = pts[:, 0] ** 2 + pts[:, 1] ** 2
        return pts[r2 >= (min_self_radius ** 2)]

    ref_clean = _filter_ego(np.asarray(ref_points, dtype=np.float32))
    dt_ref = np.zeros((ref_clean.shape[0], 1), dtype=np.float32)
    clouds = [np.hstack([ref_clean[:, :4], dt_ref])]

    for sweep_pts, sweep_ts_us, sweep_calib, sweep_ego in past_sweeps:
        sweep_clean = _filter_ego(np.asarray(sweep_pts, dtype=np.float32))
        if sweep_clean.shape[0] == 0:
            continue
        T_ref_from_sweep = compute_sensor_to_sensor_transform(
            src_calib=sweep_calib,
            src_ego_pose=sweep_ego,
            dst_calib=ref_calib,
            dst_ego_pose=ref_ego_pose,
        )
        aligned_xyz_i = apply_se3_transform(sweep_clean[:, :4], T_ref_from_sweep)
        dt_sec = float(ref_timestamp_us - sweep_ts_us) * 1e-6
        dt_col = np.full((aligned_xyz_i.shape[0], 1), dt_sec, dtype=np.float32)
        clouds.append(np.hstack([aligned_xyz_i, dt_col]))

    return np.vstack(clouds).astype(np.float32)
