"""3D Bounding Box Parameterization, Camera Projection, Image Augmentation K-Update & Pillarization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple
import numpy as np

from .transforms import quaternion_to_rotation_matrix, yaw_to_quaternion


# 12 edges connecting the 8 corners of a 3D bounding box:
# Corners 0..3: Front face (top-left, top-right, bottom-right, bottom-left or standard nuScenes order)
# Corners 4..7: Rear face
BOX3D_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # Front face
    (4, 5), (5, 6), (6, 7), (7, 4),  # Rear face
    (0, 4), (1, 5), (2, 6), (3, 7),  # Connecting edges
)


@dataclass
class Box3D:
    """3D Bounding Box in nuScenes convention.

    Attributes:
        center: (x, y, z) box center in meters.
        size_wlh: (width, length, height) in meters — note nuScenes uses (w, l, h) where
                  length is along local +X (heading) and width is along local +Y!
        rotation_quat: Quaternion [w, x, y, z] defining 3D orientation.
        velocity: (vx, vy) horizontal velocity in m/s.
        label: Semantic class name (e.g. 'car', 'pedestrian').
        score: Detection confidence in [0, 1] (1.0 for Ground Truth).
    """

    center: np.ndarray
    size_wlh: np.ndarray
    rotation_quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    velocity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))
    label: str = "car"
    score: float = 1.0

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, dtype=np.float64).reshape(3)
        self.size_wlh = np.asarray(self.size_wlh, dtype=np.float64).reshape(3)
        self.rotation_quat = np.asarray(self.rotation_quat, dtype=np.float64).reshape(4)
        self.velocity = np.asarray(self.velocity, dtype=np.float64).reshape(2)

    @classmethod
    def from_yaw(
        cls,
        center: Sequence[float],
        size_wlh: Sequence[float],
        yaw_rad: float,
        velocity: Sequence[float] = (0.0, 0.0),
        label: str = "car",
        score: float = 1.0,
    ) -> "Box3D":
        """Construct a Box3D directly from (x, y, z, w, l, h, yaw_rad)."""
        return cls(
            center=np.asarray(center, dtype=np.float64),
            size_wlh=np.asarray(size_wlh, dtype=np.float64),
            rotation_quat=yaw_to_quaternion(yaw_rad),
            velocity=np.asarray(velocity, dtype=np.float64),
            label=label,
            score=score,
        )

    @property
    def rotation_matrix(self) -> np.ndarray:
        return quaternion_to_rotation_matrix(self.rotation_quat)

    @property
    def yaw(self) -> float:
        """Heading angle around +Z axis in radians."""
        v = self.rotation_matrix @ np.array([1.0, 0.0, 0.0])
        return float(np.arctan2(v[1], v[0]))

    def corners_3d(self) -> np.ndarray:
        """Return 8 corners of shape (3, 8). First 4 corners are the front face (+X local)."""
        w, l, h = self.size_wlh
        x_corners = (l / 2.0) * np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.float64)
        y_corners = (w / 2.0) * np.array([1, -1, -1, 1, 1, -1, -1, 1], dtype=np.float64)
        z_corners = (h / 2.0) * np.array([1, 1, -1, -1, 1, 1, -1, -1], dtype=np.float64)

        local_corners = np.vstack([x_corners, y_corners, z_corners])  # (3, 8)
        world_corners = (self.rotation_matrix @ local_corners) + self.center[:, None]
        return world_corners

    def transformed(self, T: np.ndarray) -> "Box3D":
        """Return a new Box3D transformed by a 4x4 rigid-body matrix T in SE(3)."""
        R_T = T[:3, :3]
        t_T = T[:3, 3]
        new_center = R_T @ self.center + t_T
        new_R = R_T @ self.rotation_matrix
        # Extract yaw quaternion or full SO(3) -> quaternion
        new_quat = _rotation_matrix_to_quaternion(new_R)
        vel_3d = np.array([self.velocity[0], self.velocity[1], 0.0], dtype=np.float64)
        new_vel = (R_T @ vel_3d)[:2]
        return Box3D(
            center=new_center,
            size_wlh=self.size_wlh.copy(),
            rotation_quat=new_quat,
            velocity=new_vel,
            label=self.label,
            score=self.score,
        )


def _rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 orthogonal rotation matrix R in SO(3) to unit quaternion [w, x, y, z]."""
    tr = float(np.trace(R))
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def project_points_to_image(
    points_cam: np.ndarray,
    intrinsic_K: np.ndarray,
    image_hw: Optional[Tuple[int, int]] = None,
    min_depth: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D points in Camera coordinate frame (+Z forward) onto 2D pixel plane.

    Perspective equation:
        s * [u, v, 1]^T = K @ [X, Y, Z]^T,  with s = Z > min_depth.

    Args:
        points_cam: Array of shape (N, >=3) in camera coordinates (X right, Y down, Z forward).
        intrinsic_K: Camera intrinsic matrix of shape (3, 3).
        image_hw: Optional (height, width) to filter pixels inside [0, W) x [0, H).
        min_depth: Minimum valid depth Z in meters.

    Returns:
        uv_valid: (M, 2) projected pixel coordinates [u, v] for valid points.
        depths_valid: (M,) depth values Z in meters.
        valid_mask: (N,) boolean mask over input points.
    """
    pts = np.asarray(points_cam, dtype=np.float64)
    K = np.asarray(intrinsic_K, dtype=np.float64).reshape(3, 3)

    if pts.shape[0] == 0:
        return np.zeros((0, 2)), np.zeros((0,)), np.zeros((0,), dtype=bool)

    xyz = pts[:, :3]
    depths = xyz[:, 2]
    valid = depths > min_depth

    # Project all points safely (avoid div-by-zero on invalid points)
    safe_z = np.where(valid, depths, 1.0)
    proj = (xyz @ K.T)
    u = proj[:, 0] / safe_z
    v = proj[:, 1] / safe_z

    if image_hw is not None:
        H, W = image_hw
        valid = valid & (u >= 0.0) & (u < float(W)) & (v >= 0.0) & (v < float(H))

    uv = np.stack([u[valid], v[valid]], axis=-1)
    return uv, depths[valid], valid


def project_box3d_to_image(
    box_cam: Box3D,
    intrinsic_K: np.ndarray,
    image_hw: Optional[Tuple[int, int]] = None,
    min_depth: float = 0.2,
) -> Optional[np.ndarray]:
    """Project an entire 3D bounding box (in camera frame) to 8 2D corners (8, 2).

    Returns None if any corner is behind the camera plane (Z <= min_depth) or if
    `image_hw` is provided and the entire box falls completely outside the image frame.
    """
    corners_3d = box_cam.corners_3d().T  # (8, 3)
    if np.any(corners_3d[:, 2] <= min_depth):
        return None

    K = np.asarray(intrinsic_K, dtype=np.float64).reshape(3, 3)
    proj = corners_3d @ K.T
    uv = proj[:, :2] / corners_3d[:, 2:3]  # (8, 2)

    if image_hw is not None:
        H, W = image_hw
        in_x = (uv[:, 0] >= 0.0) & (uv[:, 0] < float(W))
        in_y = (uv[:, 1] >= 0.0) & (uv[:, 1] < float(H))
        if not np.any(in_x & in_y):
            return None

    return uv


def update_intrinsics_after_image_aug(
    intrinsic_K: np.ndarray,
    resize_scale_xy: Tuple[float, float] = (1.0, 1.0),
    crop_top_left_xy: Tuple[float, float] = (0.0, 0.0),
    flip_horizontal: bool = False,
    final_width: Optional[int] = None,
) -> np.ndarray:
    """Compute updated camera intrinsic matrix K' = A_aug @ K after 2D image preprocessing.

    Essential in Multi-view Camera BEV models (BEVDepth, BEVFormer, BEVFusion):
    whenever an image is resized, cropped, or horizontally flipped during data augmentation,
    the geometric ray back-projection X_cam = Z * (K')^{-1} [u', v', 1]^T ONLY stays consistent
    if K is multiplied on the left by the exact 2D homogeneous pixel affine transform A_aug!
    """
    K = np.asarray(intrinsic_K, dtype=np.float64).reshape(3, 3)
    sx, sy = float(resize_scale_xy[0]), float(resize_scale_xy[1])
    cx_crop, cy_crop = float(crop_top_left_xy[0]), float(crop_top_left_xy[1])

    A_resize = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    A_crop = np.array([[1.0, 0.0, -cx_crop], [0.0, 1.0, -cy_crop], [0.0, 0.0, 1.0]], dtype=np.float64)
    A_aug = A_crop @ A_resize

    if flip_horizontal:
        if final_width is None:
            raise ValueError("`final_width` is required when `flip_horizontal=True`.")
        A_flip = np.array(
            [[-1.0, 0.0, float(final_width - 1)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        A_aug = A_flip @ A_aug

    return A_aug @ K


def pillarize_point_cloud_bev(
    points: np.ndarray,
    pc_range: Sequence[float] = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0),
    pillar_size_xy: Tuple[float, float] = (0.2, 0.2),
) -> Tuple[np.ndarray, np.ndarray]:
    """Discretize a 3D point cloud into a 2D Bird's-Eye View Pillar grid (PointPillars intuition).

    Computes two 2D pseudo-image channels over the BEV grid (H_grid, W_grid):
      1. Log-density channel: log1p(point_count_per_pillar)
      2. Max-height channel: maximum normalized Z height in each pillar

    Args:
        points: (N, >=3) LiDAR points `[x, y, z, ...]`.
        pc_range: `[x_min, y_min, z_min, x_max, y_max, z_max]` in meters (nuScenes standard: +-51.2m).
        pillar_size_xy: `(dx, dy)` pillar resolution in meters (default 0.2m -> 512x512 BEV grid).

    Returns:
        density_map: (H_grid, W_grid) float32 log point count per pillar.
        max_height_map: (H_grid, W_grid) float32 normalized max Z in [0, 1] per occupied pillar.
    """
    x_min, y_min, z_min, x_max, y_max, z_max = [float(v) for v in pc_range]
    dx, dy = float(pillar_size_xy[0]), float(pillar_size_xy[1])

    W_grid = int(np.round((x_max - x_min) / dx))
    H_grid = int(np.round((y_max - y_min) / dy))

    density = np.zeros((H_grid, W_grid), dtype=np.float32)
    max_height = np.zeros((H_grid, W_grid), dtype=np.float32)

    pts = np.asarray(points, dtype=np.float32)
    if pts.shape[0] == 0:
        return density, max_height

    in_range = (
        (pts[:, 0] >= x_min) & (pts[:, 0] < x_max)
        & (pts[:, 1] >= y_min) & (pts[:, 1] < y_max)
        & (pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)
    )
    pts_valid = pts[in_range]
    if pts_valid.shape[0] == 0:
        return density, max_height

    ix = np.clip(((pts_valid[:, 0] - x_min) / dx).astype(np.int32), 0, W_grid - 1)
    iy = np.clip(((pts_valid[:, 1] - y_min) / dy).astype(np.int32), 0, H_grid - 1)
    norm_z = (pts_valid[:, 2] - z_min) / max(z_max - z_min, 1e-6)

    np.add.at(density, (iy, ix), 1.0)
    np.maximum.at(max_height, (iy, ix), norm_z)

    return np.log1p(density), max_height
