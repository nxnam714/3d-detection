"""3D Linear Algebra, SE(3) coordinate transforms, and Camera projection utilities."""

from .transforms import (
    apply_se3_transform,
    aggregate_lidar_sweeps,
    build_se3_matrix,
    compute_sensor_to_sensor_transform,
    invert_se3_matrix,
    quaternion_to_rotation_matrix,
    yaw_to_quaternion,
)
from .projection import (
    Box3D,
    pillarize_point_cloud_bev,
    project_box3d_to_image,
    project_points_to_image,
    update_intrinsics_after_image_aug,
)

__all__ = [
    "quaternion_to_rotation_matrix",
    "yaw_to_quaternion",
    "build_se3_matrix",
    "invert_se3_matrix",
    "apply_se3_transform",
    "compute_sensor_to_sensor_transform",
    "aggregate_lidar_sweeps",
    "Box3D",
    "project_points_to_image",
    "project_box3d_to_image",
    "update_intrinsics_after_image_aug",
    "pillarize_point_cloud_bev",
]
