"""Unit tests verifying 3D Linear Algebra, Multi-Sweep Ego-Motion, Camera Projection, Rendering & Tar Packing."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.data_utils.fast_tar_packer import (
    LIDAR_FULL_PREFIXES,
    MULTIMODAL_KEYFRAME_PREFIXES,
    build_filtered_uncompressed_tar,
)
from src.data_utils.scene_weather_split import classify_nuscenes_scenes_by_condition
from src.geometry.projection import (
    Box3D,
    pillarize_point_cloud_bev,
    project_box3d_to_image,
    project_points_to_image,
    update_intrinsics_after_image_aug,
)
from src.geometry.transforms import (
    aggregate_lidar_sweeps,
    apply_se3_transform,
    build_se3_matrix,
    invert_se3_matrix,
    quaternion_to_rotation_matrix,
    yaw_to_quaternion,
)
from src.visualization.render_360 import (
    NUSCENES_6_CAM_LAYOUT,
    compose_surround_and_bev_canvas,
    draw_3d_boxes_and_points_on_camera,
    render_bev_panel,
)


class TestGeometryAndPipeline(unittest.TestCase):
    def test_quaternion_so3_properties(self) -> None:
        q = [0.65, -0.21, 0.34, 0.64]
        R = quaternion_to_rotation_matrix(q)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)

        # 90 deg yaw maps +X -> +Y
        R_90 = quaternion_to_rotation_matrix(yaw_to_quaternion(np.pi / 2.0))
        np.testing.assert_allclose(R_90 @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), atol=1e-12)

    def test_analytic_se3_inverse(self) -> None:
        T = build_se3_matrix([12.5, -4.2, 1.75], [0.8, 0.1, -0.2, 0.55])
        T_inv = invert_se3_matrix(T)
        np.testing.assert_allclose(T @ T_inv, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(T_inv, np.linalg.inv(T), atol=1e-12)

    def test_multisweep_ego_motion_aligns_static_landmark(self) -> None:
        # Static landmark in Global coordinates:
        landmark_global = np.array([[35.0, -6.0, 1.2, 42.0]], dtype=np.float64)
        lidar_calib = {"translation": [0.9, 0.0, 1.8], "rotation": [1.0, 0.0, 0.0, 0.0]}
        T_ego_from_lidar = build_se3_matrix(lidar_calib["translation"], lidar_calib["rotation"])

        # Past sweep at t = 1_000_000 us (ego at origin, yaw = 0)
        ego_past = {"translation": [0.0, 0.0, 0.0], "rotation": yaw_to_quaternion(0.0).tolist()}
        T_global_from_lidar_past = build_se3_matrix(ego_past["translation"], ego_past["rotation"]) @ T_ego_from_lidar
        pt_in_past_lidar = apply_se3_transform(landmark_global, invert_se3_matrix(T_global_from_lidar_past))

        # Reference keyframe at t = 1_500_000 us (ego moved +8m forward, +1.5m left, turned 20 deg)
        ego_ref = {"translation": [8.0, 1.5, 0.0], "rotation": yaw_to_quaternion(np.deg2rad(20.0)).tolist()}
        T_global_from_lidar_ref = build_se3_matrix(ego_ref["translation"], ego_ref["rotation"]) @ T_ego_from_lidar
        pt_in_ref_lidar = apply_se3_transform(landmark_global, invert_se3_matrix(T_global_from_lidar_ref))

        merged = aggregate_lidar_sweeps(
            ref_points=pt_in_ref_lidar.astype(np.float32),
            ref_timestamp_us=1_500_000,
            ref_calib=lidar_calib,
            ref_ego_pose=ego_ref,
            past_sweeps=[(pt_in_past_lidar.astype(np.float32), 1_000_000, lidar_calib, ego_past)],
            min_self_radius=0.5,
        )

        self.assertEqual(merged.shape, (2, 5))
        # Both sweeps must place the static landmark at the exact same reference LiDAR XYZ!
        np.testing.assert_allclose(merged[0, :3], merged[1, :3], atol=1e-4)
        self.assertAlmostEqual(float(merged[0, 4]), 0.0, places=5)
        self.assertAlmostEqual(float(merged[1, 4]), 0.5, places=5)

    def test_camera_projection_and_aug_intrinsics_consistency(self) -> None:
        K = np.array([[1260.0, 0.0, 800.0], [0.0, 1260.0, 450.0], [0.0, 0.0, 1.0]])
        pt_cam = np.array([[3.5, -1.2, 20.0]])  # 20m in front of camera
        uv_orig, depths, mask = project_points_to_image(pt_cam, K, image_hw=(900, 1600))
        self.assertTrue(bool(mask[0]))
        self.assertAlmostEqual(float(depths[0]), 20.0, places=6)

        # Resize 0.5x -> (450, 800), crop (20, 30), horizontal flip across final width 760
        K_aug = update_intrinsics_after_image_aug(
            K,
            resize_scale_xy=(0.5, 0.5),
            crop_top_left_xy=(20.0, 30.0),
            flip_horizontal=True,
            final_width=760,
        )
        u_expected = (760 - 1) - (0.5 * uv_orig[0, 0] - 20.0)
        v_expected = 0.5 * uv_orig[0, 1] - 30.0

        # Back-projecting augmented pixel through K_aug^{-1} at depth Z=20 must recover original 3D point!
        homog_aug_px = np.array([u_expected, v_expected, 1.0])
        recovered_3d = 20.0 * (np.linalg.inv(K_aug) @ homog_aug_px)
        np.testing.assert_allclose(recovered_3d, pt_cam[0], atol=1e-9)

    def test_pillarization_and_360_rendering(self) -> None:
        rng = np.random.default_rng(42)
        pts = rng.uniform(-30.0, 30.0, size=(1500, 5)).astype(np.float32)
        pts[:, 2] = rng.uniform(-1.8, 1.5, size=(1500,)).astype(np.float32)

        dens, max_h = pillarize_point_cloud_bev(pts)
        self.assertEqual(dens.shape, (512, 512))
        self.assertEqual(max_h.shape, (512, 512))
        self.assertGreater(float(dens.max()), 0.0)

        box_cam = Box3D.from_yaw(center=[1.0, 0.5, 14.0], size_wlh=[1.9, 4.6, 1.6], yaw_rad=0.1, velocity=[4.0, 0.5])
        K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]])
        uv_box = project_box3d_to_image(box_cam, K, image_hw=(360, 640))
        self.assertIsNotNone(uv_box)
        self.assertEqual(uv_box.shape, (8, 2))

        dummy_img = Image.new("RGB", (640, 360), (30, 40, 55))
        cam_panels = {}
        for row in NUSCENES_6_CAM_LAYOUT:
            for cam_name in row:
                cam_panels[cam_name] = draw_3d_boxes_and_points_on_camera(
                    dummy_img, K, [box_cam], points_cam=np.array([[0.0, 0.0, 12.0]]), camera_name=cam_name
                )
        bev = render_bev_panel(pts, [box_cam])
        pano = compose_surround_and_bev_canvas(cam_panels, bev)
        self.assertEqual(pano.size, (420 * 3 + 472, 472))

    def test_fast_tar_packer_and_weather_split_and_notebooks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_tgz = tmp_path / "part01.tgz"
            members = {
                "v1.0-trainval/scene.json": json.dumps(
                    [
                        {"name": "scene-0001", "description": "Sunny construction zone"},
                        {"name": "scene-0002", "description": "Night, heavy rain at intersection"},
                    ]
                ).encode("utf-8"),
                "samples/LIDAR_TOP/frame1.pcd.bin": b"lidar_keyframe_bytes",
                "sweeps/LIDAR_TOP/sweep1.pcd.bin": b"lidar_sweep_bytes",
                "samples/CAM_FRONT/img1.jpg": b"cam_keyframe_bytes",
                "sweeps/CAM_FRONT/unused_sweep.jpg": b"unused_heavy_cam_sweep",
            }
            with tarfile.open(src_tgz, "w:gz") as tf:
                for name, payload in members.items():
                    info = tarfile.TarInfo(name=name)
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))

            lidar_tar = tmp_path / "lidar_full.tar"
            mm_tar = tmp_path / "multimodal.tar"
            n_lidar, _ = build_filtered_uncompressed_tar([src_tgz], lidar_tar, LIDAR_FULL_PREFIXES, verbose=False)
            n_mm, _ = build_filtered_uncompressed_tar([src_tgz], mm_tar, MULTIMODAL_KEYFRAME_PREFIXES, verbose=False)

            self.assertEqual(n_lidar, 3)  # scene.json + samples/LIDAR_TOP + sweeps/LIDAR_TOP
            self.assertEqual(n_mm, 4)     # + samples/CAM_FRONT (excludes sweeps/CAM_FRONT!)

            scene_json = tmp_path / "scene.json"
            scene_json.write_bytes(members["v1.0-trainval/scene.json"])
            buckets = classify_nuscenes_scenes_by_condition(scene_json)
            self.assertEqual(buckets["day_clear"], ["scene-0001"])
            self.assertEqual(buckets["night_and_rain"], ["scene-0002"])

        # Validate all 3 Colab notebooks parse cleanly as nbformat v4 JSON
        nb_dir = Path(__file__).resolve().parents[1] / "notebooks"
        for nb_file in sorted(nb_dir.glob("*.ipynb")):
            data = json.loads(nb_file.read_text(encoding="utf-8"))
            self.assertEqual(data["nbformat"], 4)
            self.assertGreaterEqual(len(data["cells"]), 3)


if __name__ == "__main__":
    unittest.main()
