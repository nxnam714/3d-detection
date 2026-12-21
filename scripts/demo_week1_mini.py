#!/usr/bin/env python3
"""Week 1 Standalone Demo Script on `nuScenes v1.0-mini` (Zero heavy framework required!).

Reads nuScenes JSON tables directly (no `nuscenes-devkit` installation issues needed!), performs:
1. 1-Sweep vs. 10-Sweep Ego-Motion Compensated LiDAR Aggregation (`src.geometry.transforms`)
2. 2D BEV Pillarization visualization (`src.geometry.projection.pillarize_point_cloud_bev`)
3. 3D Bounding Box & LiDAR Depth Projection onto all 6 Surround Cameras (`src.visualization.render_360`)

Usage (after unpacking v1.0-mini into ./data/nuscenes):
    python3 scripts/demo_week1_mini.py --dataroot ./data/nuscenes --version v1.0-mini --out-dir ./outputs/week1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.geometry.projection import Box3D, pillarize_point_cloud_bev
from src.geometry.transforms import (
    aggregate_lidar_sweeps,
    apply_se3_transform,
    build_se3_matrix,
    compute_sensor_to_sensor_transform,
    invert_se3_matrix,
)
from src.visualization.render_360 import (
    NUSCENES_6_CAM_LAYOUT,
    compose_surround_and_bev_canvas,
    draw_3d_boxes_and_points_on_camera,
    render_bev_panel,
)


CATEGORY_TO_DETECTION_CLASS: Dict[str, str] = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.trailer": "trailer",
    "vehicle.construction": "construction_vehicle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "movable_object.trafficcone": "traffic_cone",
    "movable_object.barrier": "barrier",
}


def _load_table_by_token(meta_dir: Path, name: str) -> Dict[str, dict]:
    with open(meta_dir / f"{name}.json", "r", encoding="utf-8") as f:
        rows = json.load(f)
    return {r["token"]: r for r in rows}


def _map_category_name(cat_name: str) -> str:
    for prefix, det_cls in CATEGORY_TO_DETECTION_CLASS.items():
        if cat_name.startswith(prefix):
            return det_cls
    return "car"


def run_demo(dataroot: Path, version: str, sample_index: int, out_dir: Path) -> None:
    meta_dir = dataroot / version
    if not meta_dir.exists():
        raise FileNotFoundError(f"Metadata folder not found: {meta_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Week1 Demo] Loading nuScenes tables from {meta_dir} ...")

    samples = list(_load_table_by_token(meta_dir, "sample").values())
    sample_data = _load_table_by_token(meta_dir, "sample_data")
    calibrated_sensor = _load_table_by_token(meta_dir, "calibrated_sensor")
    ego_pose = _load_table_by_token(meta_dir, "ego_pose")
    sensor_tbl = _load_table_by_token(meta_dir, "sensor")
    instance_tbl = _load_table_by_token(meta_dir, "instance")
    category_tbl = _load_table_by_token(meta_dir, "category")
    with open(meta_dir / "sample_annotation.json", "r", encoding="utf-8") as f:
        all_anns = json.load(f)

    sample = samples[min(sample_index, len(samples) - 1)]
    sample_token = sample["token"]

    # Index sample_data records belonging to this sample by channel name
    channel_sd: Dict[str, dict] = {}
    for sd in sample_data.values():
        if sd["sample_token"] == sample_token and sd["is_key_frame"]:
            calib = calibrated_sensor[sd["calibrated_sensor_token"]]
            chan = sensor_tbl[calib["sensor_token"]]["channel"]
            channel_sd[chan] = sd

    lidar_sd = channel_sd["LIDAR_TOP"]
    lidar_calib = calibrated_sensor[lidar_sd["calibrated_sensor_token"]]
    lidar_ego = ego_pose[lidar_sd["ego_pose_token"]]
    ref_points = np.fromfile(dataroot / lidar_sd["filename"], dtype=np.float32).reshape(-1, 5)

    # Traverse backward via `prev` pointers to collect up to 9 past LiDAR sweeps (total 10 sweeps)
    past_sweeps: List[Tuple[np.ndarray, int, dict, dict]] = []
    cur_sd = lidar_sd
    for _ in range(9):
        if not cur_sd["prev"]:
            break
        cur_sd = sample_data[cur_sd["prev"]]
        sw_pts = np.fromfile(dataroot / cur_sd["filename"], dtype=np.float32).reshape(-1, 5)
        sw_calib = calibrated_sensor[cur_sd["calibrated_sensor_token"]]
        sw_ego = ego_pose[cur_sd["ego_pose_token"]]
        past_sweeps.append((sw_pts, cur_sd["timestamp"], sw_calib, sw_ego))

    points_1_sweep = aggregate_lidar_sweeps(ref_points, lidar_sd["timestamp"], lidar_calib, lidar_ego, [])
    points_10_sweeps = aggregate_lidar_sweeps(ref_points, lidar_sd["timestamp"], lidar_calib, lidar_ego, past_sweeps)
    print(
        f"[Week1 Demo] 1-Sweep points: {points_1_sweep.shape[0]:,} | "
        f"10-Sweep Ego-Motion Compensated points: {points_10_sweeps.shape[0]:,}"
    )

    # Build Global -> Reference LiDAR transform for Ground-Truth 3D boxes
    T_global_from_lidar = build_se3_matrix(lidar_ego["translation"], lidar_ego["rotation"]) @ build_se3_matrix(
        lidar_calib["translation"], lidar_calib["rotation"]
    )
    T_lidar_from_global = invert_se3_matrix(T_global_from_lidar)

    boxes_global: List[Box3D] = []
    for ann in all_anns:
        if ann["sample_token"] != sample_token:
            continue
        inst = instance_tbl[ann["instance_token"]]
        cat_name = category_tbl[inst["category_token"]]["name"]
        if not any(cat_name.startswith(k) for k in CATEGORY_TO_DETECTION_CLASS):
            continue
        boxes_global.append(
            Box3D(
                center=ann["translation"],
                size_wlh=ann["size"],
                rotation_quat=ann["rotation"],
                label=_map_category_name(cat_name),
            )
        )

    boxes_lidar = [b.transformed(T_lidar_from_global) for b in boxes_global]

    # Render 6 Surround Cameras
    cam_panels: Dict[str, Image.Image] = {}
    for row in NUSCENES_6_CAM_LAYOUT:
        for cam_name in row:
            cam_sd = channel_sd[cam_name]
            cam_calib = calibrated_sensor[cam_sd["calibrated_sensor_token"]]
            cam_ego = ego_pose[cam_sd["ego_pose_token"]]
            K = np.asarray(cam_calib["camera_intrinsic"], dtype=np.float64)

            T_cam_from_lidar = compute_sensor_to_sensor_transform(
                src_calib=lidar_calib,
                src_ego_pose=lidar_ego,
                dst_calib=cam_calib,
                dst_ego_pose=cam_ego,
            )
            pts_cam = apply_se3_transform(points_1_sweep, T_cam_from_lidar)
            boxes_cam = [b.transformed(T_cam_from_lidar) for b in boxes_lidar]

            img = Image.open(dataroot / cam_sd["filename"])
            cam_panels[cam_name] = draw_3d_boxes_and_points_on_camera(
                image=img,
                intrinsic_K=K,
                boxes_cam=boxes_cam,
                points_cam=pts_cam,
                camera_name=cam_name,
            )

    bev_img = render_bev_panel(points_10_sweeps, boxes_lidar=boxes_lidar)
    pano = compose_surround_and_bev_canvas(cam_panels, bev_img)
    pano_path = out_dir / "surround_360_bev.png"
    pano.save(pano_path)
    print(f"[Week1 Demo] Saved 6-Camera + BEV panoramic canvas -> {pano_path}")

    # Save 1-sweep vs 10-sweep Pillarization pseudo-image comparison for Report Section 2
    dens_1, _ = pillarize_point_cloud_bev(points_1_sweep)
    dens_10, _ = pillarize_point_cloud_bev(points_10_sweeps)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=140)
    axes[0].imshow(dens_1, cmap="magma", origin="lower")
    axes[0].set_title(f"PointPillars BEV Density (1 Sweep: {points_1_sweep.shape[0]:,} pts)")
    axes[1].imshow(dens_10, cmap="magma", origin="lower")
    axes[1].set_title(f"PointPillars BEV Density (10 Sweeps: {points_10_sweeps.shape[0]:,} pts)")
    for ax in axes:
        ax.set_xlabel("X Pillar Index (0.2m)")
        ax.set_ylabel("Y Pillar Index (0.2m)")
    fig.tight_layout()
    pillar_path = out_dir / "multisweep_pillar_comparison.png"
    fig.savefig(pillar_path)
    plt.close(fig)
    print(f"[Week1 Demo] Saved Pillarization BEV comparison -> {pillar_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Week 1 Geometry & 360 Visualization on nuScenes v1.0-mini.")
    parser.add_argument("--dataroot", type=Path, default=Path("./data/nuscenes"))
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs/week1"))
    args = parser.parse_args()
    run_demo(args.dataroot, args.version, args.sample_index, args.out_dir)


if __name__ == "__main__":
    main()
