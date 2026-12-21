"""Zero-OpenCV-dependency (PIL + NumPy) 6-Camera Surround + 3D BEV Renderer.

Produces publication-grade diagnostic panels and demo video frames showing:
1) Top panel: 6 surround cameras (FRONT_LEFT, FRONT, FRONT_RIGHT / BACK_LEFT, BACK, BACK_RIGHT)
   with depth-colored LiDAR points + 3D Bounding Box wireframes + front-face heading cross.
2) Bottom/Right panel: High-contrast dark-theme Bird's-Eye View (BEV) map with range rings
   (15m, 30m, 45m), LiDAR point cloud, rotated 3D boxes, and predicted velocity vectors (vx, vy).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image, ImageDraw

from src.geometry.projection import (
    BOX3D_EDGES,
    Box3D,
    project_box3d_to_image,
    project_points_to_image,
)


CLASS_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "car": (255, 158, 0),
    "truck": (255, 99, 71),
    "bus": (255, 69, 0),
    "trailer": (255, 140, 0),
    "construction_vehicle": (233, 150, 70),
    "pedestrian": (0, 207, 255),
    "motorcycle": (255, 61, 99),
    "bicycle": (220, 20, 60),
    "traffic_cone": (46, 213, 115),
    "barrier": (178, 190, 195),
}

NUSCENES_6_CAM_LAYOUT: Tuple[Tuple[str, str, str], Tuple[str, str, str]] = (
    ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"),
    ("CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"),
)


def _depth_to_rgb(depths: np.ndarray, max_depth: float = 50.0) -> np.ndarray:
    """Map depth values in [0, max_depth] meters to a turbo-like RGB colormap (N, 3) uint8."""
    t = np.clip(depths / max_depth, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def draw_3d_boxes_and_points_on_camera(
    image: Image.Image,
    intrinsic_K: np.ndarray,
    boxes_cam: Sequence[Box3D],
    points_cam: Optional[np.ndarray] = None,
    camera_name: str = "",
    point_radius: int = 1,
    box_line_width: int = 2,
) -> Image.Image:
    """Overlay depth-colored LiDAR points and 3D bounding box wireframes onto a camera image."""
    canvas_arr = np.asarray(image.convert("RGB")).copy()
    H, W = canvas_arr.shape[:2]

    # Fast vectorized pixel splatting for projected LiDAR points
    if points_cam is not None and points_cam.shape[0] > 0:
        uv, depths, _ = project_points_to_image(points_cam, intrinsic_K, image_hw=(H, W), min_depth=0.8)
        if uv.shape[0] > 0:
            colors = _depth_to_rgb(depths, max_depth=50.0)
            px = uv[:, 0].astype(np.int32)
            py = uv[:, 1].astype(np.int32)
            for dx in range(-point_radius, point_radius + 1):
                for dy in range(-point_radius, point_radius + 1):
                    x_idx = np.clip(px + dx, 0, W - 1)
                    y_idx = np.clip(py + dy, 0, H - 1)
                    canvas_arr[y_idx, x_idx] = colors

    pil_img = Image.fromarray(canvas_arr)
    draw = ImageDraw.Draw(pil_img)

    for box in boxes_cam:
        uv_corners = project_box3d_to_image(box, intrinsic_K, image_hw=(H, W), min_depth=0.3)
        if uv_corners is None:
            continue
        color = CLASS_COLORS_RGB.get(box.label, (0, 255, 128))
        pts_2d = [(float(p[0]), float(p[1])) for p in uv_corners]

        for i, j in BOX3D_EDGES:
            draw.line([pts_2d[i], pts_2d[j]], fill=color, width=box_line_width)

        # Draw diagonal cross on the front face (corners 0..3) to clearly show heading direction
        draw.line([pts_2d[0], pts_2d[2]], fill=color, width=max(1, box_line_width - 1))
        draw.line([pts_2d[1], pts_2d[3]], fill=color, width=max(1, box_line_width - 1))

    if camera_name:
        draw.rectangle([(8, 8), (8 + 10 * len(camera_name) + 12, 32)], fill=(15, 20, 30))
        draw.text((14, 13), camera_name, fill=(240, 245, 255))

    return pil_img


def render_bev_panel(
    points_lidar: np.ndarray,
    boxes_lidar: Sequence[Box3D],
    gt_boxes_lidar: Optional[Sequence[Box3D]] = None,
    bev_size_px: int = 720,
    max_range_m: float = 55.0,
) -> Image.Image:
    """Render a Bird's-Eye View (BEV) panel in LiDAR frame (+X right or +X up ego-forward).

    Convention on panel:
      - Ego vehicle is at center (bev_size_px/2, bev_size_px/2) facing UP (+X_lidar -> UP, +Y_lidar -> LEFT).
      - Concentric range rings at 15m, 30m, 45m.
      - Ground-truth boxes (if provided) drawn in dashed/thin white-green; predictions in class colors
        with heading stem and velocity vector arrow `(vx, vy)`.
    """
    bg = np.full((bev_size_px, bev_size_px, 3), (14, 18, 26), dtype=np.uint8)
    scale = (bev_size_px * 0.5) / max_range_m
    cx = cy = bev_size_px * 0.5

    def _xy_to_bev_px(x_m: np.ndarray, y_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # +X forward -> up (-row), +Y left -> left (-col)
        col = cx - y_m * scale
        row = cy - x_m * scale
        return col, row

    # Plot LiDAR point cloud
    pts = np.asarray(points_lidar)
    if pts.shape[0] > 0:
        col, row = _xy_to_bev_px(pts[:, 0], pts[:, 1])
        ci = col.astype(np.int32)
        ri = row.astype(np.int32)
        valid = (ci >= 0) & (ci < bev_size_px) & (ri >= 0) & (ri < bev_size_px)
        z_norm = np.clip((pts[valid, 2] + 3.0) / 5.0, 0.0, 1.0)
        gray = (75 + 135 * z_norm).astype(np.uint8)
        bg[ri[valid], ci[valid]] = np.stack([gray, gray, np.clip(gray + 25, 0, 255)], axis=-1)

    img = Image.fromarray(bg)
    draw = ImageDraw.Draw(img)

    # Range rings (15m, 30m, 45m) + axes
    for r_m in (15.0, 30.0, 45.0):
        rp = r_m * scale
        draw.ellipse([(cx - rp, cy - rp), (cx + rp, cy + rp)], outline=(45, 58, 78), width=1)
        draw.text((cx + 4, cy - rp + 2), f"{int(r_m)}m", fill=(110, 130, 155))

    draw.line([(cx, 0), (cx, bev_size_px)], fill=(35, 45, 60), width=1)
    draw.line([(0, cy), (bev_size_px, cy)], fill=(35, 45, 60), width=1)

    # Ego vehicle icon at center
    ego_w, ego_l = 0.95 * scale, 2.1 * scale
    draw.rectangle([(cx - ego_w, cy - ego_l), (cx + ego_w, cy + ego_l)], outline=(255, 255, 255), width=2)

    def _draw_box_list(boxes: Sequence[Box3D], override_color: Optional[Tuple[int, int, int]], width: int) -> None:
        for box in boxes:
            corners = box.corners_3d()  # (3, 8); top corners: 0 (FL), 1 (FR), 5 (RR), 4 (RL)
            bev_idx = [0, 1, 5, 4]
            bx = corners[0, bev_idx]
            by = corners[1, bev_idx]
            cols, rows = _xy_to_bev_px(bx, by)
            poly = [(float(cols[k]), float(rows[k])) for k in range(4)]
            color = override_color or CLASS_COLORS_RGB.get(box.label, (0, 255, 128))
            draw.polygon(poly, outline=color, width=width)

            # Heading line from box center to midpoint of front edge (0, 1)
            c_col, c_row = _xy_to_bev_px(np.array([box.center[0]]), np.array([box.center[1]]))
            f_col = 0.5 * (poly[0][0] + poly[1][0])
            f_row = 0.5 * (poly[0][1] + poly[1][1])
            draw.line([(float(c_col[0]), float(c_row[0])), (f_col, f_row)], fill=color, width=width)

            # Velocity arrow (1-second lookahead) if speed > 0.3 m/s
            speed = float(np.linalg.norm(box.velocity))
            if override_color is None and speed > 0.3:
                v_end_x = box.center[0] + box.velocity[0] * 1.0
                v_end_y = box.center[1] + box.velocity[1] * 1.0
                vc, vr = _xy_to_bev_px(np.array([v_end_x]), np.array([v_end_y]))
                draw.line(
                    [(float(c_col[0]), float(c_row[0])), (float(vc[0]), float(vr[0]))],
                    fill=(255, 235, 59),
                    width=2,
                )

    if gt_boxes_lidar:
        _draw_box_list(gt_boxes_lidar, override_color=(80, 255, 140), width=1)
    _draw_box_list(boxes_lidar, override_color=None, width=2)

    draw.rectangle([(10, 10), (265, 34)], fill=(20, 26, 38))
    draw.text((16, 15), "BEV LiDAR (+X Up) | Yellow=Vel", fill=(230, 238, 250))
    return img


def compose_surround_and_bev_canvas(
    camera_panels: Dict[str, Image.Image],
    bev_panel: Image.Image,
    cam_tile_wh: Tuple[int, int] = (420, 236),
) -> Image.Image:
    """Compose a single Full-HD-ready panoramic frame: 2x3 Surround Cameras on left + Square BEV on right."""
    tile_w, tile_h = cam_tile_wh
    left_w = tile_w * 3
    total_h = tile_h * 2
    bev_resized = bev_panel.resize((total_h, total_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (left_w + total_h, total_h), (10, 12, 18))
    for r_idx, row_names in enumerate(NUSCENES_6_CAM_LAYOUT):
        for c_idx, cam_name in enumerate(row_names):
            if cam_name in camera_panels:
                tile = camera_panels[cam_name].resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                canvas.paste(tile, (c_idx * tile_w, r_idx * tile_h))

    canvas.paste(bev_resized, (left_w, 0))
    return canvas
