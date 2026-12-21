"""Classify nuScenes scenes into Weather & Lighting slices (Day / Night / Rain) for Week 3-4 Ablations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence


def classify_nuscenes_scenes_by_condition(scene_json_path: Path) -> Dict[str, List[str]]:
    """Parse nuScenes `scene.json` descriptions to group scene names by environmental conditions.

    nuScenes annotates human-readable descriptions on every scene (e.g., "Night, rain, peds on sidewalk").
    Comparing LiDAR-only (PointPillars / CenterPoint) vs. Camera/Fusion (BEVDepth / BEVFusion) across
    `day_clear`, `night`, and `rain` provides high-impact analysis for the HCMUT 6-credit report.

    Returns:
        Dictionary mapping `'day_clear'`, `'night'`, `'rain'`, `'night_and_rain'` to sorted scene names.
    """
    with open(scene_json_path, "r", encoding="utf-8") as f:
        scenes: Sequence[dict] = json.load(f)

    buckets: Dict[str, List[str]] = {
        "day_clear": [],
        "night": [],
        "rain": [],
        "night_and_rain": [],
    }

    for sc in scenes:
        name = sc["name"]
        desc = (sc.get("description") or "").lower()
        is_night = "night" in desc
        is_rain = ("rain" in desc) or ("wet" in desc) or ("drizzle" in desc)

        if is_night:
            buckets["night"].append(name)
        if is_rain:
            buckets["rain"].append(name)
        if is_night and is_rain:
            buckets["night_and_rain"].append(name)
        if (not is_night) and (not is_rain):
            buckets["day_clear"].append(name)

    for k in buckets:
        buckets[k].sort()
    return buckets
