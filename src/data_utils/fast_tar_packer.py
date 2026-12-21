"""Zero-temp-disk Streaming Tar Repacker for 5 TB Google Drive -> ~200 GB Colab NVMe SSD.

Why this script solves the #1 Colab Pro bottleneck on Full nuScenes:
1. Full nuScenes `v1.0-trainval` is ~350 GB compressed (.tgz) / ~450 GB uncompressed,
   which exceeds Colab VM's ~160-235 GB `/content` local SSD if extracted all at once.
2. However, 80% of that 450 GB is unannotated 12Hz `sweeps/CAM_*` images!
3. This module streams `.tgz` archives directly from your 5 TB Google Drive and writes
   filtered, UNCOMPRESSED `.tar` packs back to your 5 TB Drive using 0 bytes of `/content`:
   - `nuscenes_lidar_full.tar` (~85 GB): 100% metadata + 100% LiDAR samples & sweeps.
   - `nuscenes_multimodal_keyframes.tar` (~75 GB): 100% metadata + 100% LiDAR & 6-Cam keyframes.
4. At the start of each L4/A100 GPU run, `!tar -xf ... -C /content/data/nuscenes`
   copies & unpacks sequentially at 400-500 MB/s in ~3 minutes!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tarfile
from typing import Iterable, Sequence, Tuple


LIDAR_FULL_PREFIXES: Tuple[str, ...] = (
    "v1.0-trainval/",
    "v1.0-mini/",
    "maps/",
    "samples/LIDAR_TOP/",
    "sweeps/LIDAR_TOP/",
)

MULTIMODAL_KEYFRAME_PREFIXES: Tuple[str, ...] = (
    "v1.0-trainval/",
    "v1.0-mini/",
    "maps/",
    "samples/LIDAR_TOP/",
    "sweeps/LIDAR_TOP/",
    "samples/CAM_FRONT/",
    "samples/CAM_FRONT_LEFT/",
    "samples/CAM_FRONT_RIGHT/",
    "samples/CAM_BACK/",
    "samples/CAM_BACK_LEFT/",
    "samples/CAM_BACK_RIGHT/",
)


def _normalize_member_name(name: str) -> str:
    clean = name.lstrip("./")
    return clean


def member_matches_prefixes(member_name: str, allowed_prefixes: Sequence[str]) -> bool:
    norm = _normalize_member_name(member_name)
    return any(norm.startswith(prefix) for prefix in allowed_prefixes)


def build_filtered_uncompressed_tar(
    source_archives: Iterable[Path],
    output_tar_path: Path,
    allowed_prefixes: Sequence[str],
    verbose: bool = True,
) -> Tuple[int, int]:
    """Stream multiple `.tgz` / `.tar.gz` / `.tar` archives into a single filtered uncompressed `.tar`.

    Returns:
        (num_files_written, total_bytes_written)
    """
    output_tar_path = Path(output_tar_path)
    output_tar_path.parent.mkdir(parents=True, exist_ok=True)

    files_written = 0
    bytes_written = 0
    seen_paths = set()

    with tarfile.open(output_tar_path, mode="w") as out_tar:
        for archive_path in source_archives:
            archive_path = Path(archive_path)
            if not archive_path.exists():
                raise FileNotFoundError(f"Source archive not found: {archive_path}")

            read_mode = "r|gz" if archive_path.name.endswith((".tgz", ".tar.gz")) else "r|"
            if verbose:
                print(f"[FastTarPacker] Streaming {archive_path.name} ...")

            with tarfile.open(archive_path, mode=read_mode) as in_tar:
                for member in in_tar:
                    if not member.isfile():
                        continue
                    norm_name = _normalize_member_name(member.name)
                    if norm_name in seen_paths:
                        continue
                    if not member_matches_prefixes(norm_name, allowed_prefixes):
                        continue

                    file_obj = in_tar.extractfile(member)
                    if file_obj is None:
                        continue

                    new_info = tarfile.TarInfo(name=norm_name)
                    new_info.size = member.size
                    new_info.mtime = member.mtime
                    new_info.mode = member.mode
                    out_tar.addfile(new_info, fileobj=file_obj)

                    seen_paths.add(norm_name)
                    files_written += 1
                    bytes_written += member.size

    if verbose:
        gb = bytes_written / (1024 ** 3)
        print(f"[FastTarPacker] Done! Wrote {files_written:,} files ({gb:.2f} GB) -> {output_tar_path}")

    return files_written, bytes_written


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fast-unpack uncompressed .tar packs on 5TB Google Drive.")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Folder containing raw nuScenes .tgz files.")
    parser.add_argument("--out-tar", type=Path, required=True, help="Destination uncompressed .tar path on Drive.")
    parser.add_argument(
        "--mode",
        choices=["lidar_full", "multimodal_keyframes"],
        default="lidar_full",
        help="Which sensor subset to pack.",
    )
    args = parser.parse_args()

    archives = sorted(list(args.raw_dir.glob("*.tgz")) + list(args.raw_dir.glob("*.tar.gz")))
    if not archives:
        raise SystemExit(f"No .tgz or .tar.gz archives found in {args.raw_dir}")

    prefixes = LIDAR_FULL_PREFIXES if args.mode == "lidar_full" else MULTIMODAL_KEYFRAME_PREFIXES
    build_filtered_uncompressed_tar(archives, args.out_tar, allowed_prefixes=prefixes, verbose=True)


if __name__ == "__main__":
    main()
