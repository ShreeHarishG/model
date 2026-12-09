#!/usr/bin/env python3
"""Prepare the WiderPerson YOLO11 dataset for single-class CCTV human (`person`) detection.

- Backs up the original 3-class data.yaml and label files to backups/widerperson_3class_labels.zip
  (only ~8-15 MB compressed, zero image duplication).
- Remaps all WiderPerson human classes:
    0 (partially-visible persons), 1 (pedestrians), 2 (riders) -> 0 (person)
- Sanitizes/clamps normalized YOLO boxes while preserving small distant CCTV targets.
- Updates data.yaml to nc: 1, names: {0: person} and writes outputs/widerperson_audit_report.json.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml
from PIL import Image
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import IMG_EXTS, PROJECT_ROOT, resolve_dataset_root  # noqa: E402


def backup_original_labels(root: Path, backup_zip: Path) -> None:
    """Create a compact compressed backup of original 3-class data.yaml and label .txt files."""
    if backup_zip.exists() and backup_zip.stat().st_size > 0:
        print(f"[prepare] Original 3-class label backup already exists: {backup_zip}")
        return

    backup_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = backup_zip.with_suffix(".zip.part")
    files_to_save: List[Path] = []
    data_yaml = root / "data.yaml"
    if data_yaml.exists():
        files_to_save.append(data_yaml)
    for split in ("train", "valid", "test"):
        lbl_dir = root / split / "labels"
        if lbl_dir.exists():
            files_to_save.extend(sorted(lbl_dir.glob("*.txt")))

    print(f"[prepare] Backing up {len(files_to_save)} original label/config files -> {backup_zip}")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in tqdm(files_to_save, desc="[backup]", unit="file"):
            zf.write(path, arcname=path.relative_to(root).as_posix())
    tmp_zip.replace(backup_zip)


def _process_label_file(args: Tuple[Path, float]) -> Dict[str, Any]:
    """Remap all classes to 0 (`person`), clamp coordinates, and return per-file stats."""
    lbl_path, min_norm = args
    raw_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    orig_cls_counts: Counter = Counter()
    cleaned_lines: List[str] = []
    dropped = 0
    small_boxes = 0
    areas: List[float] = []

    for ln in raw_lines:
        parts = ln.split()
        if len(parts) != 5:
            dropped += 1
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, w, h = [float(v) for v in parts[1:]]
        except ValueError:
            dropped += 1
            continue

        orig_cls_counts[str(cls_id)] += 1
        x1 = max(0.0, min(1.0, cx - w / 2.0))
        y1 = max(0.0, min(1.0, cy - h / 2.0))
        x2 = max(0.0, min(1.0, cx + w / 2.0))
        y2 = max(0.0, min(1.0, cy + h / 2.0))
        cw = x2 - x1
        ch = y2 - y1
        if cw < min_norm or ch < min_norm:
            dropped += 1
            continue

        ncx = (x1 + x2) / 2.0
        ncy = (y1 + y2) / 2.0
        cleaned_lines.append(f"0 {ncx:.6f} {ncy:.6f} {cw:.6f} {ch:.6f}")
        area = cw * ch
        areas.append(area)
        if area < 0.002:
            small_boxes += 1

    new_content = "\n".join(cleaned_lines) + ("\n" if cleaned_lines else "")
    existing = lbl_path.read_text(encoding="utf-8")
    if existing != new_content:
        lbl_path.write_text(new_content, encoding="utf-8")

    return {
        "orig_cls_counts": dict(orig_cls_counts),
        "boxes_kept": len(cleaned_lines),
        "boxes_dropped": dropped,
        "small_boxes": small_boxes,
        "empty": 1 if not cleaned_lines else 0,
        "areas": areas,
    }


def _sample_image_resolutions(img_paths: List[Path], sample_size: int = 120) -> Dict[str, Any]:
    """Inspect image dimensions on a deterministic sample."""
    if not img_paths:
        return {}
    step = max(1, len(img_paths) // sample_size)
    sampled = img_paths[::step][:sample_size]
    widths: List[int] = []
    heights: List[int] = []
    for p in sampled:
        try:
            with Image.open(p) as im:
                w, h = im.size
                widths.append(w)
                heights.append(h)
        except Exception:  # noqa: BLE001
            continue
    if not widths:
        return {}
    return {
        "sampled_images": len(widths),
        "width_min_median_max": [min(widths), int(statistics.median(widths)), max(widths)],
        "height_min_median_max": [min(heights), int(statistics.median(heights)), max(heights)],
    }


def _extract_source_id(file_name: str) -> str:
    """Extract original WiderPerson frame prefix before Roboflow '.rf.' hash."""
    return file_name.split("_jpg.rf.")[0].split(".")[0]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare WiderPerson single-class person dataset")
    p.add_argument("--root", type=Path, default=resolve_dataset_root())
    p.add_argument(
        "--min-norm",
        type=float,
        default=0.001,
        help="Minimum normalized box width/height to retain (keeps distant CCTV targets)",
    )
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 8))
    p.add_argument("--skip-backup", action="store_true", help="Skip creating 3-class label zip backup")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()

    for split in ("train", "valid", "test"):
        if not (root / split / "images").exists() or not (root / split / "labels").exists():
            raise FileNotFoundError(f"Expected {root / split / 'images'} and labels/ to exist.")

    if not args.skip_backup:
        backup_original_labels(root, root / "backups" / "widerperson_3class_labels.zip")

    split_reports: Dict[str, Any] = {}
    source_ids: Dict[str, set] = {}

    for split in ("train", "valid", "test"):
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
        lbls = sorted(lbl_dir.glob("*.txt"))

        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}
        missing_labels = len(img_stems - lbl_stems)
        orphan_labels = len(lbl_stems - img_stems)
        source_ids[split] = {_extract_source_id(p.name) for p in imgs}

        tasks = [(p, args.min_norm) for p in lbls]
        orig_cls: Counter = Counter()
        total_kept = 0
        total_dropped = 0
        total_small = 0
        empty_files = 0
        boxes_per_img: List[int] = []
        areas: List[float] = []

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for res in tqdm(
                ex.map(_process_label_file, tasks, chunksize=64),
                total=len(tasks),
                desc=f"[merge->person] {split}",
                unit="lbl",
            ):
                for k, v in res["orig_cls_counts"].items():
                    orig_cls[k] += v
                total_kept += res["boxes_kept"]
                total_dropped += res["boxes_dropped"]
                total_small += res["small_boxes"]
                empty_files += res["empty"]
                boxes_per_img.append(res["boxes_kept"])
                areas.extend(res["areas"])

        split_reports[split] = {
            "images": len(imgs),
            "labels": len(lbls),
            "missing_labels": missing_labels,
            "orphan_labels": orphan_labels,
            "empty_label_files": empty_files,
            "original_class_counts": dict(orig_cls),
            "merged_person_boxes": total_kept,
            "dropped_invalid_boxes": total_dropped,
            "small_boxes_under_0.2pct_area": total_small,
            "small_box_ratio": round(total_small / max(1, total_kept), 4),
            "boxes_per_image": {
                "min": min(boxes_per_img) if boxes_per_img else 0,
                "median": round(statistics.median(boxes_per_img), 2) if boxes_per_img else 0.0,
                "mean": round(statistics.mean(boxes_per_img), 2) if boxes_per_img else 0.0,
                "max": max(boxes_per_img) if boxes_per_img else 0,
            },
            "median_box_area_ratio": round(statistics.median(areas), 6) if areas else 0.0,
            "resolution_sample": _sample_image_resolutions(imgs),
        }

    # Remove stale Ultralytics *.cache files so labels are re-indexed cleanly
    for cache_file in root.rglob("*.cache"):
        cache_file.unlink(missing_ok=True)

    data_yaml = {
        "path": root.as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": {0: "person"},
        "source_dataset": "WiderPerson (Roboflow widerperson-2siwn, merged to single-class person)",
    }
    (root / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    if (PROJECT_ROOT / "data.yaml").resolve() != (root / "data.yaml").resolve():
        (PROJECT_ROOT / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    leakage = {
        "train_valid_source_overlap": len(source_ids["train"] & source_ids["valid"]),
        "train_test_source_overlap": len(source_ids["train"] & source_ids["test"]),
        "valid_test_source_overlap": len(source_ids["valid"] & source_ids["test"]),
    }

    report = {
        "dataset_root": root.as_posix(),
        "merged_classes": {
            "0_partially_visible_persons": 0,
            "1_pedestrians": 0,
            "2_riders": 0,
        },
        "target_names": {0: "person"},
        "splits": split_reports,
        "source_id_overlap_check": leakage,
    }
    out_report = PROJECT_ROOT / "outputs" / "widerperson_audit_report.json"
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n[prepare] WiderPerson merged to single-class `0: person`!")
    print(f"  data.yaml : {root / 'data.yaml'}")
    print(f"  audit     : {out_report}")
    for split, s in split_reports.items():
        print(
            f"  {split:<5}: {s['images']} imgs | {s['merged_person_boxes']} boxes "
            f"(small={s['small_boxes_under_0.2pct_area']}, {s['small_box_ratio']*100:.1f}%) | "
            f"mean={s['boxes_per_image']['mean']}/img"
        )
    print(f"  overlap   : {leakage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
