#!/usr/bin/env python3
"""Audit YOLO face-shield dataset splits, image integrity, and bounding-box geometry."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import IMG_EXTS, PROJECT_ROOT, resolve_dataset_root  # noqa: E402


def audit_split(split_dir: Path) -> Dict[str, Any]:
    """Validate image/label pairs, box bounds, and scale distribution in one split."""
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"Missing images/ or labels/ directory under {split_dir}")

    images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    class_counts: Counter[str] = Counter()
    size_counts: Counter[str] = Counter()
    missing_labels = 0
    empty_labels = 0
    invalid_rows = 0
    areas: List[float] = []
    scale_buckets = {"small_lt_2pct": 0, "medium_2_to_15pct": 0, "large_ge_15pct": 0}

    for img_path in images:
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im:
            size_counts[f"{im.width}x{im.height}"] += 1

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_labels += 1
            continue

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_labels += 1
            continue

        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                invalid_rows += 1
                continue
            cls_id = parts[0]
            try:
                cx, cy, bw, bh = [float(x) for x in parts[1:]]
            except ValueError:
                invalid_rows += 1
                continue
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                invalid_rows += 1
                continue

            class_counts[cls_id] += 1
            area = bw * bh
            areas.append(area)
            if area < 0.02:
                scale_buckets["small_lt_2pct"] += 1
            elif area < 0.15:
                scale_buckets["medium_2_to_15pct"] += 1
            else:
                scale_buckets["large_ge_15pct"] += 1

    return {
        "images": len(images),
        "missing_labels": missing_labels,
        "empty_labels": empty_labels,
        "invalid_rows": invalid_rows,
        "boxes": len(areas),
        "class_counts": dict(class_counts),
        "mean_box_area_ratio": round(sum(areas) / len(areas), 4) if areas else 0.0,
        "scale_buckets": scale_buckets,
        "top_resolutions": dict(size_counts.most_common(5)),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit Roboflow face-shield YOLOv11 dataset")
    p.add_argument("--dataset", type=Path, default=None, help="Path to dataset root (defaults to _datasets/face_shield)")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "dataset_audit.json")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    ds_root = Path(args.dataset) if args.dataset else resolve_dataset_root()
    report = {
        "dataset_root": str(ds_root),
        "splits": {split: audit_split(ds_root / split) for split in ("train", "valid", "test")},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[audit] Dataset root: {ds_root}")
    for split, info in report["splits"].items():
        print(
            f"  {split:5s}: images={info['images']} boxes={info['boxes']} "
            f"empty={info['empty_labels']} invalid={info['invalid_rows']} "
            f"mean_area={info['mean_box_area_ratio']:.4f}"
        )
    print(f"[audit] Saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
