#!/usr/bin/env python3
"""Convert .odgt annotations (CrowdHuman / WiderPerson JSON-lines) to YOLO .txt format.

Usage:
  python scripts/convert_odgt_to_yolo.py ^
    --odgt path/to/annotation_train.odgt ^
    --images-dir path/to/Images ^
    --out-labels path/to/labels/train ^
    --box-key fbox
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import IMG_EXTS  # noqa: E402


def find_image_file(images_dir: Path, image_id: str) -> Optional[Path]:
    """Resolve an image path from .odgt ID across common extensions."""
    direct = images_dir / image_id
    if direct.exists() and direct.is_file():
        return direct
    for ext in IMG_EXTS:
        cand = images_dir / f"{image_id}{ext}"
        if cand.exists():
            return cand
        cand_upper = images_dir / f"{image_id}{ext.upper()}"
        if cand_upper.exists():
            return cand_upper
    return None


def convert_odgt_file(
    odgt_path: Path,
    images_dir: Path,
    out_labels_dir: Path,
    *,
    box_key: str = "fbox",
    allowed_tags: Sequence[str] = ("person", "pedestrian", "rider"),
    skip_ignore: bool = True,
    min_box_pixels: float = 3.0,
) -> Dict[str, int]:
    """Parse JSON-lines .odgt file and emit normalized single-class YOLO .txt files."""
    if not odgt_path.exists():
        raise FileNotFoundError(f".odgt file not found: {odgt_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    out_labels_dir.mkdir(parents=True, exist_ok=True)
    allowed = {t.lower() for t in allowed_tags}
    stats = {
        "records": 0,
        "images_found": 0,
        "images_missing": 0,
        "boxes_written": 0,
        "boxes_skipped_ignore": 0,
        "boxes_skipped_tag": 0,
        "boxes_skipped_small": 0,
    }

    lines = [ln.strip() for ln in odgt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for line in tqdm(lines, desc=f"[odgt] {odgt_path.name}", unit="img"):
        stats["records"] += 1
        rec: Dict[str, Any] = json.loads(line)
        image_id = str(rec.get("ID", "")).strip()
        img_path = find_image_file(images_dir, image_id)
        if img_path is None:
            stats["images_missing"] += 1
            continue

        stats["images_found"] += 1
        with Image.open(img_path) as im:
            img_w, img_h = im.size
        if img_w <= 1 or img_h <= 1:
            continue

        yolo_lines: List[str] = []
        for gt in rec.get("gtboxes", []):
            tag = str(gt.get("tag", "person")).strip().lower()
            if allowed and tag not in allowed:
                stats["boxes_skipped_tag"] += 1
                continue
            extra = gt.get("extra", {}) or {}
            if skip_ignore and int(extra.get("ignore", 0)) == 1:
                stats["boxes_skipped_ignore"] += 1
                continue

            box = gt.get(box_key) or gt.get("fbox") or gt.get("vbox")
            if not box or len(box) != 4:
                continue
            x, y, w, h = [float(v) for v in box]
            x1 = max(0.0, min(float(img_w), x))
            y1 = max(0.0, min(float(img_h), y))
            x2 = max(0.0, min(float(img_w), x + w))
            y2 = max(0.0, min(float(img_h), y + h))
            cw = x2 - x1
            ch = y2 - y1
            if cw < min_box_pixels or ch < min_box_pixels:
                stats["boxes_skipped_small"] += 1
                continue

            cx = max(0.0, min(1.0, (x1 + cw / 2.0) / img_w))
            cy = max(0.0, min(1.0, (y1 + ch / 2.0) / img_h))
            nw = max(0.0, min(1.0, cw / img_w))
            nh = max(0.0, min(1.0, ch / img_h))
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            stats["boxes_written"] += 1

        out_txt = out_labels_dir / f"{img_path.stem}.txt"
        out_txt.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

    return stats


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert .odgt annotations to single-class YOLO .txt")
    p.add_argument("--odgt", type=Path, required=True, help="Path to .odgt annotation file")
    p.add_argument("--images-dir", type=Path, required=True, help="Directory with corresponding images")
    p.add_argument("--out-labels", type=Path, required=True, help="Output directory for YOLO .txt labels")
    p.add_argument(
        "--box-key",
        type=str,
        default="fbox",
        choices=["fbox", "vbox", "hbox"],
        help="Box field in .odgt gtboxes (fbox=full body, vbox=visible body, hbox=head)",
    )
    p.add_argument("--min-box-pixels", type=float, default=3.0)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    stats = convert_odgt_file(
        args.odgt,
        args.images_dir,
        args.out_labels,
        box_key=args.box_key,
        min_box_pixels=args.min_box_pixels,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
