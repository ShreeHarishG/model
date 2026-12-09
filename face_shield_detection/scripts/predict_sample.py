#!/usr/bin/env python3
"""Run sample inference on face-shield test images using trained YOLO11 weights."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import IMG_EXTS, PROJECT_ROOT, load_settings, resolve_dataset_root, resolve_device  # noqa: E402

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import FaceShieldDetector, draw_face_shields  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    cfg = load_settings().get("evaluation", {})
    p = argparse.ArgumentParser(description="Predict face shields on test images (.pt or .onnx)")
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "best.pt")
    p.add_argument("--source", type=Path, default=None, help="Image file or folder (defaults to test/images)")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "predictions")
    p.add_argument("--imgsz", type=int, default=int(cfg.get("imgsz", 640)))
    p.add_argument("--conf", type=float, default=float(cfg.get("vis_conf", 0.35)))
    p.add_argument("--iou", type=float, default=float(cfg.get("iou", 0.6)))
    p.add_argument("--sliced", action="store_true", help="Enable batched tiled inference for wide CCTV frames")
    p.add_argument("--max-images", type=int, default=12)
    p.add_argument("--device", type=str, default=str(cfg.get("device", "0")))
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    src_path = Path(args.source) if args.source else resolve_dataset_root() / "test" / "images"
    if not src_path.exists():
        raise FileNotFoundError(f"Source not found: {src_path}")

    detector = FaceShieldDetector(
        args.weights,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=resolve_device(args.device),
    )
    sources = (
        [src_path]
        if src_path.is_file()
        else sorted(p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)[: args.max_images]
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: List[Dict[str, Any]] = []
    for img_path in sources:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        dets = detector.detect(frame, sliced=args.sliced)
        out_img = args.out_dir / img_path.name
        cv2.imwrite(str(out_img), draw_face_shields(frame, dets))
        summaries.append({"image": img_path.name, "detections": int(len(dets)), "output_path": str(out_img)})

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"[predict] Annotated {len(summaries)} image(s) -> {args.out_dir}")
    for row in summaries[:6]:
        print(f"  {row['image']}: {row['detections']} face shield(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
