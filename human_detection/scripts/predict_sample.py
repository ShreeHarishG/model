#!/usr/bin/env python3
"""Run human detection inference (standard or tiled SAHI-style for long-distance CCTV)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import IMG_EXTS, PROJECT_ROOT, load_settings, resolve_dataset_root, resolve_device  # noqa: E402

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics_engine import detect_batched_sliced  # noqa: E402


def draw_detections(
    frame: np.ndarray, boxes_xyxy: np.ndarray, scores: np.ndarray, *, color: tuple = (0, 220, 120)
) -> np.ndarray:
    """Draw person bounding boxes and confidence labels on BGR frame."""
    annotated = frame.copy()
    for box, score in zip(boxes_xyxy, scores):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"person {float(score):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y1 - th - 6)
        cv2.rectangle(annotated, (x1, top), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 3, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (15, 15, 15),
            1,
        )
    return annotated


def _predict_single(model: Any, frame: np.ndarray, imgsz: int, conf: float, iou: float, max_det: int, device: str) -> Tuple[np.ndarray, np.ndarray]:
    res = model.predict(
        frame,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        device=device,
        verbose=False,
    )
    boxes = res[0].boxes
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return boxes.xyxy.cpu().numpy().astype(np.float32), boxes.conf.cpu().numpy().astype(np.float32)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    cfg = load_settings().get("evaluation", {})
    p = argparse.ArgumentParser(description="Predict humans on CCTV images (.pt or .onnx)")
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "best.pt")
    p.add_argument("--source", type=Path, default=resolve_dataset_root() / "test" / "images")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "predictions")
    p.add_argument("--imgsz", type=int, default=int(cfg.get("imgsz", 960)))
    p.add_argument("--conf", type=float, default=float(cfg.get("vis_conf", 0.35)))
    p.add_argument("--iou", type=float, default=float(cfg.get("iou", 0.6)))
    p.add_argument("--max-det", type=int, default=int(cfg.get("max_det", 300)))
    p.add_argument("--sliced", action="store_true", help="Enable overlapping tiled inference for long-distance CCTV")
    p.add_argument("--slice-size", type=int, default=640)
    p.add_argument("--slice-overlap", type=float, default=0.25)
    p.add_argument("--max-images", type=int, default=6)
    p.add_argument("--device", type=str, default=str(cfg.get("device", "0")))
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")
    if not args.source.exists():
        raise FileNotFoundError(f"Source not found: {args.source}")

    from ultralytics import YOLO

    dev = "cpu" if args.weights.suffix.lower() == ".onnx" else resolve_device(args.device)
    model = YOLO(str(args.weights), task="detect")

    if args.source.is_file():
        sources = [args.source]
    else:
        sources = sorted([p for p in args.source.iterdir() if p.suffix.lower() in IMG_EXTS])[
            : args.max_images
        ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: List[Dict[str, Any]] = []

    for img_path in sources:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        if args.sliced:
            slice_sz = args.imgsz if args.weights.suffix.lower() == ".onnx" else args.slice_size
            dets = detect_batched_sliced(
                model,
                frame,
                conf=args.conf,
                iou=args.iou,
                device=dev,
                slice_size=slice_sz,
                slice_overlap=args.slice_overlap,
            )
            xyxy = dets[:, :4] if len(dets) else np.zeros((0, 4), dtype=np.float32)
            confs = dets[:, 4] if len(dets) else np.zeros((0,), dtype=np.float32)
        else:
            xyxy, confs = _predict_single(
                model, frame, args.imgsz, args.conf, args.iou, args.max_det, dev
            )

        annotated = draw_detections(frame, xyxy, confs)
        out_img = args.out_dir / img_path.name
        cv2.imwrite(str(out_img), annotated)
        summaries.append(
            {
                "image": img_path.name,
                "detections": int(len(xyxy)),
                "sliced": args.sliced,
                "output_path": str(out_img),
            }
        )

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"[predict] Annotated {len(summaries)} image(s) -> {args.out_dir}")
    for row in summaries:
        print(f"  {row['image']}: {row['detections']} person(s) (sliced={row['sliced']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
