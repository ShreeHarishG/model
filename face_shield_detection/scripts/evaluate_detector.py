#!/usr/bin/env python3
"""Evaluate trained Face Shield YOLO11 weights on the held-out test split."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import IMG_EXTS, PROJECT_ROOT, load_settings, resolve_dataset_root, resolve_device  # noqa: E402


def _load_gt_boxes(label_path: Path, width: int, height: int) -> np.ndarray:
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32)
    boxes: List[List[float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cx, cy, bw, bh = [float(x) for x in parts[1:]]
        x1 = max(0.0, (cx - bw / 2.0) * width)
        y1 = max(0.0, (cy - bh / 2.0) * height)
        x2 = min(float(width), (cx + bw / 2.0) * width)
        y2 = min(float(height), (cy + bh / 2.0) * height)
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)


def _iou_matrix(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)
    ix1 = np.maximum(pred_boxes[:, None, 0], gt_boxes[None, :, 0])
    iy1 = np.maximum(pred_boxes[:, None, 1], gt_boxes[None, :, 1])
    ix2 = np.minimum(pred_boxes[:, None, 2], gt_boxes[None, :, 2])
    iy2 = np.minimum(pred_boxes[:, None, 3], gt_boxes[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    pa = np.maximum(0.0, pred_boxes[:, 2] - pred_boxes[:, 0]) * np.maximum(0.0, pred_boxes[:, 3] - pred_boxes[:, 1])
    ga = np.maximum(0.0, gt_boxes[:, 2] - gt_boxes[:, 0]) * np.maximum(0.0, gt_boxes[:, 3] - gt_boxes[:, 1])
    return inter / np.maximum(1e-6, pa[:, None] + ga[None, :] - inter)


def _greedy_match(pred_boxes: np.ndarray, gt_boxes: np.ndarray, iou_thr: float = 0.5) -> Tuple[int, int, int]:
    """Return (tp, fp, fn) using greedy descending-IoU one-to-one assignment."""
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return 0, len(pred_boxes), len(gt_boxes)
    iou = _iou_matrix(pred_boxes, gt_boxes)
    pairs = [
        (float(iou[i, j]), i, j)
        for i in range(len(pred_boxes))
        for j in range(len(gt_boxes))
        if iou[i, j] >= iou_thr
    ]
    pairs.sort(reverse=True)
    matched_p, matched_g = set(), set()
    for _, i, j in pairs:
        if i not in matched_p and j not in matched_g:
            matched_p.add(i)
            matched_g.add(j)
    tp = len(matched_p)
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    cfg = load_settings().get("evaluation", {})
    p = argparse.ArgumentParser(description="Evaluate Face Shield YOLO11 weights on test split")
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "best.pt")
    p.add_argument("--data", type=Path, default=PROJECT_ROOT / "data.yaml")
    p.add_argument("--imgsz", type=int, default=int(cfg.get("imgsz", 640)))
    p.add_argument("--conf", type=float, default=float(cfg.get("conf", 0.25)))
    p.add_argument("--iou", type=float, default=float(cfg.get("iou", 0.6)))
    p.add_argument("--device", type=str, default=str(cfg.get("device", "0")))
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "eval_report.json")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    from ultralytics import YOLO

    dev = resolve_device(args.device)
    ds_root = resolve_dataset_root()
    test_img_dir = ds_root / "test" / "images"
    test_lbl_dir = ds_root / "test" / "labels"
    test_images = sorted(p for p in test_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)

    model = YOLO(str(args.weights))
    print(f"[eval] Running YOLO val(split='test') on {len(test_images)} images (imgsz={args.imgsz}, device={dev})...")
    val_res = model.val(
        data=str(args.data.resolve()),
        split="test",
        imgsz=args.imgsz,
        conf=0.001,
        iou=args.iou,
        device=dev,
        workers=2,
        plots=False,
        verbose=False,
    )
    metrics_dict = val_res.results_dict if hasattr(val_res, "results_dict") else {}

    tp_tot = fp_tot = fn_tot = 0
    neg_images = 0
    neg_fp_images = 0
    neg_fp_boxes = 0
    latencies_ms: List[float] = []
    for img_path in test_images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        gt_boxes = _load_gt_boxes(test_lbl_dir / f"{img_path.stem}.txt", w, h)
        t0 = time.perf_counter()
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=dev, verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        boxes = res[0].boxes
        pred_boxes = boxes.xyxy.cpu().numpy().astype(np.float32) if boxes is not None and len(boxes) else np.zeros((0, 4), dtype=np.float32)
        tp, fp, fn = _greedy_match(pred_boxes, gt_boxes, iou_thr=0.5)
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn
        if len(gt_boxes) == 0:
            neg_images += 1
            if len(pred_boxes) > 0:
                neg_fp_images += 1
                neg_fp_boxes += int(len(pred_boxes))

    prec_op = tp_tot / max(1, tp_tot + fp_tot)
    rec_op = tp_tot / max(1, tp_tot + fn_tot)
    f1_op = (2.0 * prec_op * rec_op) / max(1e-6, prec_op + rec_op)

    report: Dict[str, Any] = {
        "weights": str(args.weights.resolve()),
        "test_images": len(test_images),
        "imgsz": args.imgsz,
        "operating_conf": args.conf,
        "device": dev,
        "val_metrics": {
            "precision": round(float(metrics_dict.get("metrics/precision(B)", 0.0)), 4),
            "recall": round(float(metrics_dict.get("metrics/recall(B)", 0.0)), 4),
            "mAP50": round(float(metrics_dict.get("metrics/mAP50(B)", 0.0)), 4),
            "mAP50_95": round(float(metrics_dict.get("metrics/mAP50-95(B)", 0.0)), 4),
        },
        "operating_point": {
            "tp": tp_tot,
            "fp": fp_tot,
            "fn": fn_tot,
            "precision": round(prec_op, 4),
            "recall": round(rec_op, 4),
            "f1": round(f1_op, 4),
        },
        "negative_split_audit": {
            "negative_images": neg_images,
            "images_with_false_positive": neg_fp_images,
            "total_false_positive_boxes": neg_fp_boxes,
            "false_positive_rate": round(neg_fp_images / max(1, neg_images), 4) if neg_images else 0.0,
        },
        "mean_inference_ms": round(statistics.fmean(latencies_ms), 2) if latencies_ms else 0.0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[eval] Test mAP@50={report['val_metrics']['mAP50']:.4f} | "
        f"mAP@50-95={report['val_metrics']['mAP50_95']:.4f} | "
        f"Op@conf={args.conf}: P={prec_op:.4f} R={rec_op:.4f} F1={f1_op:.4f} "
        f"({report['mean_inference_ms']:.2f} ms/img)"
    )
    if neg_images:
        print(
            f"[eval] Negative bare-face/person split: FP on {neg_fp_images}/{neg_images} images "
            f"({report['negative_split_audit']['false_positive_rate']*100:.1f}%)"
        )
    print(f"[eval] Saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
