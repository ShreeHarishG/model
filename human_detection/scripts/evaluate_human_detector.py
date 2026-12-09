#!/usr/bin/env python3
"""Evaluate and compare COCO-pretrained baseline vs fine-tuned YOLO11 on WiderPerson test split,
including a breakdown specifically for small/distant CCTV humans."""

from __future__ import annotations

import argparse
import json
import os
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


def _load_yolo_gt_boxes(label_path: Path, width: int, height: int) -> np.ndarray:
    """Read single-class or multi-class WiderPerson YOLO label file into (M, 4) xyxy pixel boxes."""
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32)
    boxes: List[List[float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cx, cy, w, h = [float(x) for x in parts[1:]]
        x1 = max(0.0, (cx - w / 2.0) * width)
        y1 = max(0.0, (cy - h / 2.0) * height)
        x2 = min(float(width), (cx + w / 2.0) * width)
        y2 = min(float(height), (cy + h / 2.0) * height)
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)


def _compute_iou_matrix(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (N_pred, N_gt)."""
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)
    ix1 = np.maximum(pred_boxes[:, None, 0], gt_boxes[None, :, 0])
    iy1 = np.maximum(pred_boxes[:, None, 1], gt_boxes[None, :, 1])
    ix2 = np.minimum(pred_boxes[:, None, 2], gt_boxes[None, :, 2])
    iy2 = np.minimum(pred_boxes[:, None, 3], gt_boxes[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_p = np.maximum(0.0, (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1]))
    area_g = np.maximum(0.0, (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1]))
    union = area_p[:, None] + area_g[None, :] - inter
    return np.where(union > 1e-6, inter / union, 0.0)


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO-style 101-point interpolated Average Precision."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    r_points = np.linspace(0.0, 1.0, 101)
    return float(np.mean([np.max(mpre[mrec >= r]) if np.any(mrec >= r) else 0.0 for r in r_points]))


def _evaluate_predictions_against_gt(
    predictions: List[Tuple[np.ndarray, np.ndarray]],
    ground_truths: List[np.ndarray],
    image_areas: List[float],
    *,
    vis_conf: float,
) -> Dict[str, Any]:
    """Compute mAP@50, mAP@50-95, P/R/F1 @vis_conf, plus recall on small distant targets."""
    total_gt = sum(len(gt) for gt in ground_truths)
    flat_preds: List[Tuple[float, int, np.ndarray]] = []
    for img_idx, (p_boxes, p_scores) in enumerate(predictions):
        for b, s in zip(p_boxes, p_scores):
            flat_preds.append((float(s), img_idx, b))
    flat_preds.sort(key=lambda item: item[0], reverse=True)

    iou_thresholds = np.linspace(0.50, 0.95, 10)
    aps: List[float] = []
    for iou_thr in iou_thresholds:
        matched = [np.zeros(len(gt), dtype=bool) for gt in ground_truths]
        tp = np.zeros(len(flat_preds), dtype=np.float32)
        fp = np.zeros(len(flat_preds), dtype=np.float32)
        for idx, (_score, img_idx, pbox) in enumerate(flat_preds):
            gt = ground_truths[img_idx]
            if len(gt) == 0:
                fp[idx] = 1.0
                continue
            ious = _compute_iou_matrix(pbox[None, :], gt)[0]
            best_gt = int(np.argmax(ious))
            if ious[best_gt] >= iou_thr and not matched[img_idx][best_gt]:
                matched[img_idx][best_gt] = True
                tp[idx] = 1.0
            else:
                fp[idx] = 1.0
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / max(1, total_gt)
        precisions = tp_cum / np.maximum(1.0, tp_cum + fp_cum)
        aps.append(_compute_ap(recalls, precisions))

    # Operational P/R/F1 and small-object recall (<0.2% of frame area) at vis_conf, IoU >= 0.50
    tp_op = 0
    fp_op = 0
    small_gt_total = 0
    small_gt_hit = 0
    for (p_boxes, p_scores), gt, img_area in zip(predictions, ground_truths, image_areas):
        if len(gt) > 0:
            gt_areas = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
            is_small = (gt_areas / max(1.0, img_area)) < 0.002
            small_gt_total += int(np.sum(is_small))
        else:
            is_small = np.zeros(0, dtype=bool)

        keep = p_scores >= vis_conf
        kept_boxes = p_boxes[keep]
        kept_scores = p_scores[keep]
        if len(gt) == 0:
            fp_op += len(kept_boxes)
            continue

        order = np.argsort(-kept_scores)
        used = np.zeros(len(gt), dtype=bool)
        for bi in order:
            ious = _compute_iou_matrix(kept_boxes[bi : bi + 1], gt)[0]
            best_gt = int(np.argmax(ious))
            if ious[best_gt] >= 0.50 and not used[best_gt]:
                used[best_gt] = True
                tp_op += 1
                if is_small[best_gt]:
                    small_gt_hit += 1
            else:
                fp_op += 1

    fn_op = max(0, total_gt - tp_op)
    prec_op = tp_op / max(1, tp_op + fp_op)
    rec_op = tp_op / max(1, total_gt)
    f1_op = (2.0 * prec_op * rec_op / (prec_op + rec_op)) if (prec_op + rec_op) > 0 else 0.0

    return {
        "mAP50": round(aps[0], 4),
        "mAP50_95": round(float(np.mean(aps)), 4),
        "op_conf": vis_conf,
        "precision": round(prec_op, 4),
        "recall": round(rec_op, 4),
        "f1": round(f1_op, 4),
        "small_target_count": small_gt_total,
        "small_target_recall": round(small_gt_hit / max(1, small_gt_total), 4),
        "tp": tp_op,
        "fp": fp_op,
        "fn": fn_op,
    }


def benchmark_model(
    weights_path: str,
    test_images: List[Path],
    ground_truths: List[np.ndarray],
    image_areas: List[float],
    *,
    imgsz: int,
    conf: float,
    iou: float,
    vis_conf: float,
    max_det: int,
    device: str,
) -> Dict[str, Any]:
    """Run inference over the test split and measure detection quality + latency."""
    from ultralytics import YOLO

    pretrained_dir = PROJECT_ROOT / "models" / "pretrained"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    prev_cwd = Path.cwd()
    os.chdir(pretrained_dir)
    try:
        model = YOLO(weights_path)
    finally:
        os.chdir(prev_cwd)

    if test_images:
        model.predict(
            str(test_images[0]),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            classes=[0],
            device=device,
            verbose=False,
        )

    predictions: List[Tuple[np.ndarray, np.ndarray]] = []
    latencies_ms: List[float] = []
    for img_path in test_images:
        t0 = time.perf_counter()
        res = model.predict(
            str(img_path),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            classes=[0],
            device=device,
            verbose=False,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        boxes = res[0].boxes
        if boxes is None or len(boxes) == 0:
            predictions.append((np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)))
        else:
            predictions.append(
                (boxes.xyxy.cpu().numpy().astype(np.float32), boxes.conf.cpu().numpy().astype(np.float32))
            )

    metrics = _evaluate_predictions_against_gt(
        predictions, ground_truths, image_areas, vis_conf=vis_conf
    )
    metrics["mean_latency_ms"] = round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0
    metrics["median_latency_ms"] = round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0
    metrics["fps"] = round(1000.0 / metrics["mean_latency_ms"], 1) if metrics["mean_latency_ms"] > 0 else 0.0
    return metrics


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    cfg = load_settings().get("evaluation", {})
    train_cfg = load_settings().get("training", {})
    p = argparse.ArgumentParser(description="Evaluate COCO/WiderPerson human detection models on test split")
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "best.pt")
    p.add_argument("--baseline", type=str, default=str(train_cfg.get("base_model", "yolo11n.pt")))
    ds_root = resolve_dataset_root()
    p.add_argument("--test-dir", type=Path, default=ds_root / "test" / "images")
    p.add_argument("--labels-dir", type=Path, default=ds_root / "test" / "labels")
    p.add_argument("--imgsz", type=int, default=int(cfg.get("imgsz", 960)))
    p.add_argument("--conf", type=float, default=float(cfg.get("conf", 0.001)))
    p.add_argument("--iou", type=float, default=float(cfg.get("iou", 0.6)))
    p.add_argument("--vis-conf", type=float, default=float(cfg.get("vis_conf", 0.35)))
    p.add_argument("--max-det", type=int, default=int(cfg.get("max_det", 300)))
    p.add_argument("--max-images", type=int, default=0, help="Limit test image count (0 = evaluate all)")
    p.add_argument("--baseline-json", type=Path, default=None, help="Reuse baseline metrics from an earlier eval_report.json")
    p.add_argument("--device", type=str, default=str(cfg.get("device", "0")))
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.weights.exists():
        raise FileNotFoundError(f"Trained weights not found: {args.weights}")
    if not args.test_dir.exists():
        raise FileNotFoundError(f"Test images folder not found: {args.test_dir}")

    dev = resolve_device(args.device)
    test_images = sorted([p for p in args.test_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    if args.max_images > 0:
        test_images = test_images[: args.max_images]
    if not test_images:
        raise RuntimeError(f"No images found in {args.test_dir}")

    ground_truths: List[np.ndarray] = []
    image_areas: List[float] = []
    for img_path in test_images:
        im = cv2.imread(str(img_path))
        if im is None:
            ground_truths.append(np.zeros((0, 4), dtype=np.float32))
            image_areas.append(1.0)
            continue
        h, w = im.shape[:2]
        image_areas.append(float(w * h))
        ground_truths.append(_load_yolo_gt_boxes(args.labels_dir / f"{img_path.stem}.txt", w, h))

    baseline_ref = PROJECT_ROOT / "models" / "pretrained" / Path(args.baseline).name
    baseline_arg = str(baseline_ref) if baseline_ref.exists() else args.baseline

    if args.baseline_json and args.baseline_json.exists():
        cached = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        baseline_metrics = {
            k: v for k, v in cached.get("baseline_coco_pretrained", {}).items() if k != "model"
        }
        print(f"[eval] Reusing baseline ({args.baseline}) metrics from {args.baseline_json}")
    else:
        print(f"[eval] Baseline ({args.baseline}, class 0: person) on {len(test_images)} test images @ imgsz={args.imgsz}...")
        baseline_metrics = benchmark_model(
            baseline_arg,
            test_images,
            ground_truths,
            image_areas,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            vis_conf=args.vis_conf,
            max_det=args.max_det,
            device=dev,
        )

    print(f"[eval] Fine-tuned ({args.weights.name}) on {len(test_images)} test images @ imgsz={args.imgsz}...")
    finetuned_metrics = benchmark_model(
        str(args.weights),
        test_images,
        ground_truths,
        image_areas,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        vis_conf=args.vis_conf,
        max_det=args.max_det,
        device=dev,
    )

    report = {
        "test_images": len(test_images),
        "total_gt_boxes": sum(len(gt) for gt in ground_truths),
        "device": dev,
        "imgsz": args.imgsz,
        "baseline_coco_pretrained": {"model": args.baseline, **baseline_metrics},
        "finetuned_human_model": {"model": str(args.weights.name), **finetuned_metrics},
    }
    out_path = PROJECT_ROOT / "outputs" / "eval_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== WiderPerson Test Split Comparison (CCTV Distant-Human Benchmark) ===")
    header = (
        f"{'Model':<24} {'mAP@50':>8} {'mAP@50-95':>10} {'Prec':>8} "
        f"{'Rec':>8} {'F1':>8} {'SmallRec':>9} {'ms/img':>8}"
    )
    print(header)
    print("-" * len(header))
    for label, m in [
        (f"Baseline ({args.baseline})", baseline_metrics),
        ("Fine-tuned (best.pt)", finetuned_metrics),
    ]:
        print(
            f"{label:<24} {m['mAP50']:>8.4f} {m['mAP50_95']:>10.4f} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} "
            f"{m['small_target_recall']:>9.4f} {m['mean_latency_ms']:>8.2f}"
        )
    print(f"\n[eval] Report saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
