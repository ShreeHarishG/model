#!/usr/bin/env python3
"""Export Face Shield YOLO11 weights to ONNX and verify ONNX Runtime box parity."""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import IMG_EXTS, PROJECT_ROOT, load_settings, resolve_dataset_root, resolve_device  # noqa: E402


def letterbox_image(img_bgr: np.ndarray, imgsz: int) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize and pad image with stride-aligned 114 border matching Ultralytics."""
    h0, w0 = img_bgr.shape[:2]
    r = min(imgsz / h0, imgsz / w0)
    new_unpad = (int(round(w0 * r)), int(round(h0 * r)))
    dw = (imgsz - new_unpad[0]) / 2.0
    dh = (imgsz - new_unpad[1]) / 2.0

    resized = cv2.resize(img_bgr, new_unpad, interpolation=cv2.INTER_LINEAR) if (w0, h0) != new_unpad else img_bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, (dw, dh)


def decode_yolo_onnx(
    raw_out: np.ndarray,
    ratio: float,
    pad: Tuple[float, float],
    orig_hw: Tuple[int, int],
    *,
    conf_thr: float = 0.25,
    iou_thr: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode (1, 5, N) single-class YOLO11 ONNX output to xyxy boxes and scores."""
    preds = np.squeeze(raw_out, axis=0)
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T
    scores = preds[:, 4]
    keep = scores >= conf_thr
    if not np.any(keep):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    preds = preds[keep]
    scores = scores[keep]
    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    xywh_list = np.stack([cx - bw / 2.0, cy - bh / 2.0, bw, bh], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(xywh_list, scores.tolist(), conf_thr, iou_thr)
    if len(idxs) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    dw, dh = pad
    oh, ow = orig_hw
    boxes_out: List[List[float]] = []
    scores_out: List[float] = []
    for i in np.array(idxs).reshape(-1):
        boxes_out.append([
            max(0.0, min(float(ow), (cx[i] - bw[i] / 2.0 - dw) / ratio)),
            max(0.0, min(float(oh), (cy[i] - bh[i] / 2.0 - dh) / ratio)),
            max(0.0, min(float(ow), (cx[i] + bw[i] / 2.0 - dw) / ratio)),
            max(0.0, min(float(oh), (cy[i] + bh[i] / 2.0 - dh) / ratio)),
        ])
        scores_out.append(float(scores[i]))
    return np.array(boxes_out, dtype=np.float32), np.array(scores_out, dtype=np.float32)


def _mean_iou(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 and len(b) == 0:
        return 1.0
    if len(a) == 0 or len(b) == 0:
        return 0.0
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    bb = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    iou = inter / np.maximum(1e-6, aa[:, None] + bb[None, :] - inter)
    return float(np.mean(np.max(iou, axis=1)))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    cfg = load_settings().get("export", {})
    p = argparse.ArgumentParser(description="Export Face Shield YOLO11 weights to ONNX")
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "best.pt")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "best.onnx")
    p.add_argument("--imgsz", type=int, default=int(cfg.get("imgsz", 640)))
    p.add_argument("--opset", type=int, default=int(cfg.get("opset", 17)))
    p.add_argument("--simplify", action="store_true", default=bool(cfg.get("simplify", True)))
    p.add_argument("--dynamic", action="store_true", default=bool(cfg.get("dynamic", False)))
    p.add_argument("--verify-images", type=int, default=8)
    p.add_argument("--report", type=Path, default=PROJECT_ROOT / "outputs" / "onnx_verification.json")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.weights.exists():
        raise FileNotFoundError(f"Trained weights not found: {args.weights}")

    import onnx
    import onnxruntime as ort
    from ultralytics import YOLO

    pt_model = YOLO(str(args.weights))
    print(f"[export] Exporting {args.weights} -> ONNX (imgsz={args.imgsz}, opset={args.opset})...")
    exported_path = Path(
        pt_model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=args.simplify,
            dynamic=args.dynamic,
        )
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != args.out.resolve():
        shutil.move(str(exported_path), str(args.out))

    onnx.checker.check_model(onnx.load(str(args.out)))
    size_mb = round(args.out.stat().st_size / (1024 * 1024), 2)

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(str(args.out), providers=providers)
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape

    test_img_dir = resolve_dataset_root() / "test" / "images"
    sample_imgs = sorted(p for p in test_img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)[: args.verify_images]
    dev = resolve_device("")
    ious: List[float] = []
    lat_ms: List[float] = []

    for p in sample_imgs:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        lb, ratio, pad = letterbox_image(bgr, args.imgsz)
        blob = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0

        t0 = time.perf_counter()
        raw = session.run(None, {input_name: blob})[0]
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        ort_boxes, _ = decode_yolo_onnx(raw, ratio, pad, bgr.shape[:2], conf_thr=0.25, iou_thr=0.45)

        pt_res = pt_model.predict(bgr, imgsz=args.imgsz, conf=0.25, iou=0.45, device=dev, verbose=False)
        b_pt = pt_res[0].boxes
        pt_boxes = b_pt.xyxy.cpu().numpy().astype(np.float32) if b_pt is not None and len(b_pt) else np.zeros((0, 4), dtype=np.float32)
        ious.append(_mean_iou(pt_boxes, ort_boxes))

    summary = {
        "weights_pt": str(args.weights.resolve()),
        "onnx_path": str(args.out.resolve()),
        "onnx_size_mb": size_mb,
        "input_shape": [int(x) if isinstance(x, int) else str(x) for x in input_shape],
        "ort_providers": session.get_providers(),
        "samples_verified": len(sample_imgs),
        "mean_ort_latency_ms": round(statistics.fmean(lat_ms), 2) if lat_ms else 0.0,
        "mean_box_iou_vs_pt": round(statistics.fmean(ious), 4) if ious else 0.0,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[export] Verified {args.out} ({size_mb} MB) | "
        f"mean_latency={summary['mean_ort_latency_ms']:.2f} ms | "
        f"mean_box_IoU_vs_PT={summary['mean_box_iou_vs_pt']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
