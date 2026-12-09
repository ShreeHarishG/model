#!/usr/bin/env python3
"""Export trained YOLO11 human detection weights to ONNX and verify ONNX Runtime parity."""

from __future__ import annotations

import argparse
import json
import shutil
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
    """Decode (1, 5, N) YOLO11 single-class output to xyxy boxes and scores."""
    preds = np.squeeze(raw_out, axis=0)
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T  # (N, 5) -> cx, cy, w, h, score

    scores = preds[:, 4]
    keep = scores >= conf_thr
    if not np.any(keep):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    preds = preds[keep]
    scores = scores[keep]
    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0

    # OpenCV NMS expects [x, y, w, h]
    xywh_list = np.stack([x1, y1, bw, bh], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(xywh_list, scores.tolist(), conf_thr, iou_thr)
    if len(idxs) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    flat_idxs = np.array(idxs).reshape(-1)
    dw, dh = pad
    oh, ow = orig_hw
    boxes_out: List[List[float]] = []
    scores_out: List[float] = []
    for i in flat_idxs:
        bx1 = max(0.0, min(float(ow), (cx[i] - bw[i] / 2.0 - dw) / ratio))
        by1 = max(0.0, min(float(oh), (cy[i] - bh[i] / 2.0 - dh) / ratio))
        bx2 = max(0.0, min(float(ow), (cx[i] + bw[i] / 2.0 - dw) / ratio))
        by2 = max(0.0, min(float(oh), (cy[i] + bh[i] / 2.0 - dh) / ratio))
        boxes_out.append([bx1, by1, bx2, by2])
        scores_out.append(float(scores[i]))
    return np.array(boxes_out, dtype=np.float32), np.array(scores_out, dtype=np.float32)


def _iou_one(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    cfg = load_settings().get("export", {})
    p = argparse.ArgumentParser(description="Export best.pt to ONNX and verify with ONNX Runtime")
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "best.pt")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "best.onnx")
    p.add_argument("--imgsz", type=int, default=int(cfg.get("imgsz", 640)))
    p.add_argument("--opset", type=int, default=int(cfg.get("opset", 17)))
    p.add_argument("--simplify", action="store_true", default=bool(cfg.get("simplify", True)))
    p.add_argument("--dynamic", action="store_true", default=bool(cfg.get("dynamic", False)))
    p.add_argument("--half", action="store_true", default=bool(cfg.get("half", False)))
    p.add_argument("--verify-dir", type=Path, default=resolve_dataset_root() / "test" / "images")
    p.add_argument("--verify-count", type=int, default=10)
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
    export_kwargs: Dict[str, Any] = {
        "format": "onnx",
        "imgsz": args.imgsz,
        "opset": args.opset,
        "simplify": args.simplify,
        "dynamic": args.dynamic,
    }
    if args.half:
        export_kwargs["half"] = True
    exported_path = Path(pt_model.export(**export_kwargs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != args.out.resolve():
        shutil.move(str(exported_path), str(args.out))

    onnx_model = onnx.load(str(args.out))
    onnx.checker.check_model(onnx_model)
    size_mb = round(args.out.stat().st_size / (1024 * 1024), 2)
    print(f"[export] ONNX model verified ({size_mb} MB): {args.out}")

    providers = ["CPUExecutionProvider"]
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    session = ort.InferenceSession(str(args.out), providers=providers)
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    output_shape = session.get_outputs()[0].shape

    sample_imgs = []
    if args.verify_dir.exists():
        sample_imgs = sorted([p for p in args.verify_dir.iterdir() if p.suffix.lower() in IMG_EXTS])[
            : args.verify_count
        ]

    pt_device = resolve_device("")
    latencies_ms: List[float] = []
    box_count_diffs: List[int] = []
    matched_ious: List[float] = []

    for img_path in sample_imgs:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        padded, ratio, pad = letterbox_image(bgr, args.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        t0 = time.perf_counter()
        raw_out = session.run(None, {input_name: blob})[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        onnx_boxes, _ = decode_yolo_onnx(raw_out, ratio, pad, bgr.shape[:2], conf_thr=0.35, iou_thr=0.45)
        pt_res = pt_model.predict(bgr, imgsz=args.imgsz, conf=0.35, iou=0.45, device=pt_device, verbose=False)
        pt_boxes = (
            pt_res[0].boxes.xyxy.cpu().numpy()
            if pt_res[0].boxes is not None and len(pt_res[0].boxes) > 0
            else np.zeros((0, 4), dtype=np.float32)
        )
        box_count_diffs.append(abs(len(onnx_boxes) - len(pt_boxes)))
        for pb in pt_boxes:
            if len(onnx_boxes) > 0:
                matched_ious.append(max(_iou_one(pb, ob) for ob in onnx_boxes))

    verification: Dict[str, Any] = {
        "onnx_path": str(args.out.resolve()),
        "size_mb": size_mb,
        "opset": args.opset,
        "ort_providers_active": session.get_providers(),
        "input_name": input_name,
        "input_shape": input_shape,
        "output_shape": output_shape,
        "verified_images": len(latencies_ms),
        "mean_ort_latency_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "mean_matched_box_iou_vs_pt": round(statistics.mean(matched_ious), 4) if matched_ious else None,
        "max_box_count_diff_vs_pt": max(box_count_diffs) if box_count_diffs else 0,
    }
    report_path = PROJECT_ROOT / "outputs" / "onnx_verification.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(verification, indent=2), encoding="utf-8")

    print(
        f"[export] ORT providers={verification['ort_providers_active']} | "
        f"mean_latency={verification['mean_ort_latency_ms']} ms | "
        f"mean_box_IoU_vs_PT={verification['mean_matched_box_iou_vs_pt']}"
    )
    print(f"[export] Verification saved to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
