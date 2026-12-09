#!/usr/bin/env python3
"""Standalone Face Shield detection runner for images, video files, RTSP cameras, or webcams.

Usage:
  python run_face_shield_detection.py --source path/to/video.mp4 --save outputs/shield_out.mp4 --show
  python run_face_shield_detection.py --source 0 --show
  python run_face_shield_detection.py --source rtsp://user:pass@192.168.1.64:554/stream --sliced --show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import cv2

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common import IMG_EXTS, resolve_device  # noqa: E402
from src.detector import FaceShieldDetector, draw_face_shields  # noqa: E402


def run_inference(
    source: str,
    *,
    weights: Path = ROOT / "models" / "best.pt",
    imgsz: int = 640,
    conf: float = 0.35,
    iou: float = 0.45,
    sliced: Optional[bool] = None,
    save_path: Optional[Path] = None,
    show: bool = False,
    max_frames: int = 0,
    device: str = "",
) -> Dict[str, Any]:
    """Run Face Shield inference on an image, video stream, or webcam index."""
    if not weights.exists():
        raise FileNotFoundError(f"Trained weights not found at {weights}. Run training first.")

    dev = resolve_device(device)
    detector = FaceShieldDetector(weights, imgsz=imgsz, conf=conf, iou=iou, device=dev)

    src_path = Path(source)
    if src_path.exists() and src_path.is_file() and src_path.suffix.lower() in IMG_EXTS:
        frame = cv2.imread(str(src_path))
        if frame is None:
            raise RuntimeError(f"Unable to read image: {source}")
        use_sliced = (max(frame.shape[:2]) > 1000) if sliced is None else sliced
        dets = detector.detect(frame, sliced=use_sliced)
        annotated = draw_face_shields(frame, dets)
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), annotated)
        if show:
            cv2.imshow("Face Shield Detection", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return {"frames": 1, "detections": int(len(dets)), "sliced": use_sliced}

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    use_sliced = (max(w, h) > 1000) if sliced is None else sliced

    writer = None
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(save_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frames = 0
    total_detections = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if max_frames > 0 and frames >= max_frames:
                break
            frames += 1

            dets = detector.detect(frame, sliced=use_sliced)
            total_detections += int(len(dets))
            annotated = draw_face_shields(frame, dets)
            hud = f"Face Shields:{len(dets)} | {'TILED' if use_sliced else 'FULL'}"
            cv2.rectangle(annotated, (8, 6), (370, 36), (15, 18, 26), -1)
            cv2.putText(annotated, hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)

            if writer is not None:
                writer.write(annotated)
            if show:
                cv2.imshow("Face Shield Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    return {"frames": frames, "total_detections": total_detections, "sliced": use_sliced}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Standalone Face Shield detection runner")
    p.add_argument("--source", type=str, required=True, help="Image path, video path, rtsp:// URL, or webcam index (0)")
    p.add_argument("--weights", type=Path, default=ROOT / "models" / "best.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--sliced", dest="sliced", action="store_true", default=None)
    p.add_argument("--no-sliced", dest="sliced", action="store_false")
    p.add_argument("--save", type=Path, default=None, help="Optional path to save annotated image or MP4")
    p.add_argument("--show", action="store_true")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--device", type=str, default="")
    args = p.parse_args()

    summary = run_inference(
        args.source,
        weights=args.weights,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        sliced=args.sliced,
        save_path=args.save,
        show=args.show,
        max_frames=args.max_frames,
        device=args.device,
    )
    print("Run summary:", summary)
