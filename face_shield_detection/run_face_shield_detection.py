#!/usr/bin/env python3
"""Two-stage Human -> Face Shield inference runner (or single-stage with --no-two-stage).

Stage 1 uses human_detection/models/best.pt to find people in the scene.
Stage 2 crops each detected person's upper-body/head ROI and runs face_shield_detection/models/best.pt.

Usage:
  python run_face_shield_detection.py --source test.mp4 --save outputs/shield_two_stage.mp4 --show
  python run_face_shield_detection.py --source 0 --show
  python run_face_shield_detection.py --source test.mp4 --no-two-stage --save outputs/shield_single.mp4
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
from src.detector import (  # noqa: E402
    FaceShieldDetector,
    TwoStageFaceShieldDetector,
    draw_face_shields,
)

DEFAULT_HUMAN_WEIGHTS = (
    ROOT / "models" / "person_cctv.pt"
    if (ROOT / "models" / "person_cctv.pt").exists()
    else ROOT.parent / "human_detection" / "models" / "best.pt"
)
DEFAULT_COCO_PERSON_WEIGHTS = (
    ROOT / "models" / "person_coco.pt"
    if (ROOT / "models" / "person_coco.pt").exists()
    else ROOT / "models" / "pretrained" / "yolo11n.pt"
)


def run_inference(
    source: str,
    *,
    weights: Path = ROOT / "models" / "best.pt",
    person_weights: Optional[Path] = DEFAULT_HUMAN_WEIGHTS,
    coco_person_weights: Optional[Path] = DEFAULT_COCO_PERSON_WEIGHTS,
    two_stage: bool = True,
    imgsz: int = 640,
    person_imgsz: Optional[int] = None,
    conf: float = 0.45,
    person_conf: Optional[float] = None,
    iou: float = 0.45,
    sliced: bool = False,
    save_path: Optional[Path] = None,
    show: bool = False,
    max_frames: int = 0,
    device: str = "",
) -> Dict[str, Any]:
    """Run two-stage Human->FaceShield (or single-stage) inference on an image, video, or webcam."""
    if not weights.exists():
        raise FileNotFoundError(f"Face shield weights not found at {weights}")

    dev = resolve_device(device)
    p_imgsz = person_imgsz if person_imgsz is not None else (960 if sliced else 640)
    p_conf = person_conf if person_conf is not None else (0.35 if sliced else 0.30)
    use_two_stage = bool(two_stage and person_weights is not None and person_weights.exists())
    if use_two_stage:
        detector: Any = TwoStageFaceShieldDetector(
            person_weights=person_weights,  # type: ignore[arg-type]
            shield_weights=weights,
            coco_person_weights=coco_person_weights,
            person_imgsz=p_imgsz,
            shield_imgsz=imgsz,
            person_conf=p_conf,
            shield_conf=conf,
            iou=iou,
            device=dev,
        )
    else:
        detector = FaceShieldDetector(weights, imgsz=imgsz, conf=conf, iou=iou, device=dev)

    def _infer_frame(frame_bgr: Any):
        if use_two_stage:
            dets, persons = detector.detect(frame_bgr, sliced_person=sliced)
            shield_ok = sum(1 for p in persons if p.has_shield)
            no_shield = len(persons) - shield_ok
            hud = f"Workers:{len(persons)} | Shield:{shield_ok} | NoShield:{no_shield} | TWO-STAGE"
            return draw_face_shields(frame_bgr, dets, persons=persons), dets, persons, hud
        dets = detector.detect(frame_bgr, sliced=sliced)
        hud = f"Face Shields:{len(dets)} | {'TILED' if sliced else 'FULL'}"
        return draw_face_shields(frame_bgr, dets), dets, [], hud

    src_path = Path(source)
    if src_path.exists() and src_path.is_file() and src_path.suffix.lower() in IMG_EXTS:
        frame = cv2.imread(str(src_path))
        if frame is None:
            raise RuntimeError(f"Unable to read image: {source}")
        annotated, dets, persons, _ = _infer_frame(frame)
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), annotated)
        if show:
            cv2.imshow("Face Shield Detection", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return {
            "frames": 1,
            "two_stage": use_two_stage,
            "workers": len(persons),
            "detections": int(len(dets)),
        }

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    writer = None
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(save_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frames = 0
    total_detections = 0
    total_workers_seen = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if max_frames > 0 and frames >= max_frames:
                break
            frames += 1

            annotated, dets, persons, hud = _infer_frame(frame)
            total_detections += int(len(dets))
            total_workers_seen += len(persons)
            cv2.rectangle(annotated, (8, 6), (620, 36), (15, 18, 26), -1)
            cv2.putText(annotated, hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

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

    return {
        "frames": frames,
        "two_stage": use_two_stage,
        "total_detections": total_detections,
        "mean_workers_per_frame": round(total_workers_seen / max(1, frames), 2),
        "sliced": sliced,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Two-stage Human -> Face Shield PPE detector")
    p.add_argument("--source", type=str, required=True, help="Image path, video path, rtsp:// URL, or webcam index (0)")
    p.add_argument("--weights", type=Path, default=ROOT / "models" / "best.pt")
    p.add_argument("--person-weights", type=Path, default=DEFAULT_HUMAN_WEIGHTS)
    p.add_argument("--no-two-stage", action="store_true", help="Run Face Shield model directly without Stage 1 human detection")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--person-imgsz", type=int, default=None, help="Stage 1 human detector imgsz (default: 960 if --sliced else 640)")
    p.add_argument("--conf", type=float, default=0.45)
    p.add_argument("--person-conf", type=float, default=None, help="Stage 1 human detector conf (default: 0.35 if --sliced else 0.30)")
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--sliced", action="store_true", help="Enable tiled Stage 1 human detection for wide distant CCTV")
    p.add_argument("--save", type=Path, default=None, help="Optional path to save annotated image or MP4")
    p.add_argument("--show", action="store_true")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--device", type=str, default="")
    args = p.parse_args()

    summary = run_inference(
        args.source,
        weights=args.weights,
        person_weights=args.person_weights,
        two_stage=not args.no_two_stage,
        imgsz=args.imgsz,
        person_imgsz=args.person_imgsz,
        conf=args.conf,
        person_conf=args.person_conf,
        iou=args.iou,
        sliced=args.sliced,
        save_path=args.save,
        show=args.show,
        max_frames=args.max_frames,
        device=args.device,
    )
    print("Run summary:", summary)
