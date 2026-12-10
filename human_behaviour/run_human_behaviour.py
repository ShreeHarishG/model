#!/usr/bin/env python3
"""Standalone CLI runner for Human Safety & Behaviour (HUM-01 .. HUM-05) with per-feature toggles.

Usage:
  python run_human_behaviour.py --source path/to/video.mp4 --save outputs/out.mp4 --show
  python run_human_behaviour.py --source phone.mp4 --no-man-down --no-zones
  python run_human_behaviour.py --source cctv.mp4 --sliced --no-phone --show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import cv2

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.behaviour_engine import HumanBehaviourEngine  # noqa: E402
from src.common import load_settings, resolve_device  # noqa: E402


def run_cli(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_settings()
    dev = resolve_device(args.device)
    engine = HumanBehaviourEngine(
        models_dir=ROOT / "models",
        cfg=cfg,
        tracker=args.tracker,
        device=dev,
    )

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open source: {args.source}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    use_sliced = (max(w, h) > 1000) if args.sliced is None else bool(args.sliced)

    stream_cfg: Dict[str, Any] = {
        "tracker": args.tracker,
        "sliced": use_sliced,
        "zones": (
            [
                {
                    "id": "default-zone",
                    "name": "Safety Zone",
                    "color": "#facc15",
                    "points": [[0.10, 0.15], [0.90, 0.15], [0.90, 0.90], [0.10, 0.90]],
                }
            ]
            if args.zones
            else []
        ),
        "lines": (
            [
                {
                    "id": "default-line",
                    "name": "Gate Line",
                    "color": "#38bdf8",
                    "points": [[0.50, 0.15], [0.50, 0.90]],
                }
            ]
            if args.lines
            else []
        ),
        "services": {
            "human_detection": {"enabled": not args.no_human, "conf": args.conf, "zones": []},
            "tracking": {"enabled": not args.no_tracking},
            "man_down": {"enabled": not args.no_man_down, "dwell_sec": args.man_down_sec},
            "mobile_phone": {
                "enabled": not args.no_phone,
                "conf": args.phone_conf,
                "zones": [],
                "dwell_sec": args.phone_sec,
            },
            "zone_intrusion": {
                "enabled": bool(args.zones),
                "conf": args.conf,
                "zones": ["default-zone"] if args.zones else [],
                "dwell_sec": 1.0,
            },
            "line_crossing": {
                "enabled": bool(args.lines),
                "conf": args.conf,
                "lines": ["default-line"] if args.lines else [],
            },
            "fall_detection": {"enabled": engine.fall_model_ready() and (not args.no_fall or args.fall), "conf": args.fall_conf},
        },
    }

    writer = None
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frames = 0
    last_metrics: Dict[str, Any] = {}
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if args.max_frames > 0 and frames >= args.max_frames:
                break
            frames += 1

            annotated, metrics = engine.process_frame(frame, stream_cfg, timestamp=frames / max(1.0, fps))
            last_metrics = metrics
            hud = (
                f"People:{metrics['active_people']} | ManDown:{metrics['active_man_down']} | "
                f"Fall:{metrics['active_falls']} | Phone:{metrics['active_phone']} | "
                f"Intr:{metrics['active_intruders']} | In:{metrics['total_in']} Out:{metrics['total_out']}"
            )
            cv2.rectangle(annotated, (8, 6), (860, 36), (15, 18, 26), -1)
            cv2.putText(annotated, hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

            if writer is not None:
                writer.write(annotated)
            if args.show:
                cv2.imshow("Human Safety & Behaviour (HUM-01..05)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    return {"frames": frames, **last_metrics}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Human Safety & Behaviour (HUM-01..05) CLI runner")
    p.add_argument("--source", type=str, required=True, help="Video path, rtsp:// URL, image folder, or webcam index (0)")
    p.add_argument("--tracker", type=str, default="botsort_cctv.yaml")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--phone-conf", type=float, default=0.32)
    p.add_argument("--fall-conf", type=float, default=0.68)
    p.add_argument("--man-down-sec", type=float, default=2.0)
    p.add_argument("--phone-sec", type=float, default=1.5)
    p.add_argument("--sliced", dest="sliced", action="store_true", default=None, help="Force tiled 1080p+ CCTV mode (auto >1000px)")
    p.add_argument("--no-sliced", dest="sliced", action="store_false", help="Disable tiled mode for faster unsliced inference")
    p.add_argument("--no-human", action="store_true")
    p.add_argument("--no-tracking", action="store_true")
    p.add_argument("--no-man-down", action="store_true")
    p.add_argument("--no-phone", action="store_true")
    p.add_argument("--zones", action="store_true", help="Enable default safety zone intrusion check")
    p.add_argument("--lines", action="store_true", help="Enable default directional counting line")
    p.add_argument("--fall", action="store_true", help="Force-enable HUM-03 Fall Detection")
    p.add_argument("--no-fall", action="store_true", help="Disable HUM-03 Fall Detection")
    p.add_argument("--save", type=Path, default=None)
    p.add_argument("--show", action="store_true")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--device", type=str, default="")
    args = p.parse_args()

    print("Run summary:", run_cli(args))
