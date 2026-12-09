#!/usr/bin/env python3
"""Standalone plant/CCTV human detection + BoT-SORT tracking + zone intrusion + line crossing runner.

Automatically enables batched tiled inference (--sliced) for >1000px wide cameras (e.g. 1080p CCTV)
so distant workers on machinery are detected while preserving BoT-SORT ID continuity.

Usage:
  python run_human_detection.py --source path/to/video.mp4 --save outputs/tracked.mp4 --show
  python run_human_detection.py --source rtsp://user:pass@192.168.1.64:554/stream --show
  python run_human_detection.py --source 0 --show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import cv2

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common import resolve_device  # noqa: E402
from src.analytics_engine import HumanAnalyticsEngine  # noqa: E402

DEFAULT_WEIGHTS = ROOT / "models" / "best.pt"
DEFAULT_TRACKER = "botsort_cctv.yaml"

# Normalized [0..1] intrusion polygon and directional counting line (left of A->B is "in")
INTRUSION_ZONE = [(0.15, 0.45), (0.85, 0.45), (0.85, 0.90), (0.15, 0.90)]
COUNT_LINE = ((0.50, 0.20), (0.50, 0.90))


def run(
    source: str,
    weights: Path = DEFAULT_WEIGHTS,
    tracker: str = DEFAULT_TRACKER,
    imgsz: int = 960,
    conf: float = 0.35,
    sliced: Optional[bool] = None,
    save_path: Optional[Path] = None,
    show: bool = False,
    max_frames: int = 0,
    device: str = "",
) -> Dict[str, int]:
    """Run human detection, BoT-SORT tracking, zone intrusion, and line counting on a video source."""
    dev = resolve_device(device)
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    use_sliced = (max(w, h) > 1000) if sliced is None else sliced

    engine = HumanAnalyticsEngine(
        weights_path=weights,
        tracker=tracker,
        imgsz=imgsz,
        device=dev,
        slice_size=640,
        slice_overlap=0.25,
    )
    stream_cfg = {
        "tracker": tracker,
        "sliced": use_sliced,
        "zones": [
            {
                "id": "intrusion-zone",
                "name": "Zone",
                "color": "#facc15",
                "points": [list(pt) for pt in INTRUSION_ZONE],
            }
        ],
        "lines": [
            {
                "id": "count-line",
                "name": "Line",
                "color": "#38bdf8",
                "points": [list(COUNT_LINE[0]), list(COUNT_LINE[1])],
            }
        ],
        "services": {
            "person_detection": {"enabled": True, "conf": conf, "zones": []},
            "intrusion_detection": {
                "enabled": True,
                "conf": conf,
                "zones": ["intrusion-zone"],
                "dwell_sec": 0.5,
            },
            "line_crossing": {"enabled": True, "conf": conf, "lines": ["count-line"]},
        },
    }

    writer = None
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(save_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frames = 0
    last_metrics: Dict[str, int] = {}
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if max_frames > 0 and frames >= max_frames:
                break
            frames += 1

            annotated, metrics = engine.process_frame(frame, stream_cfg, timestamp=frames / max(1.0, fps))
            last_metrics = metrics
            hud = (
                f"People:{metrics['active_persons']} | Unique:{metrics['unique_tracks']} | "
                f"Intruders:{metrics['active_intruders']} | In:{metrics['total_in']} Out:{metrics['total_out']} | "
                f"{'TILED' if use_sliced else 'FULL'}"
            )
            cv2.rectangle(annotated, (8, 6), (780, 36), (15, 18, 26), -1)
            cv2.putText(annotated, hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)

            if writer is not None:
                writer.write(annotated)
            if show:
                cv2.imshow("HUM-01 Human Detection + BoT-SORT", annotated)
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
        "sliced": use_sliced,
        "unique_tracks": int(last_metrics.get("unique_tracks", 0)),
        "in_count": int(last_metrics.get("total_in", 0)),
        "out_count": int(last_metrics.get("total_out", 0)),
        "intrusion_events": int(last_metrics.get("intrusion_events_total", 0)),
    }


if __name__ == "__main__":
    default_vid = ROOT / "MILL_01_FORMING_SECTION_PIPE_PLANT_20260714163557_20260714164037_871828.mp4"
    parser = argparse.ArgumentParser(description="HUM-01 Human Detection + BoT-SORT CCTV runner")
    parser.add_argument(
        "--source",
        type=str,
        default=str(default_vid) if default_vid.exists() else None,
        help="Path to .mp4/.avi video, rtsp:// URL, image folder, or webcam index (e.g. 0)",
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--tracker", type=str, default=DEFAULT_TRACKER)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--sliced", dest="sliced", action="store_true", default=None, help="Force tiled 1080p+ CCTV mode")
    parser.add_argument("--no-sliced", dest="sliced", action="store_false", help="Disable tiled mode for maximum speed")
    parser.add_argument("--save", type=Path, default=None, help="Optional output annotated MP4 path")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()
    if not args.source:
        parser.error("--source is required (pass path/to/video.mp4, rtsp://..., or 0 for webcam).")

    summary = run(
        source=args.source,
        weights=args.weights,
        tracker=args.tracker,
        imgsz=args.imgsz,
        conf=args.conf,
        sliced=args.sliced,
        save_path=args.save,
        show=args.show,
        max_frames=args.max_frames,
        device=args.device,
    )
    print("Run summary:", summary)
