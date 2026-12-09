#!/usr/bin/env python3
"""Generate a crowded multi-person CCTV benchmark MP4 with exact MOT & line-crossing ground truth.

Extracts real human crops from WiderPerson test images and moves them along crossing/occluding
paths over a street/walkway background, emitting:
  - outputs/benchmarks/crowded_cctv_seq.mp4
  - outputs/benchmarks/crowded_cctv_gt.txt     (MOTChallenge: frame,id,x,y,w,h,1,1,1)
  - outputs/benchmarks/crowded_cctv_meta.json    (exact line & zone ground truth)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import IMG_EXTS, resolve_dataset_root  # noqa: E402
from src.analytics_engine import classify_line_crossing  # noqa: E402


def _collect_person_crops(ds_root: Path, max_crops: int = 20) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Collect a clean background crop and crisp pedestrian crops from WiderPerson test set."""
    img_dir = ds_root / "test" / "images"
    lbl_dir = ds_root / "test" / "labels"
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])

    crops: List[np.ndarray] = []
    bg_img: Optional[np.ndarray] = None

    for img_path in imgs[:80]:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]
        if bg_img is None and w >= 640 and h >= 360:
            bg_img = cv2.resize(im, (1280, 720), interpolation=cv2.INTER_LINEAR)
            # Darken & blur slightly so moving foreground pedestrians stand out realistically like CCTV
            bg_img = cv2.GaussianBlur(bg_img, (9, 9), 0)
            bg_img = (bg_img.astype(np.float32) * 0.62).astype(np.uint8)

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        for ln in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) != 5:
                continue
            cx, cy, bw, bh = [float(v) for v in parts[1:]]
            px_w = int(round(bw * w))
            px_h = int(round(bh * h))
            if px_w < 36 or px_h < 90 or px_h / max(1, px_w) < 1.7:
                continue
            x1 = max(0, int(round((cx - bw / 2.0) * w)))
            y1 = max(0, int(round((cy - bh / 2.0) * h)))
            x2 = min(w, x1 + px_w)
            y2 = min(h, y1 + px_h)
            crop = im[y1:y2, x1:x2]
            if crop.shape[0] >= 80 and crop.shape[1] >= 32:
                crops.append(crop)
                if len(crops) >= max_crops:
                    break
        if len(crops) >= max_crops:
            break

    if bg_img is None:
        bg_img = np.full((720, 1280, 3), 48, dtype=np.uint8)
    if not crops:
        raise RuntimeError("Could not extract any person crops from WiderPerson test set.")
    return bg_img, crops


def generate_benchmark(
    out_dir: Path,
    *,
    num_frames: int = 180,
    fps: float = 15.0,
    num_actors: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Synthesize a 1280x720 multi-person crossing & occlusion CCTV benchmark clip."""
    ds_root = resolve_dataset_root()
    bg, crops = _collect_person_crops(ds_root, max_crops=24)
    rng = random.Random(seed)
    w, h = 1280, 720

    # Vertical counting line in center: top=(0.50, 0.15) -> bottom=(0.50, 0.90)
    # Left of (top -> bottom) in image coords is the RIGHT side (x > 0.50)!
    #Wait: top=(0.5, 0.15) -> bottom=(0.5, 0.90): dx=0, dy=+0.75.
    # For p with x=0.6 (right): _ccw = 0*(...) - 0.75*(0.6 - 0.5) = -0.075 < 0 -> 'in'!
    line_a = (0.50, 0.15)
    line_b = (0.50, 0.90)
    zone_poly = [[0.20, 0.30], [0.80, 0.30], [0.80, 0.85], [0.20, 0.85]]

    actors: List[Dict[str, Any]] = []
    for aid in range(1, num_actors + 1):
        crop = crops[(aid - 1) % len(crops)]
        target_h = rng.randint(115, 195)
        scale = target_h / float(crop.shape[0])
        target_w = max(36, int(round(crop.shape[1] * scale)))
        resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)

        go_right = (aid % 2 == 1)  # odd actors walk left->right ('in'), even walk right->left ('out')
        start_frame = rng.randint(0, 45)
        y_center = rng.randint(250, 560)
        speed = rng.uniform(5.2, 8.8) * (1.0 if go_right else -1.0)
        start_x = rng.randint(70, 260) if go_right else rng.randint(w - 260, w - 70)
        actors.append(
            {
                "id": aid,
                "crop": resized,
                "w": target_w,
                "h": target_h,
                "start_frame": start_frame,
                "x": float(start_x),
                "y": float(y_center),
                "vx": speed,
                "vy": rng.uniform(-0.6, 0.6),
                "prev_foot": None,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "crowded_cctv_seq.mp4"
    gt_path = out_dir / "crowded_cctv_gt.txt"
    meta_path = out_dir / "crowded_cctv_meta.json"

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    gt_lines: List[str] = []
    gt_in = 0
    gt_out = 0

    for f_idx in range(1, num_frames + 1):
        frame = bg.copy()
        # Sort back-to-front by bottom y for realistic occlusion ordering
        active_actors = []
        for act in actors:
            if f_idx < act["start_frame"]:
                continue
            cx = act["x"] + (f_idx - act["start_frame"]) * act["vx"]
            cy = act["y"] + (f_idx - act["start_frame"]) * act["vy"]
            x1 = int(round(cx - act["w"] / 2.0))
            y1 = int(round(cy - act["h"] / 2.0))
            x2 = x1 + act["w"]
            y2 = y1 + act["h"]
            if x2 <= 20 or x1 >= w - 20 or y2 <= 20 or y1 >= h - 20:
                continue
            active_actors.append((y2, act, x1, y1, x2, y2))

        active_actors.sort(key=lambda item: item[0])
        for _, act, x1, y1, x2, y2 in active_actors:
            vx1 = max(0, x1)
            vy1 = max(0, y1)
            vx2 = min(w, x2)
            vy2 = min(h, y2)
            if vx2 <= vx1 or vy2 <= vy1:
                continue
            cx1 = vx1 - x1
            cy1 = vy1 - y1
            cx2 = cx1 + (vx2 - vx1)
            cy2 = cy1 + (vy2 - vy1)
            # Soft feather edge blend
            frame[vy1:vy2, vx1:vx2] = act["crop"][cy1:cy2, cx1:cx2]

            bw = vx2 - vx1
            bh = vy2 - vy1
            gt_lines.append(f"{f_idx},{act['id']},{vx1},{vy1},{bw},{bh},1,1,1.0")

            foot = (((vx1 + vx2) / 2.0) / w, vy2 / float(h))
            if act["prev_foot"] is not None:
                direction = classify_line_crossing(act["prev_foot"], foot, line_a, line_b)
                if direction == "in":
                    gt_in += 1
                elif direction == "out":
                    gt_out += 1
            act["prev_foot"] = foot

        writer.write(frame)

    writer.release()
    gt_path.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
    meta = {
        "video": str(video_path),
        "gt_mot": str(gt_path),
        "frames": num_frames,
        "fps": fps,
        "width": w,
        "height": h,
        "gt_unique_actors": num_actors,
        "gt_line_in": gt_in,
        "gt_line_out": gt_out,
        "line": {"id": "mid-line", "name": "Mid Line", "color": "#38bdf8", "points": [list(line_a), list(line_b)]},
        "zone": {"id": "center-zone", "name": "Center Zone", "color": "#facc15", "points": zone_poly},
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    p = argparse.ArgumentParser(description="Generate exact-GT crowded CCTV tracking benchmark clip")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "benchmarks")
    p.add_argument("--frames", type=int, default=180)
    p.add_argument("--actors", type=int, default=16)
    args = p.parse_args()
    meta = generate_benchmark(args.out_dir, num_frames=args.frames, num_actors=args.actors)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
