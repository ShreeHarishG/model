#!/usr/bin/env python3
"""Run full HUM-01 video tracking benchmark suite:
1. Exact-GT crowded occlusion/line-crossing sequence (ByteTrack default vs CCTV-tuned vs BoT-SORT vs COCO baseline).
2. Real multi-person pedestrian / walkway clips (normal_intel_people.mp4, normal_intel_walk.mp4, normal_airtlab_01.mp4).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import resolve_device  # noqa: E402
from evaluate_tracking import evaluate_sequence  # noqa: E402
from generate_crowded_mot_benchmark import generate_benchmark  # noqa: E402


def main() -> int:
    device = resolve_device("")
    best_pt = PROJECT_ROOT / "models" / "best.pt"
    coco_pt = PROJECT_ROOT / "models" / "pretrained" / "yolo11n.pt"
    if not coco_pt.exists():
        coco_pt = Path("yolo11n.pt")

    bench_dir = PROJECT_ROOT / "outputs" / "benchmarks"
    meta = generate_benchmark(bench_dir, num_frames=180, fps=15.0, num_actors=16, seed=42)
    crowded_vid = Path(meta["video"])
    crowded_gt = Path(meta["gt_mot"])
    crowded_meta = bench_dir / "crowded_cctv_meta.json"

    crowded_runs: List[Dict[str, Any]] = []
    configs = [
        ("COCO yolo11n + ByteTrack Default", coco_pt, "bytetrack.yaml", None),
        ("Fine-tuned best.pt + ByteTrack Default", best_pt, "bytetrack.yaml", None),
        ("Fine-tuned best.pt + ByteTrack CCTV", best_pt, "bytetrack_cctv.yaml", bench_dir / "crowded_bytetrack_cctv.mp4"),
        ("Fine-tuned best.pt + BoT-SORT CCTV", best_pt, "botsort_cctv.yaml", None),
    ]
    for label, weights, tracker, save_vid in configs:
        print(f"[bench] Running {label} on {crowded_vid.name}...")
        res = evaluate_sequence(
            weights=weights,
            source=crowded_vid,
            tracker=tracker,
            imgsz=960,
            conf=0.35,
            max_frames=180,
            device=device,
            gt_mot=crowded_gt,
            meta_json=crowded_meta,
            save_video=save_vid,
        )
        crowded_runs.append({"label": label, **res})

    real_clips = [
        Path(r"W:\Tfrenzy\zbehaviour detection\test\online_clips\normal_intel_people.mp4"),
        Path(r"W:\Tfrenzy\zbehaviour detection\test\online_clips\normal_intel_walk.mp4"),
        Path(r"W:\Tfrenzy\zbehaviour detection\test\online_clips\normal_airtlab_01.mp4"),
    ]
    real_runs: List[Dict[str, Any]] = []
    for clip in real_clips:
        if not clip.exists():
            continue
        for tracker in ("bytetrack_cctv.yaml", "botsort_cctv.yaml"):
            save_path = (
                bench_dir / f"{clip.stem}_tracked.mp4"
                if (clip.stem == "normal_intel_people" and tracker == "bytetrack_cctv.yaml")
                else None
            )
            print(f"[bench] Running best.pt + {tracker} on {clip.name}...")
            res = evaluate_sequence(
                weights=best_pt,
                source=clip,
                tracker=tracker,
                imgsz=960,
                conf=0.35,
                max_frames=240,
                device=device,
                save_video=save_path,
            )
            real_runs.append(res)

    summary = {
        "device": device,
        "crowded_exact_gt_benchmark": {
            "gt_unique_actors": meta["gt_unique_actors"],
            "gt_line_in": meta["gt_line_in"],
            "gt_line_out": meta["gt_line_out"],
            "results": crowded_runs,
        },
        "real_cctv_clips": real_runs,
    }
    out_path = PROJECT_ROOT / "outputs" / "hum01_tracking_benchmark.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== HUM-01 Exact-GT Crowded Benchmark ===")
    hdr = f"{'Config':<38} {'Recall':>7} {'Prec':>7} {'IDF1':>7} {'IDSW':>5} {'Cont%':>7} {'CntMAE':>7} {'LineErr':>7} {'FPS':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in crowded_runs:
        m = r["mot_metrics"]
        print(
            f"{r['label']:<38} {m['person_recall']:>7.4f} {m['person_precision']:>7.4f} "
            f"{m['idf1']:>7.4f} {m['id_switches']:>5d} {m['mean_track_continuity_ratio']*100:>6.1f}% "
            f"{m['frame_count_mae']:>7.3f} {m.get('line_count_error', 0):>7d} {r['fps']:>6.1f}"
        )

    print("\n=== Real Pedestrian/Walkway CCTV Clips ===")
    rhdr = f"{'Clip':<24} {'Tracker':<20} {'Frames':>6} {'MeanPpl':>8} {'UniqIDs':>8} {'Short<3':>8} {'ContFr':>7} {'In/Out':>8} {'FPS':>6}"
    print(rhdr)
    print("-" * len(rhdr))
    for r in real_runs:
        io = f"{r['line_in']}/{r['line_out']}"
        print(
            f"{r['source']:<24} {r['tracker']:<20} {r['frames_processed']:>6d} "
            f"{r['mean_active_persons']:>8.2f} {r['unique_track_ids']:>8d} "
            f"{r['short_tracks_under_3_frames']:>8d} {r['mean_track_continuity_frames']:>7.1f} "
            f"{io:>8} {r['fps']:>6.1f}"
        )

    print(f"\n[bench] Saved full HUM-01 report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
