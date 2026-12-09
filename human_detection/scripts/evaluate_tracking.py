#!/usr/bin/env python3
"""Evaluate YOLO11 + ByteTrack / BoT-SORT tracking metrics for HUM-01:
- With --gt-mot: computes exact Person Recall, Precision, IDF1, ID Switches (IDSW),
  Track Fragmentation, Track Continuity %, Frame Count MAE, and Line Crossing Count Error.
- Without --gt-mot: computes real-video FPS, active person stats, track continuity length,
  short-track flicker rate, and potential re-ID jump rate.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import IMG_EXTS, load_settings, resolve_dataset_root, resolve_device  # noqa: E402
from src.analytics_engine import HumanAnalyticsEngine  # noqa: E402


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(0.0, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    ab = np.maximum(0.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
    union = aa[:, None] + ab[None, :] - inter
    return np.where(union > 1e-6, inter / union, 0.0)


def _load_mot_gt(gt_path: Path) -> Dict[int, List[Tuple[int, np.ndarray]]]:
    """Parse MOTChallenge txt into {frame_1idx: [(gt_id, xyxy_box), ...]}."""
    frames: Dict[int, List[Tuple[int, np.ndarray]]] = defaultdict(list)
    for ln in gt_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = [float(x) for x in ln.split(",")]
        f_idx = int(parts[0])
        tid = int(parts[1])
        x, y, w, h = parts[2], parts[3], parts[4], parts[5]
        frames[f_idx].append((tid, np.array([x, y, x + w, y + h], dtype=np.float32)))
    return frames


def compute_mot_metrics(
    gt_by_frame: Dict[int, List[Tuple[int, np.ndarray]]],
    pred_by_frame: Dict[int, List[Tuple[int, np.ndarray]]],
    *,
    iou_thr: float = 0.50,
) -> Dict[str, Any]:
    """Compute Recall, Precision, IDF1, ID switches, Fragmentation, Track Continuity, and Count MAE."""
    all_frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))
    tp_total = 0
    fp_total = 0
    fn_total = 0
    id_switches = 0
    fragmentations = 0

    last_gt_pred_id: Dict[int, int] = {}
    gt_was_tracked: Dict[int, bool] = {}
    gt_total_frames: Dict[int, int] = defaultdict(int)
    gt_matched_frames: Dict[int, int] = defaultdict(int)
    pred_total_frames: Dict[int, int] = defaultdict(int)
    pair_overlap_frames: Dict[Tuple[int, int], int] = defaultdict(int)
    frame_count_errors: List[int] = []

    for f_idx in all_frames:
        gts = gt_by_frame.get(f_idx, [])
        preds = pred_by_frame.get(f_idx, [])
        frame_count_errors.append(abs(len(preds) - len(gts)))

        for gid, _ in gts:
            gt_total_frames[gid] += 1
        for pid, _ in preds:
            pred_total_frames[pid] += 1

        if not gts:
            fp_total += len(preds)
            continue
        if not preds:
            fn_total += len(gts)
            for gid, _ in gts:
                gt_was_tracked[gid] = False
            continue

        gt_boxes = np.stack([b for _, b in gts], axis=0)
        pred_boxes = np.stack([b for _, b in preds], axis=0)
        ious = _iou_matrix(gt_boxes, pred_boxes)
        cost = 1.0 - ious
        row_ind, col_ind = linear_sum_assignment(cost)

        matched_gt = set()
        matched_pred = set()
        for r, c in zip(row_ind, col_ind):
            if ious[r, c] >= iou_thr:
                gid = gts[r][0]
                pid = preds[c][0]
                matched_gt.add(r)
                matched_pred.add(c)
                tp_total += 1
                gt_matched_frames[gid] += 1
                pair_overlap_frames[(gid, pid)] += 1

                if gid in last_gt_pred_id and last_gt_pred_id[gid] != pid:
                    id_switches += 1
                if gid in gt_was_tracked and not gt_was_tracked[gid]:
                    fragmentations += 1
                last_gt_pred_id[gid] = pid
                gt_was_tracked[gid] = True

        for r, (gid, _) in enumerate(gts):
            if r not in matched_gt:
                fn_total += 1
                gt_was_tracked[gid] = False
        fp_total += len(preds) - len(matched_pred)

    # Global bipartite ID matching for IDF1
    gt_ids = sorted(gt_total_frames.keys())
    pred_ids = sorted(pred_total_frames.keys())
    idtp = 0
    if gt_ids and pred_ids:
        score_mat = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pred_ids):
                score_mat[i, j] = pair_overlap_frames.get((gid, pid), 0)
        r_ind, c_ind = linear_sum_assignment(-score_mat)
        idtp = int(sum(score_mat[r, c] for r, c in zip(r_ind, c_ind)))

    total_gt_boxes = tp_total + fn_total
    total_pred_boxes = tp_total + fp_total
    idfn = max(0, total_gt_boxes - idtp)
    idfp = max(0, total_pred_boxes - idtp)
    idf1 = (2.0 * idtp / (2.0 * idtp + idfp + idfn)) if (2 * idtp + idfp + idfn) > 0 else 0.0

    recall = tp_total / max(1, total_gt_boxes)
    precision = tp_total / max(1, total_pred_boxes)
    continuity_ratios = [
        gt_matched_frames[gid] / max(1, gt_total_frames[gid]) for gid in gt_ids
    ]

    return {
        "person_recall": round(recall, 4),
        "person_precision": round(precision, 4),
        "idf1": round(idf1, 4),
        "id_switches": int(id_switches),
        "fragmentations": int(fragmentations),
        "mean_track_continuity_ratio": round(statistics.mean(continuity_ratios), 4) if continuity_ratios else 0.0,
        "frame_count_mae": round(statistics.mean(frame_count_errors), 3) if frame_count_errors else 0.0,
        "gt_boxes": int(total_gt_boxes),
        "tp": int(tp_total),
        "fp": int(fp_total),
        "fn": int(fn_total),
    }


def evaluate_sequence(
    *,
    weights: Path,
    source: Path,
    tracker: str,
    imgsz: int,
    conf: float,
    max_frames: int,
    device: str,
    gt_mot: Optional[Path] = None,
    meta_json: Optional[Path] = None,
    save_video: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run tracker over video or image sequence and return stability + optional MOT/count metrics."""
    engine = HumanAnalyticsEngine(weights_path=weights, tracker=tracker, imgsz=imgsz, device=device)

    meta = json.loads(meta_json.read_text(encoding="utf-8")) if meta_json and meta_json.exists() else {}
    sample_cfg = {
        "tracker": tracker,
        "zones": [
            meta.get(
                "zone",
                {
                    "id": "center-zone",
                    "name": "Center Zone",
                    "color": "#facc15",
                    "points": [[0.20, 0.25], [0.80, 0.25], [0.80, 0.85], [0.20, 0.85]],
                },
            )
        ],
        "lines": [
            meta.get(
                "line",
                {
                    "id": "mid-line",
                    "name": "Mid Line",
                    "color": "#38bdf8",
                    "points": [[0.50, 0.15], [0.50, 0.90]],
                },
            )
        ],
        "services": {
            "person_detection": {"enabled": True, "conf": conf, "zones": []},
            "intrusion_detection": {
                "enabled": True,
                "conf": conf,
                "zones": ["center-zone"],
                "dwell_sec": 0.5,
            },
            "line_crossing": {"enabled": True, "conf": conf, "lines": ["mid-line"]},
        },
    }

    frames: List[np.ndarray] = []
    video_fps = 15.0
    if source.is_dir():
        img_paths = sorted([p for p in source.iterdir() if p.suffix.lower() in IMG_EXTS])[:max_frames]
        for p in img_paths:
            im = cv2.imread(str(p))
            if im is not None:
                frames.append(im)
    else:
        cap = cv2.VideoCapture(str(source))
        video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        while len(frames) < max_frames:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            frames.append(fr)
        cap.release()

    if not frames:
        raise RuntimeError(f"No readable frames from {source}")

    # Warmup GPU model once without altering tracker state
    _ = engine.model.predict(frames[0], imgsz=imgsz, conf=conf, classes=[0], device=device, verbose=False)

    writer = None
    if save_video is not None:
        save_video.parent.mkdir(parents=True, exist_ok=True)
        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (w, h))

    latencies_ms: List[float] = []
    active_counts: List[int] = []
    track_lifespans: Dict[int, int] = {}
    pred_by_frame: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    last_metrics: Dict[str, Any] = {}

    for idx, frame in enumerate(frames, start=1):
        t0 = time.perf_counter()
        annotated, metrics = engine.process_frame(frame, sample_cfg, timestamp=idx / max(1.0, video_fps))
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        active_counts.append(metrics["active_persons"])
        last_metrics = metrics
        frame_tracks: List[Tuple[int, np.ndarray]] = []
        for trk in metrics.get("tracks", []):
            tid = int(trk["track_id"])
            if tid >= 0:
                track_lifespans[tid] = track_lifespans.get(tid, 0) + 1
                frame_tracks.append((tid, np.array(trk["box"], dtype=np.float32)))
        pred_by_frame[idx] = frame_tracks
        if writer is not None:
            writer.write(annotated)

    if writer is not None:
        writer.release()

    lifespan_vals = list(track_lifespans.values())
    short_tracks = sum(1 for v in lifespan_vals if v < 3)
    report: Dict[str, Any] = {
        "source": str(source.name if source.is_file() else source),
        "weights": weights.name,
        "tracker": tracker,
        "frames_processed": len(frames),
        "device": device,
        "mean_latency_ms": round(statistics.mean(latencies_ms), 2),
        "fps": round(1000.0 / max(1e-3, statistics.mean(latencies_ms)), 1),
        "mean_active_persons": round(statistics.mean(active_counts), 2),
        "max_active_persons": max(active_counts),
        "unique_track_ids": len(track_lifespans),
        "short_tracks_under_3_frames": short_tracks,
        "mean_track_continuity_frames": round(statistics.mean(lifespan_vals), 2) if lifespan_vals else 0.0,
        "intrusion_events_total": last_metrics.get("intrusion_events_total", 0),
        "line_in": last_metrics.get("total_in", 0),
        "line_out": last_metrics.get("total_out", 0),
    }

    if gt_mot is not None and gt_mot.exists():
        gt_by_frame = _load_mot_gt(gt_mot)
        gt_sub = {f: v for f, v in gt_by_frame.items() if f <= len(frames)}
        mot_stats = compute_mot_metrics(gt_sub, pred_by_frame)
        if meta:
            in_err = abs(report["line_in"] - int(meta.get("gt_line_in", 0)))
            out_err = abs(report["line_out"] - int(meta.get("gt_line_out", 0)))
            mot_stats["gt_line_in"] = int(meta.get("gt_line_in", 0))
            mot_stats["gt_line_out"] = int(meta.get("gt_line_out", 0))
            mot_stats["line_count_error"] = in_err + out_err
        report["mot_metrics"] = mot_stats

    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    cfg = load_settings().get("tracking", {})
    p = argparse.ArgumentParser(description="Benchmark ByteTrack/BoT-SORT tracking & HUM-01 metrics")
    p.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "best.pt")
    p.add_argument("--source", type=Path, default=resolve_dataset_root() / "test" / "images")
    p.add_argument("--tracker", type=str, default=str(cfg.get("tracker", "botsort_cctv.yaml")))
    p.add_argument("--imgsz", type=int, default=int(cfg.get("imgsz", 960)))
    p.add_argument("--conf", type=float, default=float(cfg.get("conf", 0.35)))
    p.add_argument("--max-frames", type=int, default=180)
    p.add_argument("--gt-mot", type=Path, default=None)
    p.add_argument("--meta-json", type=Path, default=None)
    p.add_argument("--save-video", type=Path, default=None)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "outputs" / "tracking_report.json")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")
    if not args.source.exists():
        raise FileNotFoundError(f"Source not found: {args.source}")

    dev = resolve_device(args.device)
    report = evaluate_sequence(
        weights=args.weights,
        source=args.source,
        tracker=args.tracker,
        imgsz=args.imgsz,
        conf=args.conf,
        max_frames=args.max_frames,
        device=dev,
        gt_mot=args.gt_mot,
        meta_json=args.meta_json,
        save_video=args.save_video,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"[track-eval] Saved to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
