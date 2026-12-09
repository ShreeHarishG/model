#!/usr/bin/env python3
"""Compare accuracy before vs after full 40-epoch training and render a side-by-side analysis video."""

from __future__ import annotations

import json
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

from common import resolve_device  # noqa: E402
from src.analytics_engine import HumanAnalyticsEngine  # noqa: E402


def _add_banner(frame: np.ndarray, title: str, subtitle: str, bg_color: Tuple[int, int, int]) -> np.ndarray:
    """Prepend a crisp header banner above a video frame."""
    h, w = frame.shape[:2]
    bar_h = 54
    banner = np.full((bar_h, w, 3), bg_color, dtype=np.uint8)
    cv2.putText(banner, title, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(banner, subtitle, (14, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 240), 1)
    return np.vstack([banner, frame])


def render_side_by_side_video(
    *,
    left_label: str,
    left_weights: Path,
    right_label: str,
    right_weights: Path,
    video_sources: List[Tuple[str, Path, Optional[Path]]],
    out_video: Path,
    keyframes_dir: Path,
    tracker: str = "botsort_cctv.yaml",
    imgsz: int = 960,
    conf: float = 0.35,
    max_frames_per_clip: int = 150,
    device: str = "0",
) -> Dict[str, Any]:
    """Render side-by-side tracking & accuracy difference video across test clips."""
    out_video.parent.mkdir(parents=True, exist_ok=True)
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    target_w, target_h = 640, 360
    writer = cv2.VideoWriter(
        str(out_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        15.0,
        (target_w * 2, target_h + 54),
    )

    clip_summaries: List[Dict[str, Any]] = []
    saved_frames: List[str] = []
    frame_counter = 0

    for clip_title, vid_path, meta_path in video_sources:
        if not vid_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path and meta_path.exists() else {}
        stream_cfg = {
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

        eng_left = HumanAnalyticsEngine(
            weights_path=left_weights, tracker=tracker, imgsz=imgsz, device=device
        )
        eng_right = HumanAnalyticsEngine(
            weights_path=right_weights, tracker=tracker, imgsz=imgsz, device=device
        )

        cap = cv2.VideoCapture(str(vid_path))
        vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        idx = 0
        left_counts: List[int] = []
        right_counts: List[int] = []
        last_lm: Dict[str, Any] = {}
        last_rm: Dict[str, Any] = {}

        while idx < max_frames_per_clip:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            idx += 1
            frame_counter += 1
            ts = idx / max(1.0, vid_fps)

            ann_l, m_l = eng_left.process_frame(frame, stream_cfg, timestamp=ts)
            ann_r, m_r = eng_right.process_frame(frame, stream_cfg, timestamp=ts)
            last_lm, last_rm = m_l, m_r
            left_counts.append(m_l["active_persons"])
            right_counts.append(m_r["active_persons"])

            ann_l_rs = cv2.resize(ann_l, (target_w, target_h), interpolation=cv2.INTER_AREA)
            ann_r_rs = cv2.resize(ann_r, (target_w, target_h), interpolation=cv2.INTER_AREA)

            sub_l = (
                f"{clip_title} | Active:{m_l['active_persons']} Uniq:{m_l['unique_tracks']} "
                f"In/Out:{m_l['total_in']}/{m_l['total_out']}"
            )
            sub_r = (
                f"{clip_title} | Active:{m_r['active_persons']} Uniq:{m_r['unique_tracks']} "
                f"In/Out:{m_r['total_in']}/{m_r['total_out']}"
            )
            panel_l = _add_banner(ann_l_rs, left_label, sub_l, (35, 38, 48))
            panel_r = _add_banner(ann_r_rs, right_label, sub_r, (20, 52, 34))
            combined = np.hstack([panel_l, panel_r])
            writer.write(combined)

            if idx in (45, 110):
                kf = keyframes_dir / f"{vid_path.stem}_f{idx:03d}.jpg"
                cv2.imwrite(str(kf), combined)
                saved_frames.append(str(kf))

        cap.release()
        clip_summaries.append(
            {
                "clip": vid_path.name,
                "frames": idx,
                "left_mean_active": round(float(np.mean(left_counts)) if left_counts else 0.0, 2),
                "right_mean_active": round(float(np.mean(right_counts)) if right_counts else 0.0, 2),
                "left_unique_ids": last_lm.get("unique_tracks", 0),
                "right_unique_ids": last_rm.get("unique_tracks", 0),
                "left_in_out": [last_lm.get("total_in", 0), last_lm.get("total_out", 0)],
                "right_in_out": [last_rm.get("total_in", 0), last_rm.get("total_out", 0)],
            }
        )

    writer.release()
    return {
        "video_path": str(out_video),
        "total_frames_written": frame_counter,
        "keyframes": saved_frames,
        "clips": clip_summaries,
    }


def build_accuracy_diff_summary() -> Dict[str, Any]:
    """Assemble quantitative before-vs-after metrics across image detection & video tracking."""
    pre_dir = PROJECT_ROOT / "outputs" / "pre_full_train_baseline"
    pre_eval = json.loads((pre_dir / "eval_report.json").read_text(encoding="utf-8"))
    post_eval = json.loads((PROJECT_ROOT / "outputs" / "eval_report.json").read_text(encoding="utf-8"))
    pre_trk = json.loads((pre_dir / "hum01_tracking_benchmark.json").read_text(encoding="utf-8"))
    post_trk = json.loads((PROJECT_ROOT / "outputs" / "hum01_tracking_benchmark.json").read_text(encoding="utf-8"))
    meta = json.loads((PROJECT_ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))

    coco_det = post_eval["baseline_coco_pretrained"]
    smoke_det = pre_eval["finetuned_human_model"]
    full_det = post_eval["finetuned_human_model"]

    def _find_cfg(trk_json: Dict[str, Any], label_substr: str) -> Dict[str, Any]:
        for item in trk_json["crowded_exact_gt_benchmark"]["results"]:
            if label_substr in item["label"]:
                return item
        return {}

    smoke_bt = _find_cfg(pre_trk, "ByteTrack CCTV")
    full_bt = _find_cfg(post_trk, "ByteTrack CCTV")
    smoke_bs = _find_cfg(pre_trk, "BoT-SORT CCTV")
    full_bs = _find_cfg(post_trk, "BoT-SORT CCTV")
    coco_bt = _find_cfg(post_trk, "COCO yolo11n")

    return {
        "training_metadata": meta,
        "image_detection_test_900": {
            "coco_pretrained_yolo11n": coco_det,
            "smoke_2ep_15pct": smoke_det,
            "full_trained": full_det,
            "delta_full_vs_smoke": {
                "mAP50": round(full_det["mAP50"] - smoke_det["mAP50"], 4),
                "mAP50_95": round(full_det["mAP50_95"] - smoke_det["mAP50_95"], 4),
                "precision": round(full_det["precision"] - smoke_det["precision"], 4),
                "recall": round(full_det["recall"] - smoke_det["recall"], 4),
                "f1": round(full_det["f1"] - smoke_det["f1"], 4),
                "small_target_recall": round(
                    full_det["small_target_recall"] - smoke_det["small_target_recall"], 4
                ),
            },
            "delta_full_vs_coco": {
                "mAP50": round(full_det["mAP50"] - coco_det["mAP50"], 4),
                "mAP50_95": round(full_det["mAP50_95"] - coco_det["mAP50_95"], 4),
                "precision": round(full_det["precision"] - coco_det["precision"], 4),
                "recall": round(full_det["recall"] - coco_det["recall"], 4),
                "f1": round(full_det["f1"] - coco_det["f1"], 4),
                "small_target_recall": round(
                    full_det["small_target_recall"] - coco_det["small_target_recall"], 4
                ),
            },
        },
        "crowded_video_tracking_gt": {
            "coco_bytetrack": coco_bt,
            "smoke_bytetrack_cctv": smoke_bt,
            "full_bytetrack_cctv": full_bt,
            "smoke_botsort_cctv": smoke_bs,
            "full_botsort_cctv": full_bs,
        },
    }


def main() -> int:
    device = resolve_device("")
    pre_dir = PROJECT_ROOT / "outputs" / "pre_full_train_baseline"
    smoke_pt = pre_dir / "smoke_2ep_best.pt"
    coco_pt = PROJECT_ROOT / "models" / "pretrained" / "yolo11n.pt"
    full_pt = PROJECT_ROOT / "models" / "best.pt"

    left_weights = smoke_pt if smoke_pt.exists() else coco_pt
    left_label = "BEFORE: 2-Epoch Smoke (15%)" if smoke_pt.exists() else "BEFORE: COCO yolo11n"
    right_label = "AFTER: 10-Epoch Model (best.pt)"

    sources: List[Tuple[str, Path, Optional[Path]]] = [
        (
            "Crowded GT Seq",
            PROJECT_ROOT / "outputs" / "benchmarks" / "crowded_cctv_seq.mp4",
            PROJECT_ROOT / "outputs" / "benchmarks" / "crowded_cctv_meta.json",
        ),
        (
            "Real Pedestrian CCTV",
            Path(r"W:\Tfrenzy\zbehaviour detection\test\online_clips\normal_intel_people.mp4"),
            None,
        ),
        (
            "Multi-Person Room CCTV",
            Path(r"W:\Tfrenzy\zbehaviour detection\test\online_clips\normal_airtlab_01.mp4"),
            None,
        ),
    ]

    comp_dir = PROJECT_ROOT / "outputs" / "comparison"
    video_info = render_side_by_side_video(
        left_label=left_label,
        left_weights=left_weights,
        right_label=right_label,
        right_weights=full_pt,
        video_sources=sources,
        out_video=comp_dir / "accuracy_diff_side_by_side.mp4",
        keyframes_dir=comp_dir / "keyframes",
        device=device,
    )

    summary = build_accuracy_diff_summary()
    summary["comparison_video"] = video_info
    out_json = comp_dir / "accuracy_before_vs_after.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[compare] Saved side-by-side video -> {video_info['video_path']}")
    print(f"[compare] Saved accuracy diff JSON -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
