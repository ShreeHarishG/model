"""YOLO11 Two-Stage Human -> Face Shield PPE tracking, compliance zone alerts, and line crossing engine."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import torch
import yaml

from src.detector import (
    TwoStageFaceShieldDetector,
    compute_upper_body_roi,
    detect_batched_sliced,
)

Point = Tuple[float, float]


def point_in_polygon(pt: Point, polygon: Sequence[Point]) -> bool:
    """Return True if normalized point (x, y) lies inside polygon using ray casting."""
    n = len(polygon)
    if n < 3:
        return False
    px, py = pt
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _ccw(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """Check proper or boundary intersection between segments p1->p2 and q1->q2."""
    if (
        max(p1[0], p2[0]) < min(q1[0], q2[0]) - 1e-9
        or max(q1[0], q2[0]) < min(p1[0], p2[0]) - 1e-9
        or max(p1[1], p2[1]) < min(q1[1], q2[1]) - 1e-9
        or max(q1[1], q2[1]) < min(p1[1], p2[1]) - 1e-9
    ):
        return False

    d1 = _ccw(q1, q2, p1)
    d2 = _ccw(q1, q2, p2)
    d3 = _ccw(p1, p2, q1)
    d4 = _ccw(p1, p2, q2)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0) or abs(d1) < 1e-9 or abs(d2) < 1e-9) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0) or abs(d3) < 1e-9 or abs(d4) < 1e-9
    )


def classify_line_crossing(
    p_prev: Point, p_curr: Point, line_a: Point, line_b: Point
) -> Optional[str]:
    """Return 'in', 'out', or None for movement p_prev -> p_curr across directional line_a -> line_b."""
    if not segments_intersect(p_prev, p_curr, line_a, line_b):
        return None
    side_prev = _ccw(line_a, line_b, p_prev)
    side_curr = _ccw(line_a, line_b, p_curr)
    if abs(side_curr) < 1e-9 or (side_prev * side_curr >= 0 and abs(side_prev) > 1e-9):
        return None
    return "in" if side_curr < 0 else "out"


def hex_to_bgr(color_hex: str, fallback: Tuple[int, int, int] = (0, 220, 120)) -> Tuple[int, int, int]:
    """Convert '#RRGGBB' string to OpenCV BGR tuple."""
    s = color_hex.strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        return (int(s[4:6], 16), int(s[2:4], 16), int(s[0:2], 16))
    except ValueError:
        return fallback


def resolve_tracker_config(tracker_name: str) -> str:
    """Resolve custom tracker YAML under config/ when present, else pass Ultralytics built-in name."""
    raw = (tracker_name or "botsort_cctv.yaml").strip()
    local_cfg = Path(__file__).resolve().parents[1] / "config" / Path(raw).name
    if local_cfg.exists():
        return str(local_cfg)
    return raw


def build_tracker_instance(tracker_name: str):
    """Instantiate an Ultralytics BoT-SORT or ByteTrack tracker from YAML."""
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import ROOT as UL_ROOT

    cfg_path = Path(resolve_tracker_config(tracker_name))
    if not cfg_path.exists():
        cfg_path = UL_ROOT / "cfg" / "trackers" / Path(tracker_name).name
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ns = SimpleNamespace(**cfg)
    if str(cfg.get("tracker_type", "")).lower() == "bytetrack":
        return BYTETracker(ns)
    return BOTSORT(ns)


@dataclass
class PPETrackHistory:
    """Temporal state for a tracked worker or face-shield entity."""

    track_id: int
    trail: Deque[Point] = field(default_factory=lambda: deque(maxlen=25))
    hits: int = 0
    last_foot: Optional[Point] = None
    last_seen_ts: float = 0.0
    zone_entered_ts: Dict[str, float] = field(default_factory=dict)
    zone_alerted_ts: Dict[str, float] = field(default_factory=dict)
    last_line_cross_ts: Dict[str, float] = field(default_factory=dict)


class FaceShieldAnalyticsEngine:
    """Stateful per-stream Two-Stage Human -> Face Shield PPE tracker, compliance zone monitor, and line counter."""

    def __init__(
        self,
        *,
        shield_weights: Path,
        person_weights: Optional[Path] = None,
        coco_person_weights: Optional[Path] = None,
        tracker: str = "botsort_cctv.yaml",
        person_imgsz: int = 640,
        person_cctv_imgsz: int = 960,
        shield_imgsz: int = 640,
        person_conf: float = 0.30,
        device: str = "0",
        trail_len: int = 25,
    ) -> None:
        from ultralytics import YOLO

        self.shield_weights = Path(shield_weights)
        self.person_weights = Path(person_weights) if person_weights else None
        self.coco_person_weights = Path(coco_person_weights) if coco_person_weights else None
        self.tracker_name = tracker
        self.person_imgsz = person_imgsz
        self.person_cctv_imgsz = person_cctv_imgsz
        self.shield_imgsz = shield_imgsz
        self.person_conf = person_conf
        self.device = device
        self.trail_len = trail_len

        if self.person_weights is not None and self.person_weights.exists():
            self.two_stage: Optional[TwoStageFaceShieldDetector] = TwoStageFaceShieldDetector(
                person_weights=self.person_weights,
                shield_weights=self.shield_weights,
                coco_person_weights=self.coco_person_weights,
                person_imgsz=self.person_imgsz,
                shield_imgsz=self.shield_imgsz,
                person_conf=self.person_conf,
                shield_conf=0.25,
                iou=0.45,
                device=self.device,
            )
            self.shield_model = self.two_stage.shield_model
        else:
            self.two_stage = None
            self.shield_model = YOLO(str(self.shield_weights), task="detect")

        self._tracker_obj = None
        self._active_tracker_name: Optional[str] = None
        self.tracks: Dict[int, PPETrackHistory] = {}
        self.unique_ids: Set[int] = set()
        self.line_counts: Dict[str, Dict[str, int]] = {}
        self.violation_total: int = 0
        self.recent_events: Deque[Dict[str, Any]] = deque(maxlen=50)
        self.frame_index: int = 0

    def reset_analytics(self) -> None:
        """Reset counters, trails, tracker state, and violation event log."""
        self.tracks.clear()
        self.unique_ids.clear()
        self.line_counts.clear()
        self.violation_total = 0
        self.recent_events.clear()
        self.frame_index = 0
        self._tracker_obj = None

    def _get_tracker(self, tracker_name: str):
        if self._tracker_obj is None or self._active_tracker_name != tracker_name:
            self._tracker_obj = build_tracker_instance(tracker_name)
            self._active_tracker_name = tracker_name
        return self._tracker_obj

    def _detect_stage2_for_tracks(
        self,
        frame_bgr: np.ndarray,
        tracked_rows: np.ndarray,
        shield_conf: float,
    ) -> List[Dict[str, Any]]:
        """Batch-crop tracked workers' portrait-safe head ROIs and inspect with Face Shield model."""
        h, w = frame_bgr.shape[:2]
        items: List[Dict[str, Any]] = []
        rois: List[Tuple[int, int, int, int]] = []
        crops: List[np.ndarray] = []
        roi_map: List[int] = []

        for row in tracked_rows:
            x1, y1, x2, y2, tid, pconf = [float(v) for v in row[:6]]
            cx_norm = max(0.0, min(1.0, ((x1 + x2) / 2.0) / max(1, w)))
            foot_y_norm = max(0.0, min(1.0, y2 / max(1, h)))
            idx = len(items)
            roi = compute_upper_body_roi(x1, y1, x2, y2, w, h)
            items.append(
                {
                    "track_id": int(tid),
                    "box": [x1, y1, x2, y2],
                    "person_conf": pconf,
                    "conf": pconf,
                    "foot": (cx_norm, foot_y_norm),
                    "has_shield": False,
                    "shield_conf": 0.0,
                    "shield_box": None,
                }
            )
            if roi is not None:
                rx1, ry1, rx2, ry2 = roi
                rois.append(roi)
                crops.append(frame_bgr[ry1:ry2, rx1:rx2])
                roi_map.append(idx)

        if crops:
            chunk_size = 8
            for start in range(0, len(crops), chunk_size):
                batch_crops = crops[start : start + chunk_size]
                batch_rois = rois[start : start + chunk_size]
                batch_idxs = roi_map[start : start + chunk_size]
                sres = self.shield_model.predict(
                    batch_crops,
                    imgsz=self.shield_imgsz,
                    conf=shield_conf,
                    iou=0.45,
                    device=self.device,
                    verbose=False,
                )
                for res, (rx1, ry1, _, _), item_idx in zip(sres, batch_rois, batch_idxs):
                    if res.boxes is None or len(res.boxes) == 0:
                        continue
                    sb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                    ss = res.boxes.conf.cpu().numpy().astype(np.float32)
                    best_i = int(np.argmax(ss))
                    bx1, by1, bx2, by2 = [float(v) for v in sb[best_i]]
                    items[item_idx]["has_shield"] = True
                    items[item_idx]["shield_conf"] = float(ss[best_i])
                    items[item_idx]["shield_box"] = [bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1]

        return items

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        stream_cfg: Dict[str, Any],
        *,
        timestamp: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run Stage 1 tracking + Stage 2 Face Shield PPE inspection + zone compliance + line crossing."""
        from ultralytics.engine.results import Boxes

        now = timestamp if timestamp is not None else time.time()
        self.frame_index += 1
        h, w = frame_bgr.shape[:2]

        services = stream_cfg.get("services", {})
        shield_cfg = services.get("shield_detection", {"enabled": True, "conf": 0.45, "zones": []})
        comp_cfg = services.get(
            "compliance_zone", {"enabled": True, "conf": 0.45, "zones": [], "dwell_sec": 1.0}
        )
        line_cfg = services.get("line_crossing", {"enabled": True, "conf": 0.45, "lines": []})

        zones: List[Dict[str, Any]] = stream_cfg.get("zones", [])
        lines: List[Dict[str, Any]] = stream_cfg.get("lines", [])
        zone_map = {z["id"]: z for z in zones}
        line_map = {ln["id"]: ln for ln in lines}

        active_confs = [
            float(c.get("conf", 0.45))
            for c in (shield_cfg, comp_cfg, line_cfg)
            if c.get("enabled", False)
        ]
        if not active_confs:
            annotated = self.draw_overlay(frame_bgr, zones, lines, [], set(), two_stage=True)
            return annotated, self._build_metrics([], set(), zones, lines)

        s_conf = float(shield_cfg.get("conf", 0.45))
        tracker_name = stream_cfg.get("tracker", self.tracker_name) or "botsort_cctv.yaml"
        use_sliced = bool(stream_cfg.get("sliced", False))
        use_two_stage = bool(stream_cfg.get("two_stage", True)) and self.two_stage is not None

        tracker = self._get_tracker(tracker_name)
        raw_items: List[Dict[str, Any]] = []

        if use_two_stage and self.two_stage is not None:
            self.two_stage.person_imgsz = self.person_cctv_imgsz if use_sliced else self.person_imgsz
            self.two_stage.person_conf = 0.35 if use_sliced else self.person_conf
            p_dets = self.two_stage._detect_people(frame_bgr, sliced_person=use_sliced)
            if len(p_dets) > 0:
                boxes_obj = Boxes(torch.from_numpy(p_dets), (h, w)).cpu().numpy()
                tracked = tracker.update(boxes_obj, frame_bgr)
                if len(tracked) > 0:
                    raw_items = self._detect_stage2_for_tracks(frame_bgr, tracked, shield_conf=s_conf)
        else:
            if use_sliced and max(w, h) > self.shield_imgsz:
                s_dets = detect_batched_sliced(
                    self.shield_model,
                    frame_bgr,
                    imgsz=self.shield_imgsz,
                    conf=s_conf,
                    iou=0.45,
                    device=self.device,
                    slice_size=self.shield_imgsz,
                )
            else:
                res = self.shield_model.predict(
                    frame_bgr,
                    imgsz=self.shield_imgsz,
                    conf=s_conf,
                    iou=0.45,
                    device=self.device,
                    verbose=False,
                )
                b = res[0].boxes
                if b is not None and len(b) > 0:
                    s_dets = np.column_stack(
                        [
                            b.xyxy.cpu().numpy().astype(np.float32),
                            b.conf.cpu().numpy().astype(np.float32),
                            b.cls.cpu().numpy().astype(np.float32),
                        ]
                    ).astype(np.float32)
                else:
                    s_dets = np.zeros((0, 6), dtype=np.float32)

            if len(s_dets) > 0:
                boxes_obj = Boxes(torch.from_numpy(s_dets), (h, w)).cpu().numpy()
                tracked = tracker.update(boxes_obj, frame_bgr)
                for row in tracked:
                    x1, y1, x2, y2, tid, score = [float(v) for v in row[:6]]
                    cx_norm = max(0.0, min(1.0, ((x1 + x2) / 2.0) / max(1, w)))
                    cy_norm = max(0.0, min(1.0, ((y1 + y2) / 2.0) / max(1, h)))
                    raw_items.append(
                        {
                            "track_id": int(tid),
                            "box": [x1, y1, x2, y2],
                            "person_conf": score,
                            "conf": score,
                            "foot": (cx_norm, cy_norm),
                            "has_shield": True,
                            "shield_conf": score,
                            "shield_box": [x1, y1, x2, y2],
                        }
                    )

        stale_ids = [tid for tid, st in self.tracks.items() if (now - st.last_seen_ts) > 15.0]
        for tid in stale_ids:
            self.tracks.pop(tid, None)

        violator_ids: Set[int] = set()
        visible_items: List[Dict[str, Any]] = []

        s_enabled = bool(shield_cfg.get("enabled", True))
        s_zone_ids = [zid for zid in shield_cfg.get("zones", []) if zid in zone_map]

        c_enabled = bool(comp_cfg.get("enabled", False))
        c_zone_ids = [zid for zid in comp_cfg.get("zones", []) if zid in zone_map]
        c_dwell = float(comp_cfg.get("dwell_sec", 1.0))

        l_enabled = bool(line_cfg.get("enabled", False))
        l_line_ids = [lid for lid in line_cfg.get("lines", []) if lid in line_map]

        for item in raw_items:
            tid = item["track_id"]
            foot = item["foot"]
            pconf = float(item["person_conf"])

            st = self.tracks.get(tid)
            if st is None:
                st = PPETrackHistory(track_id=tid, trail=deque(maxlen=self.trail_len))
                self.tracks[tid] = st
            prev_foot = st.last_foot
            st.last_foot = foot
            st.last_seen_ts = now
            st.hits += 1
            st.trail.append(foot)
            confirmed = st.hits >= 2 or pconf >= 0.40
            if tid >= 0 and confirmed:
                self.unique_ids.add(tid)

            if s_enabled and confirmed:
                if not s_zone_ids or any(
                    point_in_polygon(foot, [(pt[0], pt[1]) for pt in zone_map[zid]["points"]])
                    for zid in s_zone_ids
                ):
                    visible_items.append({**item, "trail": list(st.trail)})

            if c_enabled and use_two_stage and confirmed:
                if c_zone_ids:
                    in_zones = [
                        zid
                        for zid in c_zone_ids
                        if point_in_polygon(foot, [(pt[0], pt[1]) for pt in zone_map[zid]["points"]])
                    ]
                else:
                    in_zones = ["__full_frame__"]

                if in_zones and not item["has_shield"]:
                    for zid in in_zones:
                        enter_ts = st.zone_entered_ts.setdefault(zid, now)
                        dwell = now - enter_ts
                        if dwell >= c_dwell:
                            violator_ids.add(tid)
                            last_alert = st.zone_alerted_ts.get(zid, 0.0)
                            if (now - last_alert) >= 5.0:
                                st.zone_alerted_ts[zid] = now
                                self.violation_total += 1
                                zname = zone_map[zid].get("name", zid) if zid in zone_map else "Frame"
                                self.recent_events.appendleft(
                                    {
                                        "ts": round(now, 2),
                                        "type": "no_shield",
                                        "track_id": tid,
                                        "target": zname,
                                        "dwell_sec": round(dwell, 1),
                                        "conf": round(pconf, 2),
                                    }
                                )
                else:
                    st.zone_entered_ts.clear()

            if l_enabled and prev_foot is not None and l_line_ids and confirmed:
                for lid in l_line_ids:
                    ln = line_map[lid]
                    pts = ln.get("points", [])
                    if len(pts) < 2:
                        continue
                    last_cross = st.last_line_cross_ts.get(lid, 0.0)
                    if (now - last_cross) < 0.75:
                        continue
                    direction = classify_line_crossing(
                        prev_foot,
                        foot,
                        (float(pts[0][0]), float(pts[0][1])),
                        (float(pts[1][0]), float(pts[1][1])),
                    )
                    if direction in ("in", "out"):
                        st.last_line_cross_ts[lid] = now
                        cnt = self.line_counts.setdefault(lid, {"in": 0, "out": 0})
                        cnt[direction] += 1
                        self.recent_events.appendleft(
                            {
                                "ts": round(now, 2),
                                "type": f"line_{direction}",
                                "track_id": tid,
                                "target": ln.get("name", lid),
                                "conf": round(pconf, 2),
                            }
                        )

        annotated = self.draw_overlay(
            frame_bgr, zones, lines, visible_items, violator_ids, two_stage=use_two_stage
        )
        return annotated, self._build_metrics(visible_items, violator_ids, zones, lines)

    def draw_overlay(
        self,
        frame_bgr: np.ndarray,
        zones: List[Dict[str, Any]],
        lines: List[Dict[str, Any]],
        items: List[Dict[str, Any]],
        violator_ids: Set[int],
        *,
        two_stage: bool = True,
    ) -> np.ndarray:
        """Render PPE zones, directional lines, worker IDs, Face Shield boxes, and violation alerts."""
        canvas = frame_bgr.copy()
        overlay = frame_bgr.copy()
        h, w = canvas.shape[:2]

        for z in zones:
            pts = z.get("points", [])
            if len(pts) < 3:
                continue
            color = hex_to_bgr(z.get("color", "#facc15"), (0, 204, 250))
            poly = np.array([[int(round(px * w)), int(round(py * h))] for px, py in pts], dtype=np.int32)
            cv2.fillPoly(overlay, [poly], color)
            cv2.polylines(canvas, [poly], isClosed=True, color=color, thickness=2)
            cv2.putText(
                canvas,
                z.get("name", "Zone"),
                (int(poly[0][0]), max(18, int(poly[0][1]) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0.0, canvas)

        for ln in lines:
            pts = ln.get("points", [])
            if len(pts) < 2:
                continue
            color = hex_to_bgr(ln.get("color", "#38bdf8"), (248, 189, 56))
            p1 = (int(round(pts[0][0] * w)), int(round(pts[0][1] * h)))
            p2 = (int(round(pts[1][0] * w)), int(round(pts[1][1] * h)))
            cv2.line(canvas, p1, p2, color, 2)

            mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            length = math.hypot(dx, dy) or 1.0
            nx, ny = dy / length, -dx / length
            tip = (int(round(mx + nx * 18)), int(round(my + ny * 18)))
            cv2.arrowedLine(canvas, (int(round(mx)), int(round(my))), tip, color, 2, tipLength=0.35)

            cnt = self.line_counts.get(ln["id"], {"in": 0, "out": 0})
            lbl = f"{ln.get('name', 'Line')}  In:{cnt['in']} Out:{cnt['out']}"
            cv2.putText(
                canvas,
                lbl,
                (p1[0], max(18, p1[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                2,
            )

        for item in items:
            tid = item["track_id"]
            is_viol = tid in violator_ids
            if two_stage:
                x1, y1, x2, y2 = [int(round(v)) for v in item["box"]]
                if is_viol:
                    w_color = (68, 68, 239)
                    w_tag = f"#{tid} NO SHIELD"
                elif item["has_shield"]:
                    w_color = (235, 190, 60)
                    w_tag = f"#{tid} Shield OK"
                else:
                    w_color = (0, 140, 255)
                    w_tag = f"#{tid} No Shield"

                trail = item.get("trail", [])
                if len(trail) >= 2:
                    pts_px = [(int(round(px * w)), int(round(py * h))) for px, py in trail]
                    for i in range(1, len(pts_px)):
                        cv2.line(canvas, pts_px[i - 1], pts_px[i], w_color, 2)

                cv2.rectangle(canvas, (x1, y1), (x2, y2), w_color, 2)
                (tw, th), _ = cv2.getTextSize(w_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                top = y1 if y1 < th + 10 else y1 - th - 6
                bot = top + th + 6
                cv2.rectangle(canvas, (x1, top), (x1 + tw + 6, bot), w_color, -1)
                cv2.putText(canvas, w_tag, (x1 + 3, bot - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1)

            sbox = item.get("shield_box")
            if item.get("has_shield") and sbox is not None:
                sx1, sy1, sx2, sy2 = [int(round(v)) for v in sbox]
                s_color = (0, 220, 120)
                cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), s_color, 2)
                s_tag = f"Face Shield {float(item['shield_conf']):.2f}"
                (tw, th), _ = cv2.getTextSize(s_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
                top = sy1 if sy1 < th + 10 else sy1 - th - 6
                bot = top + th + 6
                cv2.rectangle(canvas, (sx1, top), (sx1 + tw + 6, bot), s_color, -1)
                cv2.putText(canvas, s_tag, (sx1 + 3, bot - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 15, 15), 1)

        return canvas

    def _build_metrics(
        self,
        visible_items: List[Dict[str, Any]],
        violator_ids: Set[int],
        zones: List[Dict[str, Any]],
        lines: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        with_shield = sum(1 for item in visible_items if item.get("has_shield"))
        without_shield = len(visible_items) - with_shield
        line_summary = {
            ln["id"]: {
                "name": ln.get("name", ln["id"]),
                **self.line_counts.get(ln["id"], {"in": 0, "out": 0}),
            }
            for ln in lines
        }
        return {
            "active_workers": len(visible_items),
            "workers_with_shield": with_shield,
            "workers_without_shield": without_shield,
            "active_violations": len(violator_ids),
            "unique_tracks": len(self.unique_ids),
            "violation_events_total": self.violation_total,
            "total_in": sum(v["in"] for v in self.line_counts.values()),
            "total_out": sum(v["out"] for v in self.line_counts.values()),
            "line_counts": line_summary,
            "zone_count": len(zones),
            "line_count": len(lines),
            "recent_events": list(self.recent_events)[:12],
        }
