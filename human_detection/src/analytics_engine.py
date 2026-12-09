"""YOLO11 + BoT-SORT/ByteTrack human detection, batched tiled CCTV inference, zone intrusion, and line crossing."""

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


def detect_batched_sliced(
    model: Any,
    frame_bgr: np.ndarray,
    *,
    conf: float = 0.32,
    iou: float = 0.45,
    device: str = "0",
    slice_size: int = 640,
    slice_overlap: float = 0.25,
) -> np.ndarray:
    """Run batched full-frame + overlapping tile detection and suppress tile-seam fragments.

    Returns an (N, 6) float32 array of [x1, y1, x2, y2, conf, cls].
    """
    h, w = frame_bgr.shape[:2]
    crops: List[np.ndarray] = [frame_bgr]
    meta: List[Tuple[int, int, int, int, bool]] = [(0, 0, w, h, True)]

    if max(h, w) > slice_size:
        stride = max(64, int(round(slice_size * (1.0 - slice_overlap))))
        ys = list(range(0, max(1, h - slice_size + 1), stride))
        if ys[-1] + slice_size < h:
            ys.append(max(0, h - slice_size))
        xs = list(range(0, max(1, w - slice_size + 1), stride))
        if xs[-1] + slice_size < w:
            xs.append(max(0, w - slice_size))
        for y0 in ys:
            for x0 in xs:
                y1 = min(h, y0 + slice_size)
                x1 = min(w, x0 + slice_size)
                crops.append(frame_bgr[y0:y1, x0:x1])
                meta.append((x0, y0, x1 - x0, y1 - y0, False))

    results = model.predict(
        crops,
        imgsz=slice_size,
        conf=conf,
        iou=0.5,
        classes=[0],
        device=device,
        max_det=300,
        verbose=False,
    )

    cand_boxes: List[np.ndarray] = []
    cand_scores: List[np.ndarray] = []
    cand_is_full: List[bool] = []
    cand_edge_clipped: List[bool] = []

    for res, (ox, oy, cw, ch, is_full) in zip(results, meta):
        b = res.boxes
        if b is None or len(b) == 0:
            continue
        xyxy = b.xyxy.cpu().numpy().astype(np.float32)
        scores = b.conf.cpu().numpy().astype(np.float32)

        for box, sc in zip(xyxy, scores):
            lx1, ly1, lx2, ly2 = [float(v) for v in box]
            # Check if tile detection is clipped at an internal tile seam (not frame border)
            clipped_internal = False
            if not is_full:
                touches_left = ox > 0 and lx1 <= 4.0
                touches_top = oy > 0 and ly1 <= 4.0
                touches_right = (ox + cw) < w and lx2 >= (cw - 4.0)
                touches_bottom = (oy + ch) < h and ly2 >= (ch - 4.0)
                clipped_internal = touches_left or touches_top or touches_right or touches_bottom

            cand_boxes.append(np.array([lx1 + ox, ly1 + oy, lx2 + ox, ly2 + oy], dtype=np.float32))
            cand_scores.append(np.array([sc], dtype=np.float32))
            cand_is_full.append(is_full)
            cand_edge_clipped.append(clipped_internal)

    if not cand_boxes:
        return np.zeros((0, 6), dtype=np.float32)

    mb = np.stack(cand_boxes, axis=0)
    mc = np.concatenate(cand_scores, axis=0)

    # Drop tile-clipped fragments that sit mostly inside any full-frame or unclipped box
    keep_mask = np.ones(len(mb), dtype=bool)
    for i in range(len(mb)):
        if not cand_edge_clipped[i]:
            continue
        area_i = max(1.0, (mb[i, 2] - mb[i, 0]) * (mb[i, 3] - mb[i, 1]))
        for j in range(len(mb)):
            if i == j or cand_edge_clipped[j]:
                continue
            ix1 = max(mb[i, 0], mb[j, 0])
            iy1 = max(mb[i, 1], mb[j, 1])
            ix2 = min(mb[i, 2], mb[j, 2])
            iy2 = min(mb[i, 3], mb[j, 3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if (inter / area_i) >= 0.65:
                keep_mask[i] = False
                break

    mb = mb[keep_mask]
    mc = mc[keep_mask]
    if len(mb) == 0:
        return np.zeros((0, 6), dtype=np.float32)

    xywh = np.stack([mb[:, 0], mb[:, 1], mb[:, 2] - mb[:, 0], mb[:, 3] - mb[:, 1]], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(xywh, mc.tolist(), conf, iou)
    if len(idxs) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    flat = np.array(idxs).reshape(-1)
    return np.column_stack([mb[flat], mc[flat], np.zeros(len(flat), dtype=np.float32)]).astype(np.float32)


@dataclass
class TrackHistory:
    """Temporal state for a single tracked person ID."""

    track_id: int
    trail: Deque[Point] = field(default_factory=lambda: deque(maxlen=25))
    hits: int = 0
    last_foot: Optional[Point] = None
    last_seen_ts: float = 0.0
    zone_entered_ts: Dict[str, float] = field(default_factory=dict)
    zone_alerted_ts: Dict[str, float] = field(default_factory=dict)
    last_line_cross_ts: Dict[str, float] = field(default_factory=dict)


class HumanAnalyticsEngine:
    """Stateful per-stream YOLO11 + BoT-SORT/ByteTrack + Zone Intrusion + Line Crossing engine."""

    def __init__(
        self,
        *,
        weights_path: Path,
        tracker: str = "botsort_cctv.yaml",
        imgsz: int = 960,
        device: str = "0",
        trail_len: int = 25,
        slice_size: int = 640,
        slice_overlap: float = 0.25,
    ) -> None:
        from ultralytics import YOLO

        self.weights_path = Path(weights_path)
        self.tracker_name = tracker
        self.imgsz = imgsz
        self.device = device
        self.trail_len = trail_len
        self.slice_size = slice_size
        self.slice_overlap = slice_overlap
        self.model = YOLO(str(self.weights_path))
        self._tracker_obj = None
        self._active_tracker_name: Optional[str] = None
        self.tracks: Dict[int, TrackHistory] = {}
        self.unique_ids: Set[int] = set()
        self.line_counts: Dict[str, Dict[str, int]] = {}
        self.intrusion_total: int = 0
        self.recent_events: Deque[Dict[str, Any]] = deque(maxlen=50)
        self.frame_index: int = 0

    def reset_analytics(self) -> None:
        """Reset counters, trails, tracker state, and event history."""
        self.tracks.clear()
        self.unique_ids.clear()
        self.line_counts.clear()
        self.intrusion_total = 0
        self.recent_events.clear()
        self.frame_index = 0
        self._tracker_obj = None

    def _get_tracker(self, tracker_name: str):
        if self._tracker_obj is None or self._active_tracker_name != tracker_name:
            self._tracker_obj = build_tracker_instance(tracker_name)
            self._active_tracker_name = tracker_name
        return self._tracker_obj

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        stream_cfg: Dict[str, Any],
        *,
        timestamp: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run person detection + tracking + zone/line logic and return annotated BGR frame + telemetry."""
        from ultralytics.engine.results import Boxes

        now = timestamp if timestamp is not None else time.time()
        self.frame_index += 1
        h, w = frame_bgr.shape[:2]

        services = stream_cfg.get("services", {})
        person_cfg = services.get("person_detection", {"enabled": True, "conf": 0.5, "zones": []})
        intrusion_cfg = services.get(
            "intrusion_detection", {"enabled": True, "conf": 0.5, "zones": [], "dwell_sec": 1.0}
        )
        line_cfg = services.get("line_crossing", {"enabled": True, "conf": 0.5, "lines": []})

        zones: List[Dict[str, Any]] = stream_cfg.get("zones", [])
        lines: List[Dict[str, Any]] = stream_cfg.get("lines", [])
        zone_map = {z["id"]: z for z in zones}
        line_map = {ln["id"]: ln for ln in lines}

        active_confs = [
            float(c.get("conf", 0.5))
            for c in (person_cfg, intrusion_cfg, line_cfg)
            if c.get("enabled", False)
        ]
        if not active_confs:
            annotated = self.draw_overlay(frame_bgr, zones, lines, [], set())
            return annotated, self._build_metrics(0, 0, zones, lines)

        min_conf = max(0.05, min(active_confs))
        tracker_name = stream_cfg.get("tracker", self.tracker_name) or "botsort_cctv.yaml"
        use_sliced = bool(stream_cfg.get("sliced", max(w, h) > 1000))

        raw_dets: List[Dict[str, Any]] = []
        if use_sliced and max(w, h) > self.slice_size:
            det_arr = detect_batched_sliced(
                self.model,
                frame_bgr,
                conf=min_conf,
                iou=0.45,
                device=self.device,
                slice_size=self.slice_size,
                slice_overlap=self.slice_overlap,
            )
            tracker = self._get_tracker(tracker_name)
            boxes_obj = Boxes(torch.from_numpy(det_arr), (h, w)).cpu().numpy()
            tracked = tracker.update(boxes_obj, frame_bgr)
            for row in tracked:
                x1, y1, x2, y2, tid, score = [float(v) for v in row[:6]]
                cx_norm = max(0.0, min(1.0, ((x1 + x2) / 2.0) / max(1, w)))
                foot_y_norm = max(0.0, min(1.0, y2 / max(1, h)))
                raw_dets.append(
                    {
                        "track_id": int(tid),
                        "box": [x1, y1, x2, y2],
                        "conf": score,
                        "foot": (cx_norm, foot_y_norm),
                    }
                )
        else:
            results = self.model.track(
                frame_bgr,
                persist=True,
                tracker=resolve_tracker_config(tracker_name),
                classes=[0],
                conf=min_conf,
                iou=0.5,
                imgsz=self.imgsz,
                device=self.device,
                max_det=300,
                verbose=False,
            )
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxys = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                ids = (
                    boxes.id.int().cpu().tolist()
                    if boxes.id is not None
                    else list(range(1, len(xyxys) + 1))
                )
                for idx, (box, score, tid) in enumerate(zip(xyxys, confs, ids)):
                    x1, y1, x2, y2 = [float(v) for v in box]
                    cx_norm = max(0.0, min(1.0, ((x1 + x2) / 2.0) / max(1, w)))
                    foot_y_norm = max(0.0, min(1.0, y2 / max(1, h)))
                    raw_dets.append(
                        {
                            "track_id": int(tid) if tid is not None else -(idx + 1),
                            "box": [x1, y1, x2, y2],
                            "conf": float(score),
                            "foot": (cx_norm, foot_y_norm),
                        }
                    )

        stale_ids = [tid for tid, st in self.tracks.items() if (now - st.last_seen_ts) > 15.0]
        for tid in stale_ids:
            self.tracks.pop(tid, None)

        intruder_ids: Set[int] = set()
        visible_dets: List[Dict[str, Any]] = []

        p_enabled = bool(person_cfg.get("enabled", True))
        p_conf = float(person_cfg.get("conf", 0.5))
        p_zone_ids = [zid for zid in person_cfg.get("zones", []) if zid in zone_map]

        i_enabled = bool(intrusion_cfg.get("enabled", False))
        i_conf = float(intrusion_cfg.get("conf", 0.5))
        i_zone_ids = [zid for zid in intrusion_cfg.get("zones", []) if zid in zone_map]
        i_dwell = float(intrusion_cfg.get("dwell_sec", 0.5))

        l_enabled = bool(line_cfg.get("enabled", False))
        l_conf = float(line_cfg.get("conf", 0.5))
        l_line_ids = [lid for lid in line_cfg.get("lines", []) if lid in line_map]

        for det in raw_dets:
            tid = det["track_id"]
            conf = det["conf"]
            foot = det["foot"]

            st = self.tracks.get(tid)
            if st is None:
                st = TrackHistory(track_id=tid, trail=deque(maxlen=self.trail_len))
                self.tracks[tid] = st
            prev_foot = st.last_foot
            st.last_foot = foot
            st.last_seen_ts = now
            st.hits += 1
            st.trail.append(foot)
            confirmed = st.hits >= 2 or conf >= 0.48
            if tid >= 0 and confirmed:
                self.unique_ids.add(tid)

            if p_enabled and conf >= p_conf and confirmed:
                if not p_zone_ids or any(
                    point_in_polygon(foot, [(pt[0], pt[1]) for pt in zone_map[zid]["points"]])
                    for zid in p_zone_ids
                ):
                    visible_dets.append({**det, "trail": list(st.trail)})

            if i_enabled and conf >= i_conf and i_zone_ids and confirmed:
                for zid in i_zone_ids:
                    z = zone_map[zid]
                    if point_in_polygon(foot, [(pt[0], pt[1]) for pt in z["points"]]):
                        enter_ts = st.zone_entered_ts.setdefault(zid, now)
                        dwell = now - enter_ts
                        if dwell >= i_dwell:
                            intruder_ids.add(tid)
                            last_alert = st.zone_alerted_ts.get(zid, 0.0)
                            if (now - last_alert) >= 5.0:
                                st.zone_alerted_ts[zid] = now
                                self.intrusion_total += 1
                                self.recent_events.appendleft(
                                    {
                                        "ts": round(now, 2),
                                        "type": "intrusion",
                                        "track_id": tid,
                                        "target": z.get("name", zid),
                                        "dwell_sec": round(dwell, 1),
                                        "conf": round(conf, 2),
                                    }
                                )
                    else:
                        st.zone_entered_ts.pop(zid, None)

            if l_enabled and conf >= l_conf and prev_foot is not None and l_line_ids and confirmed:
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
                                "conf": round(conf, 2),
                            }
                        )

        annotated = self.draw_overlay(frame_bgr, zones, lines, visible_dets, intruder_ids)
        return annotated, self._build_metrics(len(visible_dets), len(intruder_ids), zones, lines, visible_dets)

    def draw_overlay(
        self,
        frame_bgr: np.ndarray,
        zones: List[Dict[str, Any]],
        lines: List[Dict[str, Any]],
        dets: List[Dict[str, Any]],
        intruder_ids: Set[int],
    ) -> np.ndarray:
        """Render zones, directional counting lines, person boxes, IDs, and trails onto BGR frame."""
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

        for det in dets:
            tid = det["track_id"]
            x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
            is_intruder = tid in intruder_ids
            box_color = (68, 68, 239) if is_intruder else (94, 230, 34)

            trail = det.get("trail", [])
            if len(trail) >= 2:
                pts_px = [(int(round(px * w)), int(round(py * h))) for px, py in trail]
                for i in range(1, len(pts_px)):
                    cv2.line(canvas, pts_px[i - 1], pts_px[i], box_color, 2)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
            tag = f"#{tid} {det['conf']:.2f}" + (" INTRUSION" if is_intruder else "")
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            top = max(0, y1 - th - 6)
            cv2.rectangle(canvas, (x1, top), (x1 + tw + 6, y1), box_color, -1)
            cv2.putText(
                canvas,
                tag,
                (x1 + 3, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (15, 15, 15),
                1,
            )

        return canvas

    def _build_metrics(
        self,
        active_persons: int,
        active_intruders: int,
        zones: List[Dict[str, Any]],
        lines: List[Dict[str, Any]],
        visible_dets: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        line_summary = {
            ln["id"]: {
                "name": ln.get("name", ln["id"]),
                **self.line_counts.get(ln["id"], {"in": 0, "out": 0}),
            }
            for ln in lines
        }
        return {
            "active_persons": active_persons,
            "active_intruders": active_intruders,
            "unique_tracks": len(self.unique_ids),
            "intrusion_events_total": self.intrusion_total,
            "total_in": sum(v["in"] for v in self.line_counts.values()),
            "total_out": sum(v["out"] for v in self.line_counts.values()),
            "line_counts": line_summary,
            "zone_count": len(zones),
            "line_count": len(lines),
            "tracks": [
                {"track_id": d["track_id"], "box": d["box"], "conf": d["conf"]}
                for d in (visible_dets or [])
            ],
            "recent_events": list(self.recent_events)[:12],
        }
