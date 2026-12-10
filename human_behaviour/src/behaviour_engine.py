"""Unified Human Safety & Behaviour analytics engine (HUM-01 .. HUM-05).

Modules (each independently toggleable per frame / stream):
  - HUM-01 Human Detection   : Hybrid person_cctv.pt (distant CCTV) + person_coco.pt (close-ups)
  - HUM-02 Person Tracking   : BoT-SORT / ByteTrack persistent IDs & trajectories
  - HUM-03 Fall Detection    : Pluggable slot for models/fall_best.pt (loaded automatically when added)
  - HUM-04 Man Down          : YOLO11-Pose skeleton tilt/aspect + motionless duration state machine
  - HUM-05 Mobile Phone      : Finetuned phone.pt + COCO class 67 upper-body ROI + prohibited zone dwell
  - Zone Intrusion & Lines   : Polygon/rectangle dwell alerts + directional In/Out line counters
"""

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

# COCO 17-keypoint indices
NOSE = 0
L_EAR, R_EAR = 3, 4
L_SHO, R_SHO = 5, 6
L_WRI, R_WRI = 9, 10
L_HIP, R_HIP = 11, 12
L_KNE, R_KNE = 13, 14
L_ANK, R_ANK = 15, 16

SKELETON_EDGES: Tuple[Tuple[int, int], ...] = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)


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
    """Check intersection between line segments p1->p2 and q1->q2."""
    if (
        max(p1[0], p2[0]) < min(q1[0], q2[0]) - 1e-9
        or max(q1[0], q2[0]) < min(p1[0], p2[0]) - 1e-9
        or max(p1[1], p2[1]) < min(q1[1], q2[1]) - 1e-9
        or max(q1[1], q2[1]) < min(p1[1], p2[1]) - 1e-9
    ):
        return False
    d1, d2 = _ccw(q1, q2, p1), _ccw(q1, q2, p2)
    d3, d4 = _ccw(p1, p2, q1), _ccw(p1, p2, q2)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0) or abs(d1) < 1e-9 or abs(d2) < 1e-9) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0) or abs(d3) < 1e-9 or abs(d4) < 1e-9
    )


def classify_line_crossing(
    p_prev: Point, p_curr: Point, line_a: Point, line_b: Point
) -> Optional[str]:
    """Return 'in', 'out', or None for movement across directional line_a -> line_b."""
    if not segments_intersect(p_prev, p_curr, line_a, line_b):
        return None
    side_prev = _ccw(line_a, line_b, p_prev)
    side_curr = _ccw(line_a, line_b, p_curr)
    if abs(side_curr) < 1e-9 or (side_prev * side_curr >= 0 and abs(side_prev) > 1e-9):
        return None
    return "in" if side_curr < 0 else "out"


def hex_to_bgr(color_hex: str, fallback: Tuple[int, int, int] = (0, 220, 120)) -> Tuple[int, int, int]:
    s = color_hex.strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        return (int(s[4:6], 16), int(s[2:4], 16), int(s[0:2], 16))
    except ValueError:
        return fallback


def resolve_tracker_config(tracker_name: str) -> str:
    raw = (tracker_name or "botsort_cctv.yaml").strip()
    local_cfg = Path(__file__).resolve().parents[1] / "config" / Path(raw).name
    if local_cfg.exists():
        return str(local_cfg)
    return raw


def build_tracker_instance(tracker_name: str):
    """Instantiate Ultralytics BoT-SORT or ByteTrack tracker from config YAML."""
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
    classes: Optional[List[int]] = None,
) -> np.ndarray:
    """Batched full-frame + overlapping tile detection with seam-fragment suppression."""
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

    pred_kwargs: Dict[str, Any] = {
        "imgsz": slice_size,
        "conf": conf,
        "iou": 0.5,
        "device": device,
        "max_det": 300,
        "verbose": False,
    }
    if classes is not None:
        pred_kwargs["classes"] = classes
    results = model.predict(crops, **pred_kwargs)

    cand_boxes: List[np.ndarray] = []
    cand_scores: List[float] = []
    cand_clipped: List[bool] = []
    for res, (ox, oy, cw, ch, is_full) in zip(results, meta):
        b = res.boxes
        if b is None or len(b) == 0:
            continue
        for box, sc in zip(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32)):
            lx1, ly1, lx2, ly2 = [float(v) for v in box]
            clipped = False
            if not is_full:
                clipped = (
                    (ox > 0 and lx1 <= 4.0)
                    or (oy > 0 and ly1 <= 4.0)
                    or ((ox + cw) < w and lx2 >= cw - 4.0)
                    or ((oy + ch) < h and ly2 >= ch - 4.0)
                )
            cand_boxes.append(np.array([lx1 + ox, ly1 + oy, lx2 + ox, ly2 + oy], dtype=np.float32))
            cand_scores.append(float(sc))
            cand_clipped.append(clipped)

    if not cand_boxes:
        return np.zeros((0, 6), dtype=np.float32)

    mb = np.stack(cand_boxes, axis=0)
    mc = np.array(cand_scores, dtype=np.float32)
    keep_mask = np.ones(len(mb), dtype=bool)
    for i in range(len(mb)):
        if not cand_clipped[i]:
            continue
        area_i = max(1.0, (mb[i, 2] - mb[i, 0]) * (mb[i, 3] - mb[i, 1]))
        for j in range(len(mb)):
            if i == j or cand_clipped[j]:
                continue
            ix1, iy1 = max(mb[i, 0], mb[j, 0]), max(mb[i, 1], mb[j, 1])
            ix2, iy2 = min(mb[i, 2], mb[j, 2]), min(mb[i, 3], mb[j, 3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if (inter / area_i) >= 0.65:
                keep_mask[i] = False
                break

    mb, mc = mb[keep_mask], mc[keep_mask]
    if len(mb) == 0:
        return np.zeros((0, 6), dtype=np.float32)

    xywh = np.stack([mb[:, 0], mb[:, 1], mb[:, 2] - mb[:, 0], mb[:, 3] - mb[:, 1]], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(xywh, mc.tolist(), conf, iou)
    if len(idxs) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    flat = np.array(idxs).reshape(-1)
    return np.column_stack([mb[flat], mc[flat], np.zeros(len(flat), dtype=np.float32)]).astype(np.float32)


def _midpoint(a: np.ndarray, b: np.ndarray, min_conf: float = 0.20) -> Optional[np.ndarray]:
    if float(a[2]) >= min_conf and float(b[2]) >= min_conf:
        return 0.5 * (a[:2] + b[:2])
    return None


def _angle_from_vertical(vec: np.ndarray) -> float:
    vx, vy = float(vec[0]), float(vec[1])
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        return 0.0
    cos_theta = max(-1.0, min(1.0, -vy / norm))
    return float(math.degrees(math.acos(cos_theta)))


def _lower_body_visible(k: np.ndarray, min_conf: float = 0.20) -> bool:
    pts = [k[L_HIP], k[R_HIP], k[L_KNE], k[R_KNE], k[L_ANK], k[R_ANK]]
    return sum(1 for p in pts if float(p[2]) >= min_conf) >= 2


def _torso_anchors(k: np.ndarray, box: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, bool]:
    x1, y1, x2, y2 = [float(v) for v in box]
    bh = max(y2 - y1, 1.0)
    sho = _midpoint(k[L_SHO], k[R_SHO])
    if sho is None:
        if float(k[L_SHO][2]) >= 0.15:
            sho = k[L_SHO][:2].copy()
        elif float(k[R_SHO][2]) >= 0.15:
            sho = k[R_SHO][:2].copy()
        else:
            sho = np.array([(x1 + x2) * 0.5, y1 + 0.22 * bh], dtype=np.float64)
    hips_real = float(k[L_HIP][2]) >= 0.20 or float(k[R_HIP][2]) >= 0.20
    hip = _midpoint(k[L_HIP], k[R_HIP])
    if hip is None:
        if float(k[L_HIP][2]) >= 0.15:
            hip = k[L_HIP][:2].copy()
        elif float(k[R_HIP][2]) >= 0.15:
            hip = k[R_HIP][:2].copy()
        else:
            hip = np.array([(x1 + x2) * 0.5, y2 - 0.12 * bh], dtype=np.float64)
    return sho, hip, hips_real


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, aa + ba - inter)


@dataclass
class PersonBehaviourHistory:
    """Temporal state per tracked worker across HUM-02, HUM-04, and HUM-05."""

    track_id: int
    trail: Deque[Point] = field(default_factory=lambda: deque(maxlen=25))
    hits: int = 0
    last_foot: Optional[Point] = None
    last_seen_ts: float = -1e9
    prev_center: Optional[Tuple[float, float]] = None
    prev_center_ts: float = -1e9
    vel_px: Tuple[float, float] = (0.0, 0.0)
    zone_entered_ts: Dict[str, float] = field(default_factory=dict)
    zone_alerted_ts: Dict[str, float] = field(default_factory=dict)
    last_line_cross_ts: Dict[str, float] = field(default_factory=dict)
    # HUM-04 Man Down history: (ts, ground_xy, is_downed_pose)
    pose_samples: Deque[Tuple[float, np.ndarray, bool]] = field(default_factory=lambda: deque(maxlen=150))
    man_down_since_ts: Optional[float] = None
    man_down_alerted_ts: float = -1e9
    # HUM-05 Mobile Phone history
    phone_first_ts: Optional[float] = None
    phone_last_seen_ts: float = -1e9
    phone_alerted_ts: float = -1e9


class HumanBehaviourEngine:
    """Unified HUM-01..05 analytics engine with independent per-feature switches."""

    def __init__(
        self,
        *,
        models_dir: Path,
        cfg: Optional[Dict[str, Any]] = None,
        tracker: str = "botsort_cctv.yaml",
        device: str = "0",
    ) -> None:
        from ultralytics import YOLO

        self.models_dir = Path(models_dir)
        self.cfg = cfg or {}
        inf = self.cfg.get("inference", {})

        self.person_cctv_path = self.models_dir / "person_cctv.pt"
        self.person_coco_path = self.models_dir / "person_coco.pt"
        self.pose_path = self.models_dir / "pose.pt"
        self.phone_path = self.models_dir / "phone.pt"
        self.fall_hf_dir = self.models_dir / "fall_down"
        self.fall_path = self.models_dir / "fall_best.pt"

        if not self.person_cctv_path.exists() and not self.person_coco_path.exists():
            raise FileNotFoundError(f"Missing person weights under {self.models_dir}")

        self.device = device
        self.tracker_name = tracker
        self.person_imgsz = int(inf.get("person_imgsz", 640))
        self.coco_imgsz = int(inf.get("coco_imgsz", 480))
        self.person_cctv_imgsz = int(inf.get("person_cctv_imgsz", 960))
        self.pose_imgsz = int(inf.get("pose_imgsz", 640))
        self.phone_imgsz = int(inf.get("phone_imgsz", 416))
        self.fall_imgsz = int(inf.get("fall_imgsz", 640))
        self.slice_size = int(inf.get("slice_size", 640))
        self.slice_overlap = float(inf.get("slice_overlap", 0.25))
        self.trail_len = int(inf.get("trail_len", 25))

        self.person_cctv_model = YOLO(str(self.person_cctv_path), task="detect") if self.person_cctv_path.exists() else None
        self.person_coco_model = YOLO(str(self.person_coco_path), task="detect") if self.person_coco_path.exists() else None
        self._pose_model: Optional[Any] = None
        self._phone_model: Optional[Any] = None
        self._fall_model: Optional[Any] = None
        self._fall_hf_proc: Optional[Any] = None
        self._fall_hf_model: Optional[Any] = None
        self._last_fall_alert_ts: float = -1e9

        self._tracker_obj = None
        self._active_tracker_name: Optional[str] = None
        self.tracks: Dict[int, PersonBehaviourHistory] = {}
        self.unique_ids: Set[int] = set()
        self.line_counts: Dict[str, Dict[str, int]] = {}
        self.intrusion_total: int = 0
        self.man_down_total: int = 0
        self.phone_total: int = 0
        self.fall_total: int = 0
        self._fall_recent: Deque[Tuple[float, List[List[float]]]] = deque(maxlen=20)
        self._cached_raw_falls: List[Dict[str, Any]] = []
        self._cached_phone_hits: Dict[int, Tuple[List[float], float]] = {}
        self._live_overlay: Optional[Dict[str, Any]] = None
        self.recent_events: Deque[Dict[str, Any]] = deque(maxlen=50)
        self.frame_index: int = 0

    def fall_model_name(self) -> Optional[str]:
        if (self.fall_hf_dir / "model.safetensors").exists() and (self.fall_hf_dir / "config.json").exists():
            return "fall_down"
        if self.fall_path.exists():
            return "fall_best.pt"
        return None

    def fall_model_ready(self) -> bool:
        return self.fall_model_name() is not None

    def _get_pose_model(self) -> Optional[Any]:
        if self._pose_model is None and self.pose_path.exists():
            from ultralytics import YOLO

            self._pose_model = YOLO(str(self.pose_path), task="pose")
        return self._pose_model

    def _get_phone_model(self) -> Optional[Any]:
        if self._phone_model is None and self.phone_path.exists():
            from ultralytics import YOLO

            self._phone_model = YOLO(str(self.phone_path), task="detect")
        return self._phone_model

    def _get_fall_model(self) -> Optional[Any]:
        if self._fall_hf_model is None and (self.fall_hf_dir / "model.safetensors").exists() and (self.fall_hf_dir / "config.json").exists():
            from transformers import AutoImageProcessor, AutoModelForObjectDetection

            torch_dev = f"cuda:{self.device}" if str(self.device).isdigit() and torch.cuda.is_available() else "cpu"
            self._fall_hf_proc = AutoImageProcessor.from_pretrained(str(self.fall_hf_dir))
            self._fall_hf_model = AutoModelForObjectDetection.from_pretrained(str(self.fall_hf_dir)).to(torch_dev).eval()
        if self._fall_hf_model is not None:
            return ("hf", self._fall_hf_proc, self._fall_hf_model)
        if self._fall_model is None and self.fall_path.exists():
            from ultralytics import YOLO

            self._fall_model = YOLO(str(self.fall_path), task="detect")
        return ("yolo", self._fall_model) if self._fall_model is not None else None

    def _detect_falls(self, frame_bgr: np.ndarray, *, conf: float) -> List[Dict[str, Any]]:
        """HUM-03: Detect fallen people via models/fall_down (D-FINE SafeTensors) or models/fall_best.pt."""
        bundle = self._get_fall_model()
        if bundle is None:
            return []
        h, w = frame_bgr.shape[:2]
        out: List[Dict[str, Any]] = []
        if bundle[0] == "hf":
            from PIL import Image

            _, proc, model = bundle
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            dev = next(model.parameters()).device
            inputs = proc(images=pil, return_tensors="pt").to(dev)
            with torch.no_grad():
                pred = model(**inputs)
            res = proc.post_process_object_detection(pred, threshold=conf, target_sizes=[(h, w)])[0]
            id2label = getattr(model.config, "id2label", {}) or {}
            for sc, lb, bx in zip(res["scores"], res["labels"], res["boxes"]):
                lbl = str(id2label.get(int(lb), f"cls_{int(lb)}"))
                low = lbl.lower()
                if low == "person" or "normal" in low or "stand" in low:
                    continue
                bx_list = [float(v) for v in bx.tolist()]
                bw = max(1.0, bx_list[2] - bx_list[0])
                bh = max(1.0, bx_list[3] - bx_list[1])
                # Skip upright pedestrians partially clipped at the bottom camera edge
                if bx_list[3] >= 0.96 * h and (bw / bh) < 1.05 and float(sc) < 0.85:
                    continue
                out.append({"box": bx_list, "conf": float(sc), "label": lbl})
            return out

        _, fall_yolo = bundle
        fres = fall_yolo.predict(frame_bgr, imgsz=self.fall_imgsz, conf=conf, device=self.device, verbose=False)
        fb = fres[0].boxes
        if fb is not None and len(fb) > 0:
            names = fall_yolo.names or {}
            for bxy, bc, bcls in zip(fb.xyxy.cpu().numpy(), fb.conf.cpu().numpy(), fb.cls.cpu().numpy()):
                lbl = str(names.get(int(bcls), f"cls_{int(bcls)}"))
                low = lbl.lower()
                if low == "person" or "normal" in low or "stand" in low:
                    continue
                bx_list = [float(v) for v in bxy]
                bw = max(1.0, bx_list[2] - bx_list[0])
                bh = max(1.0, bx_list[3] - bx_list[1])
                if bx_list[3] >= 0.96 * h and (bw / bh) < 1.05 and float(bc) < 0.85:
                    continue
                out.append({"box": bx_list, "conf": float(bc), "label": lbl})
        return out

    def _filter_persistent_falls(
        self, raw_falls: List[Dict[str, Any]], now: float
    ) -> List[Dict[str, Any]]:
        """Require repeated detections across frames to reject single-frame industrial false falls."""
        self._fall_recent.append((now, [c["box"] for c in raw_falls]))
        if not raw_falls:
            return []
        window = [boxes for ts, boxes in self._fall_recent if (now - ts) <= 1.2]
        confirmed: List[Dict[str, Any]] = []
        for cand in raw_falls:
            bx = cand["box"]
            if self.frame_index <= 2 and float(cand["conf"]) >= 0.85:
                confirmed.append(cand)
                continue
            hits = sum(
                1
                for frame_boxes in window
                if any(_box_iou(bx, ob) >= 0.25 for ob in frame_boxes)
            )
            if hits >= 3:
                confirmed.append(cand)
        return confirmed

    def clear_live_overlay(self) -> None:
        self._live_overlay = None
        self._fall_recent.clear()
        self._cached_raw_falls = []
        self._cached_phone_hits.clear()

    def reset_analytics(self) -> None:
        self.tracks.clear()
        self.unique_ids.clear()
        self.line_counts.clear()
        self.intrusion_total = 0
        self.man_down_total = 0
        self.phone_total = 0
        self.fall_total = 0
        self._fall_recent.clear()
        self._cached_raw_falls = []
        self._cached_phone_hits.clear()
        self._live_overlay = None
        self._last_fall_alert_ts = -1e9
        self.recent_events.clear()
        self.frame_index = 0
        self._tracker_obj = None

    def _get_tracker(self, tracker_name: str):
        if self._tracker_obj is None or self._active_tracker_name != tracker_name:
            self._tracker_obj = build_tracker_instance(tracker_name)
            self._active_tracker_name = tracker_name
        return self._tracker_obj

    def _detect_people_hybrid(
        self, frame_bgr: np.ndarray, *, conf: float, sliced: bool
    ) -> np.ndarray:
        """HUM-01 Hybrid detection: person_cctv.pt (distant/CCTV) + person_coco.pt (close-ups)."""
        batches: List[np.ndarray] = []
        src_tags: List[np.ndarray] = []
        if self.person_cctv_model is not None:
            if sliced:
                hd = detect_batched_sliced(
                    self.person_cctv_model,
                    frame_bgr,
                    conf=conf,
                    iou=0.45,
                    device=self.device,
                    slice_size=self.slice_size,
                    slice_overlap=self.slice_overlap,
                    classes=[0],
                )
                if len(hd) > 0:
                    batches.append(hd)
                    src_tags.append(np.zeros(len(hd), dtype=np.int32))
            else:
                res = self.person_cctv_model.predict(
                    frame_bgr,
                    imgsz=self.person_cctv_imgsz,
                    conf=conf,
                    iou=0.45,
                    classes=[0],
                    max_det=300,
                    device=self.device,
                    verbose=False,
                )
                b = res[0].boxes
                if b is not None and len(b) > 0:
                    arr = np.column_stack([
                        b.xyxy.cpu().numpy().astype(np.float32),
                        b.conf.cpu().numpy().astype(np.float32),
                        b.cls.cpu().numpy().astype(np.float32),
                    ])
                    batches.append(arr)
                    src_tags.append(np.zeros(len(arr), dtype=np.int32))

        h_frame, _w_frame = frame_bgr.shape[:2]
        coco_confirm_boxes: List[List[float]] = []
        if self.person_coco_model is not None:
            coco_floor = 0.30
            coco_out_thr = max(conf, 0.35)
            cres = self.person_coco_model.predict(
                frame_bgr,
                imgsz=self.coco_imgsz,
                conf=coco_floor,
                iou=0.45,
                classes=[0],
                device=self.device,
                verbose=False,
            )
            cb = cres[0].boxes
            if cb is not None and len(cb) > 0:
                xyxy_all = cb.xyxy.cpu().numpy().astype(np.float32)
                conf_all = cb.conf.cpu().numpy().astype(np.float32)
                cls_all = cb.cls.cpu().numpy().astype(np.float32)
                coco_confirm_boxes = xyxy_all.tolist()
                keep_coco = conf_all >= coco_out_thr
                if np.any(keep_coco):
                    arr = np.column_stack([xyxy_all[keep_coco], conf_all[keep_coco], cls_all[keep_coco]])
                    batches.append(arr)
                    src_tags.append(np.ones(len(arr), dtype=np.int32))

        if not batches:
            return np.zeros((0, 6), dtype=np.float32)

        merged = np.concatenate(batches, axis=0)
        merged_src = np.concatenate(src_tags, axis=0)
        xywh = np.stack(
            [merged[:, 0], merged[:, 1], merged[:, 2] - merged[:, 0], merged[:, 3] - merged[:, 1]],
            axis=1,
        ).tolist()
        keep = cv2.dnn.NMSBoxes(xywh, merged[:, 4].tolist(), min(0.20, conf), 0.45)
        if len(keep) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        flat_keep = np.array(keep).reshape(-1)
        kept = merged[flat_keep].astype(np.float32)
        kept_src = merged_src[flat_keep]

        # Only suppress same-scale duplicates across cctv vs coco models (never drop small distant workers)
        areas = np.maximum(1.0, (kept[:, 2] - kept[:, 0]) * (kept[:, 3] - kept[:, 1]))
        final_rows = []
        for i in range(len(kept)):
            bi = kept[i]
            bw_i = max(1.0, float(bi[2] - bi[0]))
            bh_i = max(1.0, float(bi[3] - bi[1]))
            # Filter static vertical foreground structures (guardrails/posts) unconfirmed by COCO
            if (
                coco_confirm_boxes is not None
                and self.person_coco_model is not None
                and int(kept_src[i]) == 0
                and (bh_i / max(1, h_frame)) >= 0.135
                and (bw_i / bh_i) < 0.85
                and float(bi[4]) < 0.68
            ):
                if not any(_box_iou(bi[:4], cb) >= 0.25 for cb in coco_confirm_boxes):
                    continue
            dup = False
            for j in range(len(kept)):
                if i == j or kept_src[i] == kept_src[j] or kept[j, 4] < kept[i, 4]:
                    continue
                bj = kept[j]
                ix1, iy1 = max(bi[0], bj[0]), max(bi[1], bj[1])
                ix2, iy2 = min(bi[2], bj[2]), min(bi[3], bj[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                small_a = min(float(areas[i]), float(areas[j]))
                large_a = max(float(areas[i]), float(areas[j]))
                if (small_a / large_a) >= 0.35 and (inter / small_a) >= 0.75:
                    dup = True
                    break
            if not dup:
                final_rows.append(i)
        return kept[final_rows]

    def _run_pose_for_people(
        self, frame_bgr: np.ndarray, people_boxes: List[List[float]], *, sliced: bool
    ) -> List[Optional[np.ndarray]]:
        """Run yolo11n-pose.pt and match 17 keypoints to each tracked person box."""
        pose_model = self._get_pose_model()
        out_kpts: List[Optional[np.ndarray]] = [None] * len(people_boxes)
        if pose_model is None or not people_boxes:
            return out_kpts

        h, w = frame_bgr.shape[:2]
        if sliced:
            # Batch-crop padded person boxes so distant CCTV workers get crisp keypoints
            crops, offs = [], []
            for px1, py1, px2, py2 in people_boxes:
                pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
                cx1 = max(0, int(round(px1 - 0.15 * pw)))
                cy1 = max(0, int(round(py1 - 0.10 * ph)))
                cx2 = min(w, int(round(px2 + 0.15 * pw)))
                cy2 = min(h, int(round(py2 + 0.10 * ph)))
                crops.append(frame_bgr[cy1:cy2, cx1:cx2])
                offs.append((cx1, cy1))
            pres = pose_model.predict(crops, imgsz=320, conf=0.20, device=self.device, verbose=False)
            for idx, (res, (ox, oy)) in enumerate(zip(pres, offs)):
                if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
                    continue
                kxy = res.keypoints.xy.cpu().numpy()[0]
                kcf = (
                    res.keypoints.conf.cpu().numpy()[0]
                    if res.keypoints.conf is not None
                    else np.ones(17, dtype=np.float32)
                )
                kpts = np.concatenate([kxy, kcf[:, None]], axis=1)
                kpts[:, 0] += float(ox)
                kpts[:, 1] += float(oy)
                out_kpts[idx] = kpts
            return out_kpts

        pres = pose_model.predict(frame_bgr, imgsz=self.pose_imgsz, conf=0.22, classes=[0], device=self.device, verbose=False)
        r0 = pres[0]
        if r0.boxes is None or r0.keypoints is None or len(r0.boxes) == 0:
            return out_kpts
        p_boxes = r0.boxes.xyxy.cpu().numpy()
        kxy_all = r0.keypoints.xy.cpu().numpy()
        kcf_all = (
            r0.keypoints.conf.cpu().numpy()
            if r0.keypoints.conf is not None
            else np.ones((len(p_boxes), 17), dtype=np.float32)
        )
        for i, target_box in enumerate(people_boxes):
            best_score = 0.0
            best_j = -1
            for j, pb in enumerate(p_boxes):
                iou = _box_iou(target_box, pb)
                pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                inside = target_box[0] <= pcx <= target_box[2] and target_box[1] <= pcy <= target_box[3]
                score = iou + (0.25 if inside else 0.0)
                if score > best_score and (iou >= 0.20 or inside):
                    best_score = score
                    best_j = j
            if best_j >= 0:
                out_kpts[i] = np.concatenate([kxy_all[best_j], kcf_all[best_j][:, None]], axis=1)
        return out_kpts

    def _detect_phones_for_people(
        self, frame_bgr: np.ndarray, people_boxes: List[List[float]], *, phone_conf: float
    ) -> List[Optional[Tuple[List[float], float]]]:
        """HUM-05: Run finetuned phone.pt + COCO class 67 on upper-body ROIs of tracked people."""
        out: List[Optional[Tuple[List[float], float]]] = [None] * len(people_boxes)
        phone_model = self._get_phone_model()
        if (phone_model is None and self.person_coco_model is None) or not people_boxes:
            return out

        h, w = frame_bgr.shape[:2]
        crops, offs, indices = [], [], []
        pad = float(self.cfg.get("mobile_phone", {}).get("roi_padding", 0.15))
        for i, (px1, py1, px2, py2) in enumerate(people_boxes):
            pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
            rx1 = max(0, int(round(px1 - pad * pw)))
            rx2 = min(w, int(round(px2 + pad * pw)))
            ry1 = max(0, int(round(py1 - 0.06 * ph)))
            ry2 = min(h, int(round(py1 + 0.72 * ph)))
            if (rx2 - rx1) >= 20 and (ry2 - ry1) >= 20:
                crops.append(frame_bgr[ry1:ry2, rx1:rx2])
                offs.append((rx1, ry1))
                indices.append(i)

        if not crops:
            return out

        best_boxes: List[Optional[List[float]]] = [None] * len(people_boxes)
        best_confs: List[float] = [0.0] * len(people_boxes)

        if phone_model is not None:
            pres = phone_model.predict(crops, imgsz=self.phone_imgsz, conf=phone_conf, classes=[0], device=self.device, verbose=False)
            for idx_p, (res, (ox, oy)) in zip(indices, zip(pres, offs)):
                if res.boxes is not None and len(res.boxes) > 0:
                    confs = res.boxes.conf.cpu().numpy()
                    bi = int(np.argmax(confs))
                    c = float(confs[bi])
                    if c > best_confs[idx_p]:
                        b = res.boxes.xyxy.cpu().numpy()[bi]
                        best_confs[idx_p] = c
                        best_boxes[idx_p] = [float(b[0] + ox), float(b[1] + oy), float(b[2] + ox), float(b[3] + oy)]

        if self.person_coco_model is not None:
            miss = [(idx_p, crops[k], offs[k]) for k, idx_p in enumerate(indices) if best_boxes[idx_p] is None]
            if miss:
                coco_thr = max(0.22, phone_conf - 0.06)
                cres = self.person_coco_model.predict(
                    [c for _, c, _ in miss],
                    imgsz=self.phone_imgsz,
                    conf=coco_thr,
                    classes=[67],
                    device=self.device,
                    verbose=False,
                )
                for (idx_p, _, (ox, oy)), res in zip(miss, cres):
                    if res.boxes is not None and len(res.boxes) > 0:
                        confs = res.boxes.conf.cpu().numpy()
                        bi = int(np.argmax(confs))
                        c = float(confs[bi])
                        if c > best_confs[idx_p]:
                            b = res.boxes.xyxy.cpu().numpy()[bi]
                            best_confs[idx_p] = c
                            best_boxes[idx_p] = [float(b[0] + ox), float(b[1] + oy), float(b[2] + ox), float(b[3] + oy)]

        for idx_p in indices:
            if best_boxes[idx_p] is not None:
                out[idx_p] = (best_boxes[idx_p], best_confs[idx_p])  # type: ignore[arg-type]
        return out

    def _evaluate_man_down(
        self,
        st: PersonBehaviourHistory,
        box: List[float],
        kpts: Optional[np.ndarray],
        now: float,
        dwell_sec: float,
    ) -> Tuple[bool, float]:
        """HUM-04: Return (is_man_down, motionless_duration_sec)."""
        md_cfg = self.cfg.get("man_down", {})
        tilt_thr = float(md_cfg.get("torso_tilt_deg", 58.0))
        aspect_thr = float(md_cfg.get("aspect_ratio", 1.12))
        still_thr = float(md_cfg.get("immobility_max_speed_px", 18.0))

        bx1, by1, bx2, by2 = box
        bw, bh = max(bx2 - bx1, 1.0), max(by2 - by1, 1.0)
        aspect = bw / bh

        center = np.array([(bx1 + bx2) * 0.5, (by1 + by2) * 0.5], dtype=np.float64)
        if kpts is not None:
            sho, hip, hips_real = _torso_anchors(kpts, box)
            lower_ok = _lower_body_visible(kpts, min_conf=0.20)
            tilt = _angle_from_vertical(sho - hip) if hips_real else 0.0
            downed_pose = lower_ok and (
                (aspect >= aspect_thr) or (hips_real and tilt >= tilt_thr and aspect >= 0.90)
            )
        else:
            downed_pose = aspect >= max(1.25, aspect_thr)

        st.pose_samples.append((now, center, downed_pose))
        if not downed_pose:
            st.man_down_since_ts = None
            return False, 0.0

        recent = [s for s in st.pose_samples if (now - s[0]) <= 0.85]
        if len(recent) < 2 or (recent[-1][0] - recent[0][0]) < 0.35:
            return False, 0.0

        dt_win = max(recent[-1][0] - recent[0][0], 1e-3)
        net_speed = float(np.linalg.norm(recent[-1][1] - recent[0][1]) / dt_win)
        down_ratio = sum(1 for _, _, d in recent if d) / len(recent)

        if down_ratio >= 0.60 and net_speed <= still_thr:
            if st.man_down_since_ts is None:
                st.man_down_since_ts = now
            dur = now - st.man_down_since_ts
            return (dur >= dwell_sec), dur
        st.man_down_since_ts = None
        return False, 0.0

    @staticmethod
    def _associate_phone_with_pose(
        box: List[float],
        phone_box: List[float],
        phone_conf: float,
        kpts: Optional[np.ndarray],
        is_downed: bool,
    ) -> bool:
        """Associate detected phone to tracked worker using pose geometry or strong upper-body overlap."""
        if is_downed:
            return False
        pcx, pcy = 0.5 * (phone_box[0] + phone_box[2]), 0.5 * (phone_box[1] + phone_box[3])
        bx1, by1, bx2, by2 = box
        in_person = bx1 <= pcx <= bx2 and by1 <= pcy <= (by1 + 0.78 * (by2 - by1))
        if not in_person:
            return False
        if kpts is None:
            return True

        bw = max(1.0, bx2 - bx1)
        l_sho, r_sho = kpts[L_SHO], kpts[R_SHO]
        sho_w = float(np.linalg.norm(l_sho[:2] - r_sho[:2])) if (float(l_sho[2]) >= 0.15 and float(r_sho[2]) >= 0.15) else 0.35 * bw
        sho_w = max(sho_w, 20.0)

        for hp in (kpts[NOSE], kpts[L_EAR], kpts[R_EAR], kpts[L_WRI], kpts[R_WRI]):
            if float(hp[2]) >= 0.12 and float(np.linalg.norm(hp[:2] - np.array([pcx, pcy]))) <= 0.95 * sho_w:
                return True
        return phone_conf >= 0.36

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        stream_cfg: Dict[str, Any],
        *,
        timestamp: Optional[float] = None,
        fast_stride: bool = False,
        render: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Execute only the enabled HUM-01..05 features and return (annotated_bgr, telemetry)."""
        from ultralytics.engine.results import Boxes

        now = timestamp if timestamp is not None else time.time()
        self.frame_index += 1
        h, w = frame_bgr.shape[:2]

        svc = stream_cfg.get("services", {})
        hum_cfg = svc.get("human_detection", {"enabled": True, "conf": 0.35, "zones": []})
        trk_cfg = svc.get("tracking", {"enabled": True})
        intr_cfg = svc.get("zone_intrusion", {"enabled": False, "conf": 0.35, "zones": [], "dwell_sec": 1.0})
        line_cfg = svc.get("line_crossing", {"enabled": False, "conf": 0.35, "lines": []})
        md_cfg = svc.get("man_down", {"enabled": True, "dwell_sec": 2.0})
        ph_cfg = svc.get("mobile_phone", {"enabled": True, "conf": 0.32, "zones": [], "dwell_sec": 1.5})
        fall_cfg = svc.get("fall_detection", {"enabled": False, "conf": 0.68})

        zones: List[Dict[str, Any]] = stream_cfg.get("zones", [])
        lines: List[Dict[str, Any]] = stream_cfg.get("lines", [])
        zone_map = {z["id"]: z for z in zones}
        line_map = {ln["id"]: ln for ln in lines}

        h_enabled = bool(hum_cfg.get("enabled", True))
        t_enabled = bool(trk_cfg.get("enabled", True))
        i_enabled = bool(intr_cfg.get("enabled", False))
        l_enabled = bool(line_cfg.get("enabled", False))
        m_enabled = bool(md_cfg.get("enabled", True))
        p_enabled = bool(ph_cfg.get("enabled", True))
        f_enabled = bool(fall_cfg.get("enabled", False))

        need_people = h_enabled or t_enabled or i_enabled or l_enabled or m_enabled or p_enabled
        if not need_people and not f_enabled:
            self._live_overlay = None
            canvas = self.draw_overlay(frame_bgr, zones, lines, [], [], show_tracks=False, show_pose=False) if render else frame_bgr
            return canvas, self._build_metrics(0, 0, 0, 0, 0, zones, lines)

        tracker_name = stream_cfg.get("tracker", self.tracker_name) or "botsort_cctv.yaml"
        raw_sliced = stream_cfg.get("sliced")
        use_sliced = (max(w, h) > 1000) if raw_sliced is None else bool(raw_sliced)
        h_conf = float(hum_cfg.get("conf", 0.35))

        tracked_items: List[Dict[str, Any]] = []
        if need_people:
            p_dets = self._detect_people_hybrid(frame_bgr, conf=h_conf, sliced=use_sliced)
            if len(p_dets) > 0:
                tracker = self._get_tracker(tracker_name)
                boxes_obj = Boxes(torch.from_numpy(p_dets), (h, w)).cpu().numpy()
                tracked = tracker.update(boxes_obj, frame_bgr)
                for row in tracked:
                    x1, y1, x2, y2, tid, score = [float(v) for v in row[:6]]
                    cx_norm = max(0.0, min(1.0, ((x1 + x2) / 2.0) / max(1, w)))
                    foot_y_norm = max(0.0, min(1.0, y2 / max(1, h)))
                    tracked_items.append(
                        {
                            "track_id": int(tid),
                            "box": [x1, y1, x2, y2],
                            "conf": score,
                            "foot": (cx_norm, foot_y_norm),
                            "kpts": None,
                            "man_down": False,
                            "man_down_dur": 0.0,
                            "phone_use": False,
                            "phone_box": None,
                            "phone_conf": 0.0,
                            "intrusion": False,
                            "vel_px": (0.0, 0.0),
                        }
                    )

        # Prune stale track states
        stale = [tid for tid, st in self.tracks.items() if (now - st.last_seen_ts) > 15.0]
        for tid in stale:
            self.tracks.pop(tid, None)
            self._cached_phone_hits.pop(tid, None)

        boxes_only = [it["box"] for it in tracked_items]

        # Run pose estimation ONLY if Man Down is enabled
        if tracked_items and m_enabled:
            kpts_list = self._run_pose_for_people(frame_bgr, boxes_only, sliced=use_sliced)
            for it, kp in zip(tracked_items, kpts_list):
                it["kpts"] = kp

        # Run Mobile Phone detector ONLY when enabled (strided in fast_stride mode)
        phone_hits: List[Optional[Tuple[List[float], float]]] = [None] * len(tracked_items)
        if tracked_items and p_enabled:
            run_phone_now = (not fast_stride) or (self.frame_index <= 2) or (self.frame_index % 2 == 0)
            if run_phone_now:
                ph_conf = float(ph_cfg.get("conf", 0.32))
                phone_hits = self._detect_phones_for_people(frame_bgr, boxes_only, phone_conf=ph_conf)
                for it, ph in zip(tracked_items, phone_hits):
                    tid = it["track_id"]
                    if ph is not None:
                        self._cached_phone_hits[tid] = ph
                    else:
                        self._cached_phone_hits.pop(tid, None)
            else:
                phone_hits = [self._cached_phone_hits.get(it["track_id"]) for it in tracked_items]

        # HUM-03 Fall Detection (strided every 3rd AI pass when fast_stride=True; defer frame 1 so person boxes show immediately)
        fall_boxes: List[Dict[str, Any]] = []
        if f_enabled:
            f_conf = float(fall_cfg.get("conf", 0.68))
            run_fall_now = (self.frame_index in (2, 3) or self.frame_index % 3 == 0) if fast_stride else True
            if run_fall_now:
                self._cached_raw_falls = self._detect_falls(frame_bgr, conf=f_conf)
            raw_falls = [c for c in self._cached_raw_falls if float(c["conf"]) >= f_conf]
            fall_boxes = self._filter_persistent_falls(raw_falls, now)
            if fall_boxes and (now - self._last_fall_alert_ts) >= 5.0:
                self._last_fall_alert_ts = now
                self.fall_total += len(fall_boxes)
                top_fall = max(fall_boxes, key=lambda x: x["conf"])
                self.recent_events.appendleft({
                    "ts": round(now, 2),
                    "type": "fall",
                    "track_id": 0,
                    "target": top_fall["label"],
                    "conf": round(float(top_fall["conf"]), 2),
                })

        h_zones = [zid for zid in hum_cfg.get("zones", []) if zid in zone_map]
        i_zones = [zid for zid in intr_cfg.get("zones", []) if zid in zone_map]
        p_zones = [zid for zid in ph_cfg.get("zones", []) if zid in zone_map]
        l_lines = [lid for lid in line_cfg.get("lines", []) if lid in line_map]

        i_dwell = float(intr_cfg.get("dwell_sec", 1.0))
        m_dwell = float(md_cfg.get("dwell_sec", 2.0))
        p_dwell = float(ph_cfg.get("dwell_sec", 1.5))

        visible_people: List[Dict[str, Any]] = []
        man_down_cnt = 0
        phone_cnt = 0
        intr_cnt = 0

        for it, ph_hit in zip(tracked_items, phone_hits):
            tid = it["track_id"]
            foot = it["foot"]
            conf = float(it["conf"])
            st = self.tracks.get(tid)
            if st is None:
                st = PersonBehaviourHistory(track_id=tid, trail=deque(maxlen=self.trail_len))
                self.tracks[tid] = st

            bx = it["box"]
            cx_px = 0.5 * (bx[0] + bx[2])
            cy_px = 0.5 * (bx[1] + bx[3])
            if st.prev_center is not None and 0.01 <= (now - st.prev_center_ts) <= 0.8:
                dt_v = now - st.prev_center_ts
                vx = max(-500.0, min(500.0, (cx_px - st.prev_center[0]) / dt_v))
                vy = max(-500.0, min(500.0, (cy_px - st.prev_center[1]) / dt_v))
                st.vel_px = (0.6 * vx + 0.4 * st.vel_px[0], 0.6 * vy + 0.4 * st.vel_px[1])
            else:
                st.vel_px = (0.0, 0.0)
            st.prev_center = (cx_px, cy_px)
            st.prev_center_ts = now
            it["vel_px"] = st.vel_px

            prev_foot = st.last_foot
            st.last_foot = foot
            st.last_seen_ts = now
            st.hits += 1
            st.trail.append(foot)
            confirmed = st.hits >= 2 or conf >= 0.42
            if tid >= 0 and confirmed and t_enabled:
                self.unique_ids.add(tid)

            # HUM-04 Man Down check
            is_down = False
            if m_enabled and confirmed:
                is_down, md_dur = self._evaluate_man_down(st, it["box"], it["kpts"], now, dwell_sec=m_dwell)
                if is_down:
                    it["man_down"] = True
                    it["man_down_dur"] = md_dur
                    man_down_cnt += 1
                    if (now - st.man_down_alerted_ts) >= 5.0:
                        st.man_down_alerted_ts = now
                        self.man_down_total += 1
                        self.recent_events.appendleft({
                            "ts": round(now, 2),
                            "type": "man_down",
                            "track_id": tid,
                            "target": f"Immobile {md_dur:.1f}s",
                            "conf": round(conf, 2),
                        })
            else:
                st.man_down_since_ts = None

            # HUM-05 Mobile Phone check
            if p_enabled and confirmed:
                in_phone_area = (not p_zones) or any(
                    point_in_polygon(foot, [(pt[0], pt[1]) for pt in zone_map[zid]["points"]])
                    for zid in p_zones
                )
                ph_ok = False
                if in_phone_area and ph_hit is not None:
                    ph_box, ph_c = ph_hit
                    if self._associate_phone_with_pose(it["box"], ph_box, ph_c, it["kpts"], is_down):
                        ph_ok = True
                        st.phone_last_seen_ts = now
                        it["phone_box"] = ph_box
                        it["phone_conf"] = ph_c
                elif in_phone_area and (now - st.phone_last_seen_ts) <= 0.45 and st.phone_first_ts is not None:
                    ph_ok = True

                if ph_ok:
                    if st.phone_first_ts is None:
                        st.phone_first_ts = now
                    if (now - st.phone_first_ts) >= p_dwell:
                        it["phone_use"] = True
                        phone_cnt += 1
                        if (now - st.phone_alerted_ts) >= 5.0:
                            st.phone_alerted_ts = now
                            self.phone_total += 1
                            zlabel = zone_map[p_zones[0]].get("name", p_zones[0]) if len(p_zones) == 1 else "Area"
                            self.recent_events.appendleft({
                                "ts": round(now, 2),
                                "type": "phone_use",
                                "track_id": tid,
                                "target": zlabel,
                                "conf": round(float(it["phone_conf"]), 2),
                            })
                else:
                    if (now - st.phone_last_seen_ts) > 0.50:
                        st.phone_first_ts = None
            else:
                st.phone_first_ts = None

            # Zone Intrusion check
            if i_enabled and i_zones and confirmed:
                for zid in i_zones:
                    z = zone_map[zid]
                    if point_in_polygon(foot, [(pt[0], pt[1]) for pt in z["points"]]):
                        enter_ts = st.zone_entered_ts.setdefault(zid, now)
                        dwell = now - enter_ts
                        if dwell >= i_dwell:
                            it["intrusion"] = True
                            if (now - st.zone_alerted_ts.get(zid, -1e9)) >= 5.0:
                                st.zone_alerted_ts[zid] = now
                                self.intrusion_total += 1
                                self.recent_events.appendleft({
                                    "ts": round(now, 2),
                                    "type": "intrusion",
                                    "track_id": tid,
                                    "target": z.get("name", zid),
                                    "dwell_sec": round(dwell, 1),
                                    "conf": round(conf, 2),
                                })
                    else:
                        st.zone_entered_ts.pop(zid, None)
                if it["intrusion"]:
                    intr_cnt += 1

            # Directional Line Crossing check
            if l_enabled and l_lines and prev_foot is not None and confirmed:
                for lid in l_lines:
                    ln = line_map[lid]
                    pts = ln.get("points", [])
                    if len(pts) < 2 or (now - st.last_line_cross_ts.get(lid, -1e9)) < 0.75:
                        continue
                    direction = classify_line_crossing(
                        prev_foot, foot, (float(pts[0][0]), float(pts[0][1])), (float(pts[1][0]), float(pts[1][1]))
                    )
                    if direction in ("in", "out"):
                        st.last_line_cross_ts[lid] = now
                        cnt = self.line_counts.setdefault(lid, {"in": 0, "out": 0})
                        cnt[direction] += 1
                        self.recent_events.appendleft({
                            "ts": round(now, 2),
                            "type": f"line_{direction}",
                            "track_id": tid,
                            "target": ln.get("name", lid),
                            "conf": round(conf, 2),
                        })

            if confirmed and (h_enabled or it["man_down"] or it["phone_use"] or it["intrusion"]):
                if not h_zones or any(
                    point_in_polygon(foot, [(pt[0], pt[1]) for pt in zone_map[zid]["points"]])
                    for zid in h_zones
                ):
                    visible_people.append({**it, "trail": list(st.trail)})

        self._live_overlay = {
            "ts": now,
            "people": visible_people,
            "fall_boxes": fall_boxes,
        }
        annotated = (
            self.draw_overlay(
                frame_bgr,
                zones,
                lines,
                visible_people,
                fall_boxes,
                show_tracks=t_enabled,
                show_pose=m_enabled,
            )
            if render
            else frame_bgr
        )
        return annotated, self._build_metrics(
            len(visible_people), man_down_cnt, phone_cnt, intr_cnt, len(fall_boxes), zones, lines
        )

    def render_live_overlay(
        self,
        frame_bgr: np.ndarray,
        stream_cfg: Dict[str, Any],
        *,
        now: Optional[float] = None,
    ) -> np.ndarray:
        """Render the latest AI detections onto a playback frame with clamped motion prediction (<2ms)."""
        t_now = now if now is not None else time.time()
        svc = stream_cfg.get("services", {})
        h_enabled = bool(svc.get("human_detection", {}).get("enabled", True))
        t_enabled = bool(svc.get("tracking", {}).get("enabled", True))
        m_enabled = bool(svc.get("man_down", {}).get("enabled", True))
        p_enabled = bool(svc.get("mobile_phone", {}).get("enabled", True))
        f_enabled = bool(svc.get("fall_detection", {}).get("enabled", True))
        zones: List[Dict[str, Any]] = stream_cfg.get("zones", [])
        lines: List[Dict[str, Any]] = stream_cfg.get("lines", [])

        snap = self._live_overlay
        if snap is None or (t_now - float(snap.get("ts", -1e9))) > 0.75:
            return self.draw_overlay(frame_bgr, zones, lines, [], [], show_tracks=False, show_pose=False)

        dt = max(0.0, min(0.25, t_now - float(snap["ts"])))
        people_out: List[Dict[str, Any]] = []
        for p in snap["people"]:
            is_md = bool(p.get("man_down")) and m_enabled
            is_ph = bool(p.get("phone_use")) and p_enabled
            is_in = bool(p.get("intrusion"))
            if not (h_enabled or is_md or is_ph or is_in):
                continue
            vx, vy = p.get("vel_px", (0.0, 0.0))
            dx, dy = vx * dt, vy * dt
            bx = p["box"]
            p_copy = {
                **p,
                "box": [bx[0] + dx, bx[1] + dy, bx[2] + dx, bx[3] + dy],
                "man_down": is_md,
                "phone_use": is_ph,
                "kpts": (p["kpts"] + np.array([dx, dy, 0.0], dtype=np.float32)) if (p.get("kpts") is not None and m_enabled) else None,
                "phone_box": (
                    [p["phone_box"][0] + dx, p["phone_box"][1] + dy, p["phone_box"][2] + dx, p["phone_box"][3] + dy]
                    if (p.get("phone_box") is not None and is_ph)
                    else None
                ),
            }
            people_out.append(p_copy)

        fall_out = snap["fall_boxes"] if f_enabled else []
        return self.draw_overlay(
            frame_bgr,
            zones,
            lines,
            people_out,
            fall_out,
            show_tracks=t_enabled,
            show_pose=m_enabled,
        )

    def draw_overlay(
        self,
        frame_bgr: np.ndarray,
        zones: List[Dict[str, Any]],
        lines: List[Dict[str, Any]],
        people: List[Dict[str, Any]],
        fall_boxes: List[Dict[str, Any]],
        *,
        show_tracks: bool = True,
        show_pose: bool = True,
    ) -> np.ndarray:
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
            cv2.putText(canvas, z.get("name", "Zone"), (int(poly[0][0]), max(18, int(poly[0][1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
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
            cv2.arrowedLine(canvas, (int(round(mx)), int(round(my))), (int(round(mx + (dy / length) * 18)), int(round(my - (dx / length) * 18))), color, 2, tipLength=0.35)
            cnt = self.line_counts.get(ln["id"], {"in": 0, "out": 0})
            cv2.putText(canvas, f"{ln.get('name', 'Line')} In:{cnt['in']} Out:{cnt['out']}", (p1[0], max(18, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

        for p in people:
            x1, y1, x2, y2 = [int(round(v)) for v in p["box"]]
            tid = p["track_id"]
            if p["man_down"]:
                box_color = (50, 50, 240)
            elif p["phone_use"]:
                box_color = (220, 60, 220)
            elif p["intrusion"]:
                box_color = (0, 140, 255)
            else:
                box_color = (94, 230, 34)

            if show_tracks:
                trail = p.get("trail", [])
                if len(trail) >= 2:
                    pts_px = [(int(round(px * w)), int(round(py * h))) for px, py in trail]
                    for i in range(1, len(pts_px)):
                        cv2.line(canvas, pts_px[i - 1], pts_px[i], box_color, 2)

            if show_pose and p.get("kpts") is not None:
                kpts = p["kpts"]
                for a, b in SKELETON_EDGES:
                    if float(kpts[a, 2]) >= 0.25 and float(kpts[b, 2]) >= 0.25:
                        cv2.line(canvas, (int(kpts[a, 0]), int(kpts[a, 1])), (int(kpts[b, 0]), int(kpts[b, 1])), box_color, 2)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
            tags = [f"#{tid}" if show_tracks else "Person", f"{p['conf']:.2f}"]
            if p["man_down"]:
                tags.append(f"MAN DOWN {p['man_down_dur']:.1f}s")
            if p["phone_use"]:
                tags.append("PHONE USE")
            if p["intrusion"]:
                tags.append("INTRUSION")
            tag_str = " ".join(tags)
            (tw, th), _ = cv2.getTextSize(tag_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            top = y1 if y1 < th + 10 else y1 - th - 6
            bot = top + th + 6
            cv2.rectangle(canvas, (x1, top), (x1 + tw + 6, bot), box_color, -1)
            cv2.putText(canvas, tag_str, (x1 + 3, bot - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1)

            if p.get("phone_use") and p.get("phone_box") is not None:
                px1, py1, px2, py2 = [int(round(v)) for v in p["phone_box"]]
                cv2.rectangle(canvas, (px1, py1), (px2, py2), (220, 60, 220), 2)
                cv2.putText(canvas, f"Phone {p['phone_conf']:.2f}", (px1, max(16, py1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 60, 220), 2)

        for fb in fall_boxes:
            fx1, fy1, fx2, fy2 = [int(round(v)) for v in fb["box"]]
            cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), (0, 0, 255), 2)
            cv2.putText(canvas, f"{fb['label']} {fb['conf']:.2f}", (fx1, max(18, fy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        return canvas

    def _build_metrics(
        self,
        active_people: int,
        active_man_down: int,
        active_phone: int,
        active_intruders: int,
        active_falls: int,
        zones: List[Dict[str, Any]],
        lines: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "active_people": active_people,
            "active_man_down": active_man_down,
            "active_phone": active_phone,
            "active_intruders": active_intruders,
            "active_falls": active_falls,
            "unique_tracks": len(self.unique_ids),
            "man_down_events_total": self.man_down_total,
            "phone_events_total": self.phone_total,
            "intrusion_events_total": self.intrusion_total,
            "fall_events_total": self.fall_total,
            "total_in": sum(v["in"] for v in self.line_counts.values()),
            "total_out": sum(v["out"] for v in self.line_counts.values()),
            "zone_count": len(zones),
            "line_count": len(lines),
            "recent_events": list(self.recent_events)[:12],
        }
