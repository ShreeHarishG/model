"""Shared Face Shield detector with batched tiled CCTV support, two-stage Human->Head pipeline, and drawing helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np


def compute_upper_body_roi(
    px1: float,
    py1: float,
    px2: float,
    py2: float,
    frame_w: int,
    frame_h: int,
    *,
    top_pad_ratio: float = 0.06,
    side_pad_ratio: float = 0.08,
    upper_height_ratio: Optional[float] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Compute padded head/upper-body ROI (x1, y1, x2, y2) from a detected person bounding box.

    For tight chest-up/portrait boxes (tall relative to frame or wide aspect), preserves ~90% height
    so chins and lower face shields are never clipped.
    """
    pw = max(1.0, float(px2) - float(px1))
    ph = max(1.0, float(py2) - float(py1))
    if upper_height_ratio is None:
        is_portrait_crop = (ph >= 0.72 * frame_h) or ((pw / ph) >= 0.70)
        h_ratio = 0.90 if is_portrait_crop else 0.54
    else:
        h_ratio = upper_height_ratio

    rx1 = max(0, int(round(px1 - side_pad_ratio * pw)))
    rx2 = min(frame_w, int(round(px2 + side_pad_ratio * pw)))
    ry1 = max(0, int(round(py1 - top_pad_ratio * ph)))
    ry2 = min(frame_h, int(round(py1 + h_ratio * ph)))
    if (rx2 - rx1) < 24 or (ry2 - ry1) < 24:
        return None
    return rx1, ry1, rx2, ry2


def detect_batched_sliced(
    model: Any,
    frame_bgr: np.ndarray,
    *,
    imgsz: int = 640,
    conf: float = 0.30,
    iou: float = 0.45,
    device: str = "0",
    slice_size: int = 640,
    slice_overlap: float = 0.25,
    max_det: int = 100,
) -> np.ndarray:
    """Run full-frame + batched overlapping tile inference and merge boxes via NMS.

    Returns an (N, 6) float32 array of [x1, y1, x2, y2, conf, cls_id].
    """
    h, w = frame_bgr.shape[:2]
    all_boxes: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    all_cls: List[np.ndarray] = []

    full_res = model.predict(
        frame_bgr,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        device=device,
        verbose=False,
    )
    if full_res and full_res[0].boxes is not None and len(full_res[0].boxes) > 0:
        b = full_res[0].boxes
        all_boxes.append(b.xyxy.cpu().numpy().astype(np.float32))
        all_scores.append(b.conf.cpu().numpy().astype(np.float32))
        all_cls.append(b.cls.cpu().numpy().astype(np.float32))

    if max(h, w) > slice_size:
        stride = max(64, int(round(slice_size * (1.0 - slice_overlap))))
        ys = list(range(0, max(1, h - slice_size + 1), stride))
        if ys[-1] + slice_size < h:
            ys.append(max(0, h - slice_size))
        xs = list(range(0, max(1, w - slice_size + 1), stride))
        if xs[-1] + slice_size < w:
            xs.append(max(0, w - slice_size))

        crops: List[np.ndarray] = []
        offsets: List[Tuple[int, int, bool, bool, bool, bool]] = []
        for y0 in ys:
            for x0 in xs:
                y1 = min(h, y0 + slice_size)
                x1 = min(w, x0 + slice_size)
                crops.append(frame_bgr[y0:y1, x0:x1])
                offsets.append((x0, y0, x0 > 0, y0 > 0, x1 < w, y1 < h))

        chunk_size = 8
        seam_margin = 4.0
        for start in range(0, len(crops), chunk_size):
            batch_imgs = crops[start : start + chunk_size]
            batch_offs = offsets[start : start + chunk_size]
            tile_res = model.predict(
                batch_imgs,
                imgsz=slice_size,
                conf=conf,
                iou=iou,
                max_det=max_det,
                device=device,
                verbose=False,
            )
            for res, (x0, y0, clip_l, clip_t, clip_r, clip_b), crop_img in zip(tile_res, batch_offs, batch_imgs):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                ch, cw = crop_img.shape[:2]
                tb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                ts = res.boxes.conf.cpu().numpy().astype(np.float32)
                tc = res.boxes.cls.cpu().numpy().astype(np.float32)
                keep_mask = ~(
                    (clip_l & (tb[:, 0] <= seam_margin))
                    | (clip_t & (tb[:, 1] <= seam_margin))
                    | (clip_r & (tb[:, 2] >= cw - seam_margin))
                    | (clip_b & (tb[:, 3] >= ch - seam_margin))
                )
                if not np.any(keep_mask):
                    continue
                tb, ts, tc = tb[keep_mask], ts[keep_mask], tc[keep_mask]
                tb[:, [0, 2]] += float(x0)
                tb[:, [1, 3]] += float(y0)
                all_boxes.append(tb)
                all_scores.append(ts)
                all_cls.append(tc)

    if not all_boxes:
        return np.zeros((0, 6), dtype=np.float32)

    merged_boxes = np.concatenate(all_boxes, axis=0)
    merged_scores = np.concatenate(all_scores, axis=0)
    merged_cls = np.concatenate(all_cls, axis=0)

    xywh = np.stack(
        [
            merged_boxes[:, 0],
            merged_boxes[:, 1],
            merged_boxes[:, 2] - merged_boxes[:, 0],
            merged_boxes[:, 3] - merged_boxes[:, 1],
        ],
        axis=1,
    ).tolist()
    keep = cv2.dnn.NMSBoxes(xywh, merged_scores.tolist(), conf, iou)
    if len(keep) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    idxs = np.array(keep).reshape(-1)
    kept_b = merged_boxes[idxs]
    kept_s = merged_scores[idxs]
    kept_c = merged_cls[idxs]

    # Suppress nested sub-tile fragments contained >=65% inside a larger kept box
    areas = np.maximum(1.0, (kept_b[:, 2] - kept_b[:, 0]) * (kept_b[:, 3] - kept_b[:, 1]))
    final_keep: List[int] = []
    for idx_pos in range(len(kept_b)):
        box = kept_b[idx_pos]
        suppressed = False
        for other_pos in range(len(kept_b)):
            if other_pos == idx_pos or areas[other_pos] <= areas[idx_pos]:
                continue
            other = kept_b[other_pos]
            ix1 = max(float(box[0]), float(other[0]))
            iy1 = max(float(box[1]), float(other[1]))
            ix2 = min(float(box[2]), float(other[2]))
            iy2 = min(float(box[3]), float(other[3]))
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / float(areas[idx_pos]) >= 0.65:
                suppressed = True
                break
        if not suppressed:
            final_keep.append(idx_pos)

    fk = np.array(final_keep, dtype=int)
    return np.column_stack([kept_b[fk], kept_s[fk], kept_c[fk]]).astype(np.float32)


@dataclass
class PersonShieldStatus:
    """Per-worker status from Stage 1 human detection + Stage 2 face-shield inspection."""

    person_box: Tuple[float, float, float, float]
    person_conf: float
    head_roi: Optional[Tuple[int, int, int, int]]
    has_shield: bool
    shield_conf: float = 0.0


def draw_face_shields(
    frame_bgr: np.ndarray,
    dets: np.ndarray,
    *,
    label_name: str = "Face Shield",
    color: Tuple[int, int, int] = (0, 220, 120),
    persons: Optional[List[PersonShieldStatus]] = None,
) -> np.ndarray:
    """Draw optional worker status boxes and Face Shield detections on a BGR image."""
    annotated = frame_bgr.copy()
    if persons:
        for p in persons:
            px1, py1, px2, py2 = [int(round(v)) for v in p.person_box]
            p_color = (235, 190, 60) if p.has_shield else (0, 90, 255)
            p_label = f"Worker ({'Shield OK' if p.has_shield else 'No Shield'})"
            cv2.rectangle(annotated, (px1, py1), (px2, py2), p_color, 2)
            (tw, th), _ = cv2.getTextSize(p_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            top = py1 if py1 < th + 10 else py1 - th - 6
            bot = top + th + 6
            cv2.rectangle(annotated, (px1, top), (px1 + tw + 6, bot), p_color, -1)
            cv2.putText(annotated, p_label, (px1 + 3, bot - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1)

    for x1, y1, x2, y2, score, _ in dets:
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(annotated, p1, p2, color, 2)
        label = f"{label_name} {float(score):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = p1[1] if p1[1] < th + 10 else p1[1] - th - 6
        bot = top + th + 6
        cv2.rectangle(annotated, (p1[0], top), (p1[0] + tw + 6, bot), color, -1)
        cv2.putText(
            annotated,
            label,
            (p1[0] + 3, bot - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            1,
        )
    return annotated


class FaceShieldDetector:
    """Single-stage YOLO11 Face Shield detector (.pt or .onnx)."""

    def __init__(
        self,
        weights_path: Path,
        *,
        imgsz: int = 640,
        conf: float = 0.45,
        iou: float = 0.45,
        device: str = "0",
        slice_size: int = 640,
        slice_overlap: float = 0.25,
    ) -> None:
        from ultralytics import YOLO

        self.weights_path = Path(weights_path)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = "cpu" if self.weights_path.suffix.lower() == ".onnx" else device
        self.slice_size = imgsz if self.weights_path.suffix.lower() == ".onnx" else slice_size
        self.slice_overlap = slice_overlap
        self.model = YOLO(str(self.weights_path), task="detect")

    def detect(self, frame_bgr: np.ndarray, *, sliced: bool = False) -> np.ndarray:
        """Detect face shields and return (N, 6) array [x1, y1, x2, y2, conf, cls]."""
        if sliced:
            return detect_batched_sliced(
                self.model,
                frame_bgr,
                imgsz=self.imgsz,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                slice_size=self.slice_size,
                slice_overlap=self.slice_overlap,
            )
        res = self.model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        boxes = res[0].boxes
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        return np.column_stack(
            [
                boxes.xyxy.cpu().numpy().astype(np.float32),
                boxes.conf.cpu().numpy().astype(np.float32),
                boxes.cls.cpu().numpy().astype(np.float32),
            ]
        ).astype(np.float32)


class TwoStageFaceShieldDetector:
    """Two-stage detector: Stage 1 finds humans (custom + COCO person), Stage 2 detects face shields in head ROIs."""

    def __init__(
        self,
        person_weights: Path,
        shield_weights: Path,
        *,
        coco_person_weights: Optional[Path] = None,
        person_imgsz: int = 960,
        shield_imgsz: int = 640,
        person_conf: float = 0.30,
        shield_conf: float = 0.45,
        iou: float = 0.45,
        device: str = "0",
    ) -> None:
        from ultralytics import YOLO

        self.person_weights = Path(person_weights)
        self.shield_weights = Path(shield_weights)
        if not self.person_weights.exists():
            raise FileNotFoundError(f"Human detector weights not found: {self.person_weights}")
        if not self.shield_weights.exists():
            raise FileNotFoundError(f"Face shield weights not found: {self.shield_weights}")

        self.person_imgsz = person_imgsz
        self.shield_imgsz = shield_imgsz
        self.person_conf = person_conf
        self.shield_conf = shield_conf
        self.iou = iou
        self.device = device
        self.person_model = YOLO(str(self.person_weights), task="detect")
        self.coco_person_model = (
            YOLO(str(coco_person_weights), task="detect")
            if coco_person_weights is not None and Path(coco_person_weights).exists()
            else None
        )
        self.shield_model = YOLO(str(self.shield_weights), task="detect")

    def _detect_people(self, frame_bgr: np.ndarray, *, sliced_person: bool) -> np.ndarray:
        """Detect both distant CCTV workers (`human_detection`) and close-up portraits (`COCO person`)."""
        batches: List[np.ndarray] = []

        if sliced_person:
            hd_dets = detect_batched_sliced(
                self.person_model,
                frame_bgr,
                imgsz=self.person_imgsz,
                conf=self.person_conf,
                iou=0.45,
                device=self.device,
                slice_size=640,
                slice_overlap=0.25,
            )
            if len(hd_dets) > 0:
                batches.append(hd_dets)
        else:
            pres = self.person_model.predict(
                frame_bgr,
                imgsz=self.person_imgsz,
                conf=self.person_conf,
                iou=0.45,
                device=self.device,
                verbose=False,
            )
            pb = pres[0].boxes
            if pb is not None and len(pb) > 0:
                batches.append(
                    np.column_stack(
                        [
                            pb.xyxy.cpu().numpy().astype(np.float32),
                            pb.conf.cpu().numpy().astype(np.float32),
                            pb.cls.cpu().numpy().astype(np.float32),
                        ]
                    ).astype(np.float32)
                )

        if self.coco_person_model is not None:
            cres = self.coco_person_model.predict(
                frame_bgr,
                imgsz=640,
                conf=max(0.38, self.person_conf),
                iou=0.45,
                classes=[0],
                device=self.device,
                verbose=False,
            )
            cb = cres[0].boxes
            if cb is not None and len(cb) > 0:
                batches.append(
                    np.column_stack(
                        [
                            cb.xyxy.cpu().numpy().astype(np.float32),
                            cb.conf.cpu().numpy().astype(np.float32),
                            cb.cls.cpu().numpy().astype(np.float32),
                        ]
                    ).astype(np.float32)
                )

        if not batches:
            return np.zeros((0, 6), dtype=np.float32)

        merged = np.concatenate(batches, axis=0)
        xywh = np.stack(
            [merged[:, 0], merged[:, 1], merged[:, 2] - merged[:, 0], merged[:, 3] - merged[:, 1]],
            axis=1,
        ).tolist()
        keep = cv2.dnn.NMSBoxes(xywh, merged[:, 4].tolist(), min(0.20, self.person_conf), 0.40)
        if len(keep) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        kept = merged[np.array(keep).reshape(-1)].astype(np.float32)
        # Drop nested duplicate person boxes when custom + COCO detectors differ slightly in box span
        areas = np.maximum(1.0, (kept[:, 2] - kept[:, 0]) * (kept[:, 3] - kept[:, 1]))
        final_rows = []
        for idx_i in range(len(kept)):
            bi = kept[idx_i]
            dup = False
            for idx_j in range(len(kept)):
                if idx_j == idx_i or kept[idx_j, 4] < kept[idx_i, 4]:
                    continue
                bj = kept[idx_j]
                ix1 = max(float(bi[0]), float(bj[0]))
                iy1 = max(float(bi[1]), float(bj[1]))
                ix2 = min(float(bi[2]), float(bj[2]))
                iy2 = min(float(bi[3]), float(bj[3]))
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter / min(float(areas[idx_i]), float(areas[idx_j])) >= 0.70:
                    dup = True
                    break
            if not dup:
                final_rows.append(idx_i)
        return kept[final_rows]

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        sliced_person: bool = False,
    ) -> Tuple[np.ndarray, List[PersonShieldStatus]]:
        """Detect people first, inspect each person's upper-body/head crop, and return (shield_dets, person_statuses)."""
        h, w = frame_bgr.shape[:2]
        p_dets = self._detect_people(frame_bgr, sliced_person=sliced_person)
        if len(p_dets) == 0:
            return np.zeros((0, 6), dtype=np.float32), []

        rois: List[Tuple[int, int, int, int]] = []
        crops: List[np.ndarray] = []
        roi_to_person: List[int] = []
        statuses: List[PersonShieldStatus] = []

        for idx, prow in enumerate(p_dets):
            px1, py1, px2, py2, pconf, _ = [float(v) for v in prow]
            roi = compute_upper_body_roi(px1, py1, px2, py2, w, h)
            statuses.append(
                PersonShieldStatus(
                    person_box=(px1, py1, px2, py2),
                    person_conf=pconf,
                    head_roi=roi,
                    has_shield=False,
                    shield_conf=0.0,
                )
            )
            if roi is not None:
                rx1, ry1, rx2, ry2 = roi
                rois.append(roi)
                crops.append(frame_bgr[ry1:ry2, rx1:rx2])
                roi_to_person.append(idx)

        if not crops:
            return np.zeros((0, 6), dtype=np.float32), statuses

        all_boxes: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_cls: List[np.ndarray] = []

        chunk_size = 8
        for start in range(0, len(crops), chunk_size):
            batch_crops = crops[start : start + chunk_size]
            batch_rois = rois[start : start + chunk_size]
            batch_pidxs = roi_to_person[start : start + chunk_size]
            sres = self.shield_model.predict(
                batch_crops,
                imgsz=self.shield_imgsz,
                conf=self.shield_conf,
                iou=self.iou,
                device=self.device,
                verbose=False,
            )
            for res, (rx1, ry1, _, _), pidx in zip(sres, batch_rois, batch_pidxs):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                sb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                ss = res.boxes.conf.cpu().numpy().astype(np.float32)
                sc = res.boxes.cls.cpu().numpy().astype(np.float32)
                sb[:, [0, 2]] += float(rx1)
                sb[:, [1, 3]] += float(ry1)
                all_boxes.append(sb)
                all_scores.append(ss)
                all_cls.append(sc)
                best_s = float(np.max(ss))
                statuses[pidx].has_shield = True
                statuses[pidx].shield_conf = max(statuses[pidx].shield_conf, best_s)

        if not all_boxes:
            return np.zeros((0, 6), dtype=np.float32), statuses

        mb = np.concatenate(all_boxes, axis=0)
        ms = np.concatenate(all_scores, axis=0)
        mc = np.concatenate(all_cls, axis=0)
        xywh = np.stack([mb[:, 0], mb[:, 1], mb[:, 2] - mb[:, 0], mb[:, 3] - mb[:, 1]], axis=1).tolist()
        keep = cv2.dnn.NMSBoxes(xywh, ms.tolist(), self.shield_conf, self.iou)
        if len(keep) == 0:
            return np.zeros((0, 6), dtype=np.float32), statuses
        idxs = np.array(keep).reshape(-1)
        return np.column_stack([mb[idxs], ms[idxs], mc[idxs]]).astype(np.float32), statuses
