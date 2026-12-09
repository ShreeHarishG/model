"""Shared Face Shield detector with batched tiled CCTV support and drawing utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import cv2
import numpy as np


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
        offsets: List[Tuple[int, int]] = []
        for y0 in ys:
            for x0 in xs:
                crops.append(frame_bgr[y0 : min(h, y0 + slice_size), x0 : min(w, x0 + slice_size)])
                offsets.append((x0, y0))

        chunk_size = 8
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
            for res, (x0, y0) in zip(tile_res, batch_offs):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                tb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                tb[:, [0, 2]] += float(x0)
                tb[:, [1, 3]] += float(y0)
                all_boxes.append(tb)
                all_scores.append(res.boxes.conf.cpu().numpy().astype(np.float32))
                all_cls.append(res.boxes.cls.cpu().numpy().astype(np.float32))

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
    return np.column_stack([merged_boxes[idxs], merged_scores[idxs], merged_cls[idxs]]).astype(np.float32)


def draw_face_shields(
    frame_bgr: np.ndarray,
    dets: np.ndarray,
    *,
    label_name: str = "Face Shield",
    color: Tuple[int, int, int] = (0, 220, 120),
) -> np.ndarray:
    """Draw Face Shield detections with confidence scores on a BGR image."""
    annotated = frame_bgr.copy()
    for x1, y1, x2, y2, score, _ in dets:
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(annotated, p1, p2, color, 2)
        label = f"{label_name} {float(score):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(0, p1[1] - th - 6)
        cv2.rectangle(annotated, (p1[0], top), (p1[0] + tw + 6, p1[1]), color, -1)
        cv2.putText(
            annotated,
            label,
            (p1[0] + 3, max(th + 2, p1[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            1,
        )
    return annotated


class FaceShieldDetector:
    """Wrapper over YOLO11 .pt/.onnx weights supporting standard and tiled CCTV inference."""

    def __init__(
        self,
        weights_path: Path,
        *,
        imgsz: int = 640,
        conf: float = 0.30,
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
