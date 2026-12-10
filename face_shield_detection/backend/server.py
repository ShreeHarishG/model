#!/usr/bin/env python3
"""FastAPI backend for the Face Shield PPE Video Analytics Console (Electron).

Supports RTSP streams, local video files, image folders, or webcams with
Two-Stage Human -> Face Shield inspection, BoT-SORT/ByteTrack tracking,
Mandatory Shield Zone violation alerts, and directional line crossing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import IMG_EXTS, load_settings, resolve_device  # noqa: E402
from src.analytics_engine import FaceShieldAnalyticsEngine  # noqa: E402

STREAMS_CONFIG_PATH = PROJECT_ROOT / "config" / "streams.json"
SNAPSHOTS_DIR = PROJECT_ROOT / "outputs" / "snapshots"


def _resolve_shield_weights() -> Path:
    best = PROJECT_ROOT / "models" / "best.pt"
    if best.exists():
        return best
    raise FileNotFoundError(f"Face shield model weights not found: {best}")


def _resolve_person_weights() -> Optional[Path]:
    for cand in (
        PROJECT_ROOT / "models" / "person_cctv.pt",
        PROJECT_ROOT.parent / "human_detection" / "models" / "best.pt",
    ):
        if cand.exists():
            return cand
    return None


def _resolve_coco_person_weights() -> Optional[Path]:
    for cand in (
        PROJECT_ROOT / "models" / "person_coco.pt",
        PROJECT_ROOT / "models" / "pretrained" / "yolo11n.pt",
    ):
        if cand.exists():
            return cand
    return None


def _default_streams() -> List[Dict[str, Any]]:
    return [
        {
            "id": "grinding-bay-1",
            "name": "Grinding Bay 1",
            "source": "rtsp://admin:pass@192.168.1.64:554/Streaming/Channels/101",
            "transport": "tcp",
            "fps": 10,
            "tracker": "botsort_cctv.yaml",
            "two_stage": True,
            "sliced": False,
            "snapshot": None,
            "zones": [
                {
                    "id": "ppe-zone",
                    "name": "PPE Required Zone",
                    "color": "#facc15",
                    "points": [[0.14, 0.15], [0.86, 0.15], [0.86, 0.90], [0.14, 0.90]],
                }
            ],
            "lines": [
                {
                    "id": "entry-line",
                    "name": "Entry line",
                    "color": "#38bdf8",
                    "points": [[0.25, 0.25], [0.25, 0.85]],
                }
            ],
            "services": {
                "shield_detection": {"enabled": True, "conf": 0.45, "zones": []},
                "compliance_zone": {
                    "enabled": True,
                    "conf": 0.45,
                    "zones": ["ppe-zone"],
                    "dwell_sec": 1.0,
                },
                "line_crossing": {"enabled": False, "conf": 0.45, "lines": ["entry-line"]},
            },
        },
        {
            "id": "shop-floor-cam-2",
            "name": "Shop Floor Cam 2",
            "source": "rtsp://192.168.1.71:554/live/ch0",
            "transport": "tcp",
            "fps": 10,
            "tracker": "botsort_cctv.yaml",
            "two_stage": True,
            "sliced": True,
            "snapshot": None,
            "zones": [],
            "lines": [],
            "services": {
                "shield_detection": {"enabled": True, "conf": 0.45, "zones": []},
                "compliance_zone": {"enabled": False, "conf": 0.45, "zones": [], "dwell_sec": 1.0},
                "line_crossing": {"enabled": False, "conf": 0.45, "lines": []},
            },
        },
    ]


class _FrameReader:
    """Unified source reader supporting video files, RTSP URLs, webcams, or image folders."""

    def __init__(self, source: str, transport: str = "tcp") -> None:
        self.source = source.strip()
        self.transport = transport
        self.cap: Optional[cv2.VideoCapture] = None
        self.images: List[Path] = []
        self.img_idx = 0
        self.is_file = False

        src_path = Path(self.source)
        if src_path.exists() and src_path.is_dir():
            self.images = sorted([p for p in src_path.iterdir() if p.suffix.lower() in IMG_EXTS])
            if not self.images:
                raise RuntimeError(f"No images found in directory: {self.source}")
            return

        if self.source.isdigit():
            self.cap = cv2.VideoCapture(int(self.source))
        else:
            if self.source.lower().startswith("rtsp://"):
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{self.transport}"
                self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            else:
                self.is_file = src_path.exists() and src_path.is_file()
                self.cap = cv2.VideoCapture(self.source)

        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(f"Failed to open source: {self.source}")

    def read(self) -> Optional[np.ndarray]:
        if self.images:
            img = cv2.imread(str(self.images[self.img_idx]))
            self.img_idx = (self.img_idx + 1) % len(self.images)
            return img
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            if self.is_file:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    return frame
            return None
        return frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def _empty_metrics() -> Dict[str, Any]:
    return {
        "active_workers": 0,
        "workers_with_shield": 0,
        "workers_without_shield": 0,
        "active_violations": 0,
        "unique_tracks": 0,
        "violation_events_total": 0,
        "total_in": 0,
        "total_out": 0,
        "line_counts": {},
        "recent_events": [],
    }


class StreamWorker:
    """Background capture + two-stage PPE inference thread for a single stream."""

    def __init__(
        self,
        stream_id: str,
        manager: "StreamManager",
        shield_weights: Path,
        person_weights: Optional[Path],
        coco_person_weights: Optional[Path],
        imgsz: int,
        device: str,
    ) -> None:
        self.stream_id = stream_id
        self.manager = manager
        self.shield_weights = shield_weights
        self.person_weights = person_weights
        self.coco_person_weights = coco_person_weights
        self.imgsz = imgsz
        self.device = device
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.engine: Optional[FaceShieldAnalyticsEngine] = None
        self.last_jpeg: Optional[bytes] = None
        self.last_metrics: Dict[str, Any] = _empty_metrics()
        self.measured_fps: float = 0.0
        self.last_error: Optional[str] = None
        self.lock = threading.Lock()

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.last_error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=3.0)
        self.thread = None

    def is_running(self) -> bool:
        return bool(self.thread and self.thread.is_alive() and not self.stop_event.is_set())

    def reset_counts(self) -> None:
        with self.lock:
            if self.engine is not None:
                self.engine.reset_analytics()
            self.last_metrics = _empty_metrics()

    def _run(self) -> None:
        cfg = self.manager.get_stream(self.stream_id)
        if cfg is None:
            return
        reader: Optional[_FrameReader] = None
        try:
            self.engine = FaceShieldAnalyticsEngine(
                shield_weights=self.shield_weights,
                person_weights=self.person_weights,
                coco_person_weights=self.coco_person_weights,
                tracker=cfg.get("tracker", "botsort_cctv.yaml"),
                shield_imgsz=self.imgsz,
                device=self.device,
            )
            reader = _FrameReader(cfg["source"], cfg.get("transport", "tcp"))
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            self.stop_event.set()
            return

        try:
            while not self.stop_event.is_set():
                t0 = time.perf_counter()
                cfg = self.manager.get_stream(self.stream_id)
                if cfg is None:
                    break
                target_fps = max(1, min(30, int(cfg.get("fps", 10))))
                frame = reader.read()
                if frame is None:
                    self.last_error = "Stream ended or frame read failed"
                    time.sleep(0.25)
                    continue

                annotated, metrics = self.engine.process_frame(frame, cfg)
                ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                dt = max(1e-4, time.perf_counter() - t0)
                with self.lock:
                    if ok:
                        self.last_jpeg = buf.tobytes()
                    self.last_metrics = metrics
                    self.measured_fps = round(min(float(target_fps), 1.0 / dt), 1)
                    self.last_error = None

                sleep_for = (1.0 / target_fps) - (time.perf_counter() - t0)
                if sleep_for > 0:
                    time.sleep(sleep_for)
        finally:
            if reader is not None:
                reader.close()


class StreamManager:
    """Thread-safe stream config persistence and worker lifecycle manager."""

    def __init__(
        self,
        shield_weights: Path,
        person_weights: Optional[Path],
        coco_person_weights: Optional[Path],
        imgsz: int,
        device: str,
    ) -> None:
        self.shield_weights = shield_weights
        self.person_weights = person_weights
        self.coco_person_weights = coco_person_weights
        self.imgsz = imgsz
        self.device = device
        self.lock = threading.Lock()
        self.streams: Dict[str, Dict[str, Any]] = {}
        self.workers: Dict[str, StreamWorker] = {}
        self._load()

    def _load(self) -> None:
        STREAMS_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        if STREAMS_CONFIG_PATH.exists():
            items = json.loads(STREAMS_CONFIG_PATH.read_text(encoding="utf-8"))
        else:
            items = _default_streams()
            STREAMS_CONFIG_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")
        for item in items:
            self.streams[item["id"]] = item

    def _save(self) -> None:
        STREAMS_CONFIG_PATH.write_text(
            json.dumps(list(self.streams.values()), indent=2), encoding="utf-8"
        )

    def list_streams(self) -> List[Dict[str, Any]]:
        with self.lock:
            out: List[Dict[str, Any]] = []
            for sid, cfg in self.streams.items():
                worker = self.workers.get(sid)
                running = worker.is_running() if worker else False
                metrics = worker.last_metrics if worker else _empty_metrics()
                fps_live = worker.measured_fps if worker else 0.0
                err = worker.last_error if worker else None
                out.append(
                    {
                        **cfg,
                        "running": running,
                        "measured_fps": fps_live,
                        "error": err,
                        "metrics": metrics,
                    }
                )
            return out

    def get_stream(self, stream_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            cfg = self.streams.get(stream_id)
            return json.loads(json.dumps(cfg)) if cfg is not None else None

    def add_stream(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sid = payload.get("id") or f"cam-{uuid.uuid4().hex[:8]}"
            cfg = {
                "id": sid,
                "name": payload["name"].strip(),
                "source": payload["source"].strip(),
                "transport": payload.get("transport", "tcp"),
                "fps": int(payload.get("fps", 10)),
                "tracker": payload.get("tracker", "botsort_cctv.yaml"),
                "two_stage": bool(payload.get("two_stage", True)),
                "sliced": bool(payload.get("sliced", False)),
                "snapshot": None,
                "zones": [],
                "lines": [],
                "services": {
                    "shield_detection": {"enabled": True, "conf": 0.45, "zones": []},
                    "compliance_zone": {
                        "enabled": True,
                        "conf": 0.45,
                        "zones": [],
                        "dwell_sec": 1.0,
                    },
                    "line_crossing": {"enabled": False, "conf": 0.45, "lines": []},
                },
            }
            self.streams[sid] = cfg
            self._save()
            return cfg

    def update_stream(self, stream_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            if stream_id not in self.streams:
                raise KeyError(stream_id)
            cur = self.streams[stream_id]
            for key in ("name", "source", "transport", "fps", "tracker", "two_stage", "sliced", "zones", "lines", "services"):
                if key in updates and updates[key] is not None:
                    cur[key] = updates[key]
            self._save()
            return cur

    def delete_stream(self, stream_id: str) -> None:
        self.stop_stream(stream_id)
        with self.lock:
            if stream_id not in self.streams:
                raise KeyError(stream_id)
            self.streams.pop(stream_id, None)
            self.workers.pop(stream_id, None)
            self._save()

    def start_stream(self, stream_id: str) -> None:
        with self.lock:
            if stream_id not in self.streams:
                raise KeyError(stream_id)
            worker = self.workers.get(stream_id)
            if worker is None:
                worker = StreamWorker(
                    stream_id,
                    self,
                    self.shield_weights,
                    self.person_weights,
                    self.coco_person_weights,
                    self.imgsz,
                    self.device,
                )
                self.workers[stream_id] = worker
        worker.start()

    def stop_stream(self, stream_id: str) -> None:
        with self.lock:
            worker = self.workers.get(stream_id)
        if worker is not None:
            worker.stop()

    def start_all(self) -> None:
        for sid in list(self.streams.keys()):
            self.start_stream(sid)

    def stop_all(self) -> None:
        for sid in list(self.streams.keys()):
            self.stop_stream(sid)

    def reset_counts(self, stream_id: str) -> None:
        with self.lock:
            worker = self.workers.get(stream_id)
        if worker is not None:
            worker.reset_counts()

    def save_snapshot_bytes(self, stream_id: str, data: bytes) -> str:
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image file")
        out_path = SNAPSHOTS_DIR / f"{stream_id}.jpg"
        cv2.imwrite(str(out_path), img)
        with self.lock:
            if stream_id not in self.streams:
                raise KeyError(stream_id)
            self.streams[stream_id]["snapshot"] = str(out_path)
            self._save()
        return str(out_path)

    def capture_live_snapshot(self, stream_id: str) -> str:
        cfg = self.get_stream(stream_id)
        if cfg is None:
            raise KeyError(stream_id)
        reader = _FrameReader(cfg["source"], cfg.get("transport", "tcp"))
        try:
            frame = reader.read()
        finally:
            reader.close()
        if frame is None:
            raise RuntimeError(f"Could not capture frame from {cfg['source']}")
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            raise RuntimeError("Failed to encode captured frame")
        return self.save_snapshot_bytes(stream_id, buf.tobytes())

    def get_frame_jpeg(self, stream_id: str) -> Optional[bytes]:
        with self.lock:
            worker = self.workers.get(stream_id)
            cfg = self.streams.get(stream_id)
        if worker and worker.is_running() and worker.last_jpeg is not None:
            return worker.last_jpeg
        if cfg and cfg.get("snapshot"):
            snap = Path(cfg["snapshot"])
            if snap.exists():
                return snap.read_bytes()
        return None


class AddStreamReq(BaseModel):
    name: str
    source: str
    transport: str = "tcp"
    fps: int = 10
    tracker: str = "botsort_cctv.yaml"
    two_stage: bool = True
    sliced: bool = False


class UpdateStreamReq(BaseModel):
    name: Optional[str] = None
    source: Optional[str] = None
    transport: Optional[str] = None
    fps: Optional[int] = None
    tracker: Optional[str] = None
    two_stage: Optional[bool] = None
    sliced: Optional[bool] = None
    zones: Optional[List[Dict[str, Any]]] = None
    lines: Optional[List[Dict[str, Any]]] = None
    services: Optional[Dict[str, Any]] = None


def create_app() -> FastAPI:
    cfg = load_settings()
    trk_cfg = cfg.get("tracking", {})
    shield_weights = _resolve_shield_weights()
    person_weights = _resolve_person_weights()
    coco_weights = _resolve_coco_person_weights()
    imgsz = int(trk_cfg.get("shield_imgsz", 640))
    device = resolve_device("")
    manager = StreamManager(
        shield_weights=shield_weights,
        person_weights=person_weights,
        coco_person_weights=coco_weights,
        imgsz=imgsz,
        device=device,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        manager.stop_all()

    app = FastAPI(title="PPE Face Shield Video Analytics Console", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "weights": shield_weights.name,
            "two_stage_ready": person_weights is not None,
            "imgsz": imgsz,
            "device": device,
        }

    @app.get("/api/streams")
    def list_streams() -> Dict[str, Any]:
        return {"streams": manager.list_streams()}

    @app.post("/api/streams")
    def add_stream(req: AddStreamReq) -> Dict[str, Any]:
        return {"stream": manager.add_stream(req.model_dump())}

    @app.put("/api/streams/{stream_id}")
    def update_stream(stream_id: str, req: UpdateStreamReq) -> Dict[str, Any]:
        try:
            updated = manager.update_stream(stream_id, req.model_dump(exclude_none=True))
            return {"stream": updated}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Stream not found") from exc

    @app.delete("/api/streams/{stream_id}")
    def delete_stream(stream_id: str) -> Dict[str, Any]:
        try:
            manager.delete_stream(stream_id)
            return {"deleted": stream_id}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Stream not found") from exc

    @app.post("/api/streams/{stream_id}/start")
    def start_stream(stream_id: str) -> Dict[str, Any]:
        try:
            manager.start_stream(stream_id)
            return {"status": "started", "stream_id": stream_id}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Stream not found") from exc

    @app.post("/api/streams/{stream_id}/stop")
    def stop_stream(stream_id: str) -> Dict[str, Any]:
        manager.stop_stream(stream_id)
        return {"status": "stopped", "stream_id": stream_id}

    @app.post("/api/streams/start_all")
    def start_all() -> Dict[str, Any]:
        manager.start_all()
        return {"status": "started_all"}

    @app.post("/api/streams/stop_all")
    def stop_all() -> Dict[str, Any]:
        manager.stop_all()
        return {"status": "stopped_all"}

    @app.post("/api/streams/{stream_id}/reset_counts")
    def reset_counts(stream_id: str) -> Dict[str, Any]:
        manager.reset_counts(stream_id)
        return {"status": "reset", "stream_id": stream_id}

    @app.post("/api/streams/{stream_id}/snapshot")
    async def upload_snapshot(stream_id: str, file: Optional[UploadFile] = File(default=None)) -> Dict[str, Any]:
        try:
            if file is not None:
                raw = await file.read()
                path = manager.save_snapshot_bytes(stream_id, raw)
            else:
                path = manager.capture_live_snapshot(stream_id)
            return {"snapshot": path}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Stream not found") from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/streams/{stream_id}/frame")
    def get_frame(stream_id: str) -> Response:
        jpeg = manager.get_frame_jpeg(stream_id)
        if jpeg is None:
            raise HTTPException(status_code=404, detail="No live frame or snapshot available")
        return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    return app


app = create_app()


def main() -> int:
    p = argparse.ArgumentParser(description="Run Face Shield PPE Video Analytics Console backend")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18091)
    args = p.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
