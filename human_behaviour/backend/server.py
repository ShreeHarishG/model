#!/usr/bin/env python3
"""FastAPI backend for the Human Safety & Behaviour Console (HUM-01 .. HUM-05).

Supports RTSP streams, local video files, image folders, or webcams with
per-feature selectable modules: Hybrid Human Detection, BoT-SORT/ByteTrack Tracking,
Zone Intrusion, Directional Line Crossing, Man Down, Mobile Phone Usage, and
a pluggable Fall Detection weight slot (`models/fall_best.pt`).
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

_GPU_INFER_LOCK = threading.Lock()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.behaviour_engine import HumanBehaviourEngine  # noqa: E402
from src.common import IMG_EXTS, load_settings, resolve_device  # noqa: E402

STREAMS_CONFIG_PATH = PROJECT_ROOT / "config" / "streams.json"
SNAPSHOTS_DIR = PROJECT_ROOT / "outputs" / "snapshots"


def _fall_weights_available() -> bool:
    mdir = PROJECT_ROOT / "models"
    return ((mdir / "fall_down" / "model.safetensors").exists() and (mdir / "fall_down" / "config.json").exists()) or (mdir / "fall_best.pt").exists()


def _default_services() -> Dict[str, Any]:
    return {
        "human_detection": {"enabled": True, "conf": 0.35, "zones": []},
        "tracking": {"enabled": True},
        "man_down": {"enabled": True, "dwell_sec": 2.0},
        "mobile_phone": {"enabled": True, "conf": 0.32, "zones": [], "dwell_sec": 1.5},
        "zone_intrusion": {"enabled": True, "conf": 0.35, "zones": [], "dwell_sec": 1.0},
        "line_crossing": {"enabled": False, "conf": 0.35, "lines": []},
        "fall_detection": {"enabled": _fall_weights_available(), "conf": 0.68},
    }


def _default_streams() -> List[Dict[str, Any]]:
    svc1 = _default_services()
    svc1["zone_intrusion"]["zones"] = ["walkway-zone"]
    svc1["line_crossing"]["lines"] = ["entry-line"]
    return [
        {
            "id": "plant-floor-1",
            "name": "Plant Floor Cam 1",
            "source": "rtsp://admin:pass@192.168.1.64:554/Streaming/Channels/101",
            "transport": "tcp",
            "fps": 10,
            "tracker": "botsort_cctv.yaml",
            "sliced": True,
            "snapshot": None,
            "zones": [
                {
                    "id": "walkway-zone",
                    "name": "Prohibited Phone / Danger Zone",
                    "color": "#facc15",
                    "points": [[0.14, 0.20], [0.86, 0.20], [0.86, 0.88], [0.14, 0.88]],
                }
            ],
            "lines": [
                {
                    "id": "entry-line",
                    "name": "Gate Line",
                    "color": "#38bdf8",
                    "points": [[0.35, 0.20], [0.35, 0.88]],
                }
            ],
            "services": svc1,
        },
        {
            "id": "loading-bay-2",
            "name": "Loading Bay 2",
            "source": "rtsp://192.168.1.71:554/live/ch0",
            "transport": "tcp",
            "fps": 10,
            "tracker": "botsort_cctv.yaml",
            "sliced": True,
            "snapshot": None,
            "zones": [],
            "lines": [],
            "services": _default_services(),
        },
    ]


class _FrameReader:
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

    def read_with_status(self) -> tuple[Optional[np.ndarray], bool]:
        if self.images:
            img = cv2.imread(str(self.images[self.img_idx]))
            self.img_idx = (self.img_idx + 1) % len(self.images)
            return img, (self.img_idx == 0)
        if self.cap is None:
            return None, False
        ok, frame = self.cap.read()
        if not ok or frame is None:
            if self.is_file:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    return frame, True
            return None, False
        return frame, False

    def read(self) -> Optional[np.ndarray]:
        frame, _ = self.read_with_status()
        return frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def _empty_metrics() -> Dict[str, Any]:
    return {
        "active_people": 0,
        "active_man_down": 0,
        "active_phone": 0,
        "active_intruders": 0,
        "active_falls": 0,
        "unique_tracks": 0,
        "man_down_events_total": 0,
        "phone_events_total": 0,
        "intrusion_events_total": 0,
        "fall_events_total": 0,
        "total_in": 0,
        "total_out": 0,
        "recent_events": [],
    }


class StreamWorker:
    """Background capture + inference thread for a single camera/video stream."""

    def __init__(
        self,
        stream_id: str,
        manager: "StreamManager",
        models_dir: Path,
        cfg: Dict[str, Any],
        device: str,
    ) -> None:
        self.stream_id = stream_id
        self.manager = manager
        self.models_dir = models_dir
        self.cfg = cfg
        self.device = device
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.ai_thread: Optional[threading.Thread] = None
        self.engine: Optional[HumanBehaviourEngine] = None
        self.last_jpeg: Optional[bytes] = None
        self.frame_seq: int = 0
        self.last_metrics: Dict[str, Any] = _empty_metrics()
        self.measured_fps: float = 0.0
        self.last_error: Optional[str] = None
        self.lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending_frame: Optional[tuple[np.ndarray, float, int]] = None
        self._ai_wake = threading.Event()
        self._epoch: int = 0

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.last_error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self._ai_wake.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=3.0)
        if self.ai_thread and self.ai_thread.is_alive():
            self.ai_thread.join(timeout=3.0)
        self.thread = None
        self.ai_thread = None

    def is_running(self) -> bool:
        return bool(self.thread and self.thread.is_alive() and not self.stop_event.is_set())

    def reset_counts(self) -> None:
        with self.lock:
            if self.engine is not None:
                self.engine.reset_analytics()
            self.last_metrics = _empty_metrics()

    def _run_ai(self) -> None:
        while not self.stop_event.is_set():
            self._ai_wake.wait(timeout=0.5)
            self._ai_wake.clear()
            if self.stop_event.is_set():
                break
            with self._pending_lock:
                item = self._pending_frame
                self._pending_frame = None
            if item is None or self.engine is None:
                continue
            raw_frame, ts_wall, epoch = item
            scfg = self.manager.get_stream(self.stream_id)
            if scfg is None:
                break
            with _GPU_INFER_LOCK:
                if epoch != self._epoch or self.stop_event.is_set():
                    continue
                try:
                    _, metrics = self.engine.process_frame(
                        raw_frame, scfg, timestamp=ts_wall, fast_stride=True, render=False
                    )
                except Exception as exc:  # noqa: BLE001
                    self.last_error = str(exc)
                    continue
                if epoch != self._epoch:
                    self.engine.clear_live_overlay()
                    continue
            with self.lock:
                self.last_metrics = metrics

    def _run(self) -> None:
        scfg = self.manager.get_stream(self.stream_id)
        if scfg is None:
            return
        reader: Optional[_FrameReader] = None
        try:
            self.engine = HumanBehaviourEngine(
                models_dir=self.models_dir,
                cfg=self.cfg,
                tracker=scfg.get("tracker", "botsort_cctv.yaml"),
                device=self.device,
            )
            reader = _FrameReader(scfg["source"], scfg.get("transport", "tcp"))
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            self.stop_event.set()
            return

        self.ai_thread = threading.Thread(target=self._run_ai, daemon=True)
        self.ai_thread.start()

        try:
            while not self.stop_event.is_set():
                t0 = time.perf_counter()
                scfg = self.manager.get_stream(self.stream_id)
                if scfg is None:
                    break
                target_fps = max(1, min(30, int(scfg.get("fps", 10))))
                frame, looped = reader.read_with_status()
                if frame is None:
                    self.last_error = "Stream ended or frame read failed"
                    time.sleep(0.25)
                    continue

                now_wall = time.time()
                if looped:
                    self._epoch += 1
                    self.engine.clear_live_overlay()

                with self._pending_lock:
                    self._pending_frame = (frame, now_wall, self._epoch)
                self._ai_wake.set()

                annotated = self.engine.render_live_overlay(frame, scfg, now=now_wall)
                ah, aw = annotated.shape[:2]
                if aw > 960:
                    scale = 960.0 / float(aw)
                    preview = cv2.resize(annotated, (960, max(1, int(round(ah * scale)))), interpolation=cv2.INTER_LINEAR)
                else:
                    preview = annotated

                ok, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                dt = max(1e-4, time.perf_counter() - t0)
                with self.lock:
                    if ok:
                        self.last_jpeg = buf.tobytes()
                        self.frame_seq += 1
                    self.measured_fps = round(min(float(target_fps), 1.0 / dt), 1)
                    self.last_error = None

                sleep_for = (1.0 / target_fps) - (time.perf_counter() - t0)
                if sleep_for > 0:
                    time.sleep(sleep_for)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
        finally:
            self._ai_wake.set()
            if reader is not None:
                reader.close()


def _preload_transformers_cache() -> None:
    if _fall_weights_available():
        try:
            from transformers import AutoImageProcessor, AutoModelForObjectDetection  # noqa: F401
        except Exception:  # noqa: BLE001
            pass


class StreamManager:
    """Thread-safe stream config persistence and worker lifecycle manager."""

    def __init__(self, models_dir: Path, cfg: Dict[str, Any], device: str) -> None:
        self.models_dir = models_dir
        self.cfg = cfg
        self.device = device
        self.lock = threading.Lock()
        self.streams: Dict[str, Dict[str, Any]] = {}
        self.workers: Dict[str, StreamWorker] = {}
        self._load()
        threading.Thread(target=_preload_transformers_cache, daemon=True).start()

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
            for sid, scfg in self.streams.items():
                worker = self.workers.get(sid)
                running = worker.is_running() if worker else False
                metrics = worker.last_metrics if worker else _empty_metrics()
                fps_live = worker.measured_fps if worker else 0.0
                err = worker.last_error if worker else None
                out.append(
                    {
                        **scfg,
                        "running": running,
                        "measured_fps": fps_live,
                        "error": err,
                        "metrics": metrics,
                    }
                )
            return out

    def get_stream(self, stream_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            scfg = self.streams.get(stream_id)
            return json.loads(json.dumps(scfg)) if scfg is not None else None

    def add_stream(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sid = payload.get("id") or f"cam-{uuid.uuid4().hex[:8]}"
            scfg = {
                "id": sid,
                "name": payload["name"].strip(),
                "source": payload["source"].strip(),
                "transport": payload.get("transport", "tcp"),
                "fps": int(payload.get("fps", 10)),
                "tracker": payload.get("tracker", "botsort_cctv.yaml"),
                "sliced": bool(payload.get("sliced", True)),
                "snapshot": None,
                "zones": [],
                "lines": [],
                "services": _default_services(),
            }
            self.streams[sid] = scfg
            self._save()
            return scfg

    def update_stream(self, stream_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            if stream_id not in self.streams:
                raise KeyError(stream_id)
            cur = self.streams[stream_id]
            for key in ("name", "source", "transport", "fps", "tracker", "sliced", "zones", "lines", "services"):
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
                worker = StreamWorker(stream_id, self, self.models_dir, self.cfg, self.device)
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
        scfg = self.get_stream(stream_id)
        if scfg is None:
            raise KeyError(stream_id)
        reader = _FrameReader(scfg["source"], scfg.get("transport", "tcp"))
        try:
            frame = reader.read()
        finally:
            reader.close()
        if frame is None:
            raise RuntimeError(f"Could not capture frame from {scfg['source']}")
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            raise RuntimeError("Failed to encode captured frame")
        return self.save_snapshot_bytes(stream_id, buf.tobytes())

    def get_frame_jpeg(self, stream_id: str) -> Optional[bytes]:
        jpeg, _ = self.get_frame_jpeg_with_seq(stream_id)
        return jpeg

    def get_frame_jpeg_with_seq(self, stream_id: str) -> tuple[Optional[bytes], int]:
        with self.lock:
            worker = self.workers.get(stream_id)
            scfg = self.streams.get(stream_id)
        if worker and worker.is_running() and worker.last_jpeg is not None:
            return worker.last_jpeg, worker.frame_seq
        if scfg and scfg.get("snapshot"):
            snap = Path(scfg["snapshot"])
            if snap.exists():
                return snap.read_bytes(), 0
        return None, 0


class AddStreamReq(BaseModel):
    name: str
    source: str
    transport: str = "tcp"
    fps: int = 10
    tracker: str = "botsort_cctv.yaml"
    sliced: bool = True


class UpdateStreamReq(BaseModel):
    name: Optional[str] = None
    source: Optional[str] = None
    transport: Optional[str] = None
    fps: Optional[int] = None
    tracker: Optional[str] = None
    sliced: Optional[bool] = None
    zones: Optional[List[Dict[str, Any]]] = None
    lines: Optional[List[Dict[str, Any]]] = None
    services: Optional[Dict[str, Any]] = None


def create_app() -> FastAPI:
    cfg = load_settings()
    models_dir = PROJECT_ROOT / "models"
    device = resolve_device(str(cfg.get("inference", {}).get("device", "")))
    manager = StreamManager(models_dir=models_dir, cfg=cfg, device=device)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        manager.stop_all()

    app = FastAPI(title="Human Safety & Behaviour Console (HUM-01..05)", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        fall_hf_ready = (models_dir / "fall_down" / "model.safetensors").exists() and (models_dir / "fall_down" / "config.json").exists()
        fall_pt_ready = (models_dir / "fall_best.pt").exists()
        fall_name = "fall_down" if fall_hf_ready else ("fall_best.pt" if fall_pt_ready else None)
        loaded_models = sorted(p.name for p in models_dir.glob("*.pt")) + (["fall_down"] if fall_hf_ready else [])
        return {
            "status": "ok",
            "models": loaded_models,
            "fall_model_ready": bool(fall_hf_ready or fall_pt_ready),
            "fall_model_name": fall_name,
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
    def get_frame(stream_id: str, after: Optional[int] = None) -> Response:
        jpeg, seq = manager.get_frame_jpeg_with_seq(stream_id)
        if jpeg is None:
            raise HTTPException(status_code=404, detail="No live frame or snapshot available")
        if after is not None and seq > 0 and seq == after:
            return Response(status_code=204)
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store", "X-Frame-Seq": str(seq)},
        )

    return app


app = create_app()


def main() -> int:
    p = argparse.ArgumentParser(description="Run Human Safety & Behaviour Console backend")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18092)
    args = p.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
