#!/usr/bin/env python3
"""Train Ultralytics YOLO11 on WiderPerson for long-distance CCTV human (`person`) detection."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import PROJECT_ROOT, load_settings, resolve_device  # noqa: E402


def _parse_batch_arg(raw: str) -> Union[int, float]:
    val = float(raw)
    if 0.0 < val <= 1.0:
        return val
    return int(round(val))


def _read_best_epoch_metrics(results_csv: Path) -> Dict[str, Any]:
    """Parse final/best metrics from Ultralytics results.csv."""
    if not results_csv.exists():
        return {}
    with results_csv.open("r", encoding="utf-8", newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
    if not rows:
        return {}

    def _to_float(val: Any) -> float:
        try:
            return float(val)
        except (TypeError, ValueError):
            return 0.0

    best_row = max(rows, key=lambda r: _to_float(r.get("metrics/mAP50-95(B)")))
    return {
        "epochs_completed": len(rows),
        "best_epoch": int(_to_float(best_row.get("epoch"))),
        "precision": round(_to_float(best_row.get("metrics/precision(B)")), 4),
        "recall": round(_to_float(best_row.get("metrics/recall(B)")), 4),
        "mAP50": round(_to_float(best_row.get("metrics/mAP50(B)")), 4),
        "mAP50_95": round(_to_float(best_row.get("metrics/mAP50-95(B)")), 4),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    cfg = load_settings().get("training", {})
    p = argparse.ArgumentParser(description="Train YOLO11 for CCTV human detection (RTX 4050 tuned)")
    p.add_argument("--model", type=str, default=str(cfg.get("base_model", "yolo11n.pt")))
    p.add_argument("--data", type=Path, default=PROJECT_ROOT / "data.yaml")
    p.add_argument("--epochs", type=int, default=int(cfg.get("epochs", 40)))
    p.add_argument("--patience", type=int, default=int(cfg.get("patience", 10)))
    p.add_argument("--imgsz", type=int, default=int(cfg.get("imgsz", 960)))
    p.add_argument(
        "--batch",
        type=str,
        default=str(cfg.get("batch", 0.85)),
        help="Integer batch size (e.g. 12) or VRAM fraction in (0, 1] (e.g. 0.85 for AutoBatch)",
    )
    p.add_argument("--workers", type=int, default=int(cfg.get("workers", 4)))
    p.add_argument("--lr0", type=float, default=float(cfg.get("lr0", 0.005)))
    p.add_argument("--lrf", type=float, default=float(cfg.get("lrf", 0.01)))
    p.add_argument("--weight-decay", type=float, default=float(cfg.get("weight_decay", 0.0005)))
    p.add_argument("--device", type=str, default=str(cfg.get("device", "0")))
    p.add_argument("--name", type=str, default=str(cfg.get("run_name", "yolo11n_widerperson_cctv_960")))
    p.add_argument("--fraction", type=float, default=1.0, help="Fraction of train set to use (e.g. 0.1 for smoke check)")
    p.add_argument("--resume", action="store_true", help="Resume from runs/detect/<name>/weights/last.pt")
    p.add_argument("--cache", action="store_true", default=bool(cfg.get("cache", False)))
    p.add_argument("--no-amp", action="store_true", help="Disable AMP mixed precision")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found at {args.data}. Run scripts/prepare_widerperson_human.py first."
        )

    import torch
    from ultralytics import YOLO

    cfg = load_settings().get("training", {})
    batch_val = _parse_batch_arg(args.batch)
    dev = resolve_device(args.device)
    if dev != "cpu" and torch.cuda.is_available():
        # Ultralytics AutoBatch requires cudnn.benchmark=False; only enable for explicit integer batch sizes
        if isinstance(batch_val, int):
            torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"[cuda] Using GPU device={dev}: {gpu_name} ({total_vram_gb} GB VRAM)")
    else:
        gpu_name = "cpu"
        total_vram_gb = 0.0
        print("[cuda] Warning: CUDA not available, falling back to CPU.")

    run_dir = PROJECT_ROOT / "runs" / "detect" / args.name
    pretrained_dir = PROJECT_ROOT / "models" / "pretrained"
    pretrained_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        resume_ckpt = run_dir / "weights" / "last.pt"
        if not resume_ckpt.exists():
            raise FileNotFoundError(f"Cannot resume; checkpoint missing: {resume_ckpt}")
        model = YOLO(str(resume_ckpt))
    else:
        model_arg = Path(args.model)
        weights_ref = (
            str(pretrained_dir / model_arg.name)
            if not model_arg.is_absolute() and not model_arg.exists()
            else str(model_arg)
        )
        prev_cwd = Path.cwd()
        os.chdir(pretrained_dir)
        try:
            model = YOLO(weights_ref)
        finally:
            os.chdir(prev_cwd)

    print(
        f"[train] model={args.model} | imgsz={args.imgsz} | batch={batch_val} | "
        f"epochs={args.epochs} | fraction={args.fraction} | workers={args.workers}"
    )

    t0 = time.perf_counter()
    if args.resume:
        model.train(resume=True)
    else:
        model.train(
            data=str(args.data.resolve()),
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=batch_val,
            workers=args.workers,
            amp=not args.no_amp,
            cache=args.cache,
            fraction=args.fraction,
            lr0=args.lr0,
            lrf=args.lrf,
            cos_lr=bool(cfg.get("cos_lr", True)),
            weight_decay=args.weight_decay,
            mosaic=float(cfg.get("mosaic", 1.0)),
            close_mosaic=int(cfg.get("close_mosaic", 10)),
            scale=float(cfg.get("scale", 0.6)),
            translate=float(cfg.get("translate", 0.1)),
            degrees=float(cfg.get("degrees", 5.0)),
            perspective=float(cfg.get("perspective", 0.0005)),
            fliplr=float(cfg.get("fliplr", 0.5)),
            erasing=float(cfg.get("erasing", 0.2)),
            hsv_h=float(cfg.get("hsv_h", 0.015)),
            hsv_s=float(cfg.get("hsv_s", 0.6)),
            hsv_v=float(cfg.get("hsv_v", 0.4)),
            max_det=int(cfg.get("max_det", 300)),
            single_cls=True,
            device=dev,
            project=str(PROJECT_ROOT / "runs" / "detect"),
            name=args.name,
            exist_ok=True,
            pretrained=True,
        )
    elapsed_sec = round(time.perf_counter() - t0, 1)

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if dev != "cpu" and torch.cuda.is_available()
        else 0.0
    )

    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    if not best_pt.exists():
        raise RuntimeError(f"Training completed without producing {best_pt}")

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    dst_best = models_dir / "best.pt"
    dst_last = models_dir / "last.pt"
    shutil.copy2(best_pt, dst_best)
    if last_pt.exists():
        shutil.copy2(last_pt, dst_last)

    val_summary = _read_best_epoch_metrics(run_dir / "results.csv")
    metadata = {
        "task": "human_detection_cctv",
        "classes": {0: "person"},
        "base_model": args.model,
        "data_yaml": str(args.data.resolve()),
        "run_dir": str(run_dir.resolve()),
        "best_weights": str(dst_best.resolve()),
        "imgsz": args.imgsz,
        "epochs_requested": args.epochs,
        "batch_config": batch_val,
        "fraction": args.fraction,
        "device": dev,
        "gpu_name": gpu_name,
        "total_vram_gb": total_vram_gb,
        "peak_allocated_vram_gb": peak_vram_gb,
        "training_seconds": elapsed_sec,
        "val_metrics": val_summary,
    }
    meta_path = models_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\n[train] Finished in {elapsed_sec:.1f}s | peak_vram={peak_vram_gb} GB / {total_vram_gb} GB")
    print(f"  Best weights : {dst_best}")
    print(f"  Metadata     : {meta_path}")
    if val_summary:
        print(
            f"  Best Val     : epoch={val_summary['best_epoch']} | "
            f"mAP@50={val_summary['mAP50']:.4f} | mAP@50-95={val_summary['mAP50_95']:.4f} | "
            f"P={val_summary['precision']:.4f} | R={val_summary['recall']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
