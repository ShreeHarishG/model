"""Shared utilities and path helpers for the face_shield_detection project."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
BALANCED_DATASET_ROOT = (PROJECT_ROOT.parent / "_datasets" / "face_shield_balanced").resolve()
RAW_DATASET_ROOT = (PROJECT_ROOT.parent / "_datasets" / "face_shield").resolve()
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_dataset_root() -> Path:
    """Resolve the active face-shield dataset directory (prefers balanced pos+neg dataset)."""
    if BALANCED_DATASET_ROOT.exists():
        return BALANCED_DATASET_ROOT
    if RAW_DATASET_ROOT.exists():
        return RAW_DATASET_ROOT
    raise FileNotFoundError(
        f"Face shield dataset not found at {BALANCED_DATASET_ROOT} or {RAW_DATASET_ROOT}"
    )


def load_settings(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load YAML configuration for training, evaluation, and export."""
    path = Path(config_path) if config_path else DEFAULT_SETTINGS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def resolve_device(device: str = "") -> str:
    """Resolve CUDA GPU index when available, otherwise fall back to CPU."""
    requested = str(device).strip()
    if requested.lower() == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return requested if requested else "0"
    except ImportError:
        pass
    return "cpu"
