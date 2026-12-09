"""Shared utilities and path helpers for the human_detection project."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_DATASET_ROOT = (PROJECT_ROOT.parent / "_datasets" / "widerperson_human").resolve()
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_dataset_root() -> Path:
    """Resolve the external dataset directory (outside human_detection for clean submission)."""
    if DEFAULT_DATASET_ROOT.exists():
        return DEFAULT_DATASET_ROOT
    return PROJECT_ROOT


def load_settings(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load project YAML configuration."""
    path = Path(config_path) if config_path else DEFAULT_SETTINGS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def resolve_device(device: str = "") -> str:
    """Resolve '0' for CUDA GPU if available, otherwise 'cpu'."""
    requested = str(device).strip()
    if requested:
        if requested.lower() == "cpu":
            return "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                return requested
        except ImportError:
            pass
        return "cpu"

    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
