"""Shared utilities and config/device resolution for human_behaviour."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_settings(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load YAML configuration for Human Safety & Behaviour modules."""
    path = Path(config_path) if config_path else DEFAULT_SETTINGS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def resolve_device(device: str = "") -> str:
    """Resolve CUDA GPU index when available, otherwise return 'cpu'."""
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
