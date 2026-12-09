#!/usr/bin/env python3
"""Create a portable distribution zip for human_detection (models + desktop + runtime scripts)."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from typing import Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import PROJECT_ROOT  # noqa: E402

EXCLUDED_DIRS = {
    ".venv",
    "venv",
    "node_modules",
    "runs",
    "__pycache__",
    "pretrained",
    "train",
    "valid",
    "test",
    "backups",
}

EXCLUDED_FILES = {
    "models/last.pt",
    "config/streams.json",
}

EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".cache",
    ".mp4",
    ".avi",
    ".mkv",
    ".tfenc",
}


def should_include(rel: Path, *, include_outputs: bool = False) -> bool:
    parts = set(rel.parts)
    if parts & EXCLUDED_DIRS:
        return False
    if not include_outputs and "outputs" in parts:
        return False
    posix = rel.as_posix()
    if posix in EXCLUDED_FILES:
        return False
    if rel.name.startswith("_tmp_") or rel.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    return True


def build_submission_zip(out_zip: Path, *, include_outputs: bool = False) -> int:
    files = sorted(
        p
        for p in PROJECT_ROOT.rglob("*")
        if p.is_file() and should_include(p.relative_to(PROJECT_ROOT), include_outputs=include_outputs)
    )
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in files:
            arcname = (Path("human_detection") / path.relative_to(PROJECT_ROOT)).as_posix()
            zf.write(path, arcname=arcname)
    tmp_zip.replace(out_zip)
    return len(files)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Package portable human_detection distribution archive")
    p.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT.parent / "human_detection_submission.zip",
    )
    p.add_argument(
        "--include-outputs",
        action="store_true",
        help="Also include JSON evaluation reports and comparison keyframes from outputs/",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    count = build_submission_zip(args.out, include_outputs=args.include_outputs)
    size_mb = round(args.out.stat().st_size / (1024 * 1024), 2)
    print(f"[package] Wrote {count} files -> {args.out} ({size_mb} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
