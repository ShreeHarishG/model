#!/usr/bin/env python3
"""Create a portable standalone distribution folder (not zip by default) for face_shield_detection."""

from __future__ import annotations

import argparse
import shutil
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
    "outputs",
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
        if include_outputs and "outputs" in parts and not (parts & (EXCLUDED_DIRS - {"outputs"})):
            pass
        else:
            return False
    posix = rel.as_posix()
    if posix in EXCLUDED_FILES:
        return False
    if rel.name.startswith("_tmp_") or rel.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    return True


def collect_files(*, include_outputs: bool = False) -> list[Path]:
    return sorted(
        p
        for p in PROJECT_ROOT.rglob("*")
        if p.is_file() and should_include(p.relative_to(PROJECT_ROOT), include_outputs=include_outputs)
    )


def build_submission_folder(out_dir: Path, *, include_outputs: bool = False) -> tuple[int, float]:
    files = collect_files(include_outputs=include_outputs)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    for src in files:
        rel = src.relative_to(PROJECT_ROOT)
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        total_bytes += src.stat().st_size
    return len(files), round(total_bytes / (1024 * 1024), 2)


def build_submission_zip(out_zip: Path, *, include_outputs: bool = False) -> tuple[int, float]:
    files = collect_files(include_outputs=include_outputs)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src in files:
            arcname = (Path("face_shield_detection") / src.relative_to(PROJECT_ROOT)).as_posix()
            zf.write(src, arcname=arcname)
    tmp_zip.replace(out_zip)
    return len(files), round(out_zip.stat().st_size / (1024 * 1024), 2)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Package portable face_shield_detection submission folder")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT.parent / "face_shield_detection_submission",
        help="Target directory for standalone folder output (default: ../face_shield_detection_submission)",
    )
    p.add_argument(
        "--zip",
        action="store_true",
        help="Also emit a .zip archive alongside the standalone folder",
    )
    p.add_argument(
        "--include-outputs",
        action="store_true",
        help="Also include JSON evaluation reports from outputs/",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    count, size_mb = build_submission_folder(args.out_dir, include_outputs=args.include_outputs)
    print(f"[package] Copied {count} files ({size_mb:.2f} MB) -> {args.out_dir}")
    if args.zip:
        zpath = args.out_dir.with_suffix(".zip")
        zcount, zsize_mb = build_submission_zip(zpath, include_outputs=args.include_outputs)
        print(f"[package] Wrote {zcount} files -> {zpath} ({zsize_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
