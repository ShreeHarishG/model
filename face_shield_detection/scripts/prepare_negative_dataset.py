#!/usr/bin/env python3
"""Build a balanced Face Shield dataset combining positive shields with bare-face & human-ROI negatives.

Sources (read-only):
  1. Positive samples: _datasets/face_shield/{train,valid,test}
  2. Bare face negatives: _datasets/Faces/Faces/*.jpg (identity-split across train/valid/test)
  3. Human-head negatives (Original Images): _datasets/Original Images/Original Images/*/*.jpg
     -> runs human_detection/models/best.pt to find people and crop their upper-body/head ROI
  4. Human-head negatives (WiderPerson CCTV/street): _datasets/widerperson_human/{train,valid,test}/images
     -> runs human_detection/models/best.pt to extract realistic worker/pedestrian head/torso crops

Outputs:
  - _datasets/face_shield_balanced/{train,valid,test}/{images,labels}
  - _datasets/face_shield_balanced/data.yaml
  - updates face_shield_detection/data.yaml -> _datasets/face_shield_balanced
  - outputs/dataset_balance_audit.json
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for p in (str(PROJECT_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import IMG_EXTS, resolve_device  # noqa: E402
from src.detector import compute_upper_body_roi  # noqa: E402


SPLIT_NEG_QUOTAS: Dict[str, Dict[str, int]] = {
    "train": {"faces": 240, "orig_crops": 220, "wider_crops": 200},
    "valid": {"faces": 75, "orig_crops": 60, "wider_crops": 60},
    "test": {"faces": 40, "orig_crops": 35, "wider_crops": 30},
}


def _copy_positive_split(src_split: Path, dst_split: Path) -> int:
    img_in = src_split / "images"
    lbl_in = src_split / "labels"
    img_out = dst_split / "images"
    lbl_out = dst_split / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    count = 0
    for img_p in sorted(img_in.iterdir()):
        if not img_p.is_file() or img_p.suffix.lower() not in IMG_EXTS:
            continue
        lbl_p = lbl_in / f"{img_p.stem}.txt"
        shutil.copy2(img_p, img_out / img_p.name)
        if lbl_p.exists():
            shutil.copy2(lbl_p, lbl_out / lbl_p.name)
        else:
            (lbl_out / f"{img_p.stem}.txt").write_text("", encoding="utf-8")
        count += 1
    return count


def _save_negative_image(img_bgr: Any, dst_split: Path, stem: str) -> None:
    cv2.imwrite(str(dst_split / "images" / f"{stem}.jpg"), img_bgr)
    (dst_split / "labels" / f"{stem}.txt").write_text("", encoding="utf-8")


def _extract_human_head_crops(
    person_model: Any,
    img_paths: List[Path],
    target_count: int,
    dst_split: Path,
    prefix: str,
    *,
    device: str,
    seed: int = 42,
) -> int:
    """Detect humans with human_detection weights and save padded upper-body/head negative crops."""
    rng = random.Random(seed)
    candidates = list(img_paths)
    rng.shuffle(candidates)

    saved = 0
    batch_size = 16
    for start in range(0, len(candidates), batch_size):
        if saved >= target_count:
            break
        batch_paths = candidates[start : start + batch_size]
        imgs = []
        valid_paths = []
        for p in batch_paths:
            im = cv2.imread(str(p))
            if im is not None:
                imgs.append(im)
                valid_paths.append(p)
        if not imgs:
            continue

        results = person_model.predict(
            imgs,
            imgsz=640,
            conf=0.40,
            iou=0.45,
            device=device,
            verbose=False,
        )
        for im, res in zip(imgs, results):
            if saved >= target_count:
                break
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                continue
            h, w = im.shape[:2]
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            order = confs.argsort()[::-1]
            for idx in order[:2]:
                px1, py1, px2, py2 = [float(v) for v in xyxy[idx]]
                if (px2 - px1) < 40 or (py2 - py1) < 60:
                    continue
                roi = compute_upper_body_roi(px1, py1, px2, py2, w, h)
                if roi is None:
                    continue
                rx1, ry1, rx2, ry2 = roi
                crop = im[ry1:ry2, rx1:rx2]
                if min(crop.shape[:2]) < 48:
                    continue
                _save_negative_image(crop, dst_split, f"neg_{prefix}_{saved:05d}")
                saved += 1
                break
    return saved


def _identity_split_people(orig_root: Path, seed: int = 42) -> Dict[str, List[str]]:
    """Group Faces / Original Images by person name so identities never leak across splits."""
    people = sorted(d.name for d in orig_root.iterdir() if d.is_dir())
    rng = random.Random(seed)
    rng.shuffle(people)
    n = len(people)
    n_train = max(1, int(round(0.68 * n)))
    n_val = max(1, int(round(0.19 * n)))
    return {
        "train": people[:n_train],
        "valid": people[n_train : n_train + n_val],
        "test": people[n_train + n_val :],
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ds_root = PROJECT_ROOT.parent / "_datasets"
    p = argparse.ArgumentParser(description="Prepare balanced Face Shield dataset with human-ROI & bare-face negatives")
    p.add_argument("--face-shield-dir", type=Path, default=ds_root / "face_shield")
    p.add_argument("--faces-dir", type=Path, default=ds_root / "Faces" / "Faces")
    p.add_argument("--orig-dir", type=Path, default=ds_root / "Original Images" / "Original Images")
    p.add_argument("--wider-dir", type=Path, default=ds_root / "widerperson_human")
    p.add_argument(
        "--person-weights",
        type=Path,
        default=PROJECT_ROOT.parent / "human_detection" / "models" / "best.pt",
    )
    p.add_argument("--out-dataset", type=Path, default=ds_root / "face_shield_balanced")
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.face_shield_dir.exists():
        raise FileNotFoundError(f"Missing face_shield dataset: {args.face_shield_dir}")
    if not args.person_weights.exists():
        raise FileNotFoundError(f"Missing human detector weights: {args.person_weights}")

    from ultralytics import YOLO

    dev = resolve_device(args.device)
    person_model = YOLO(str(args.person_weights), task="detect")

    if args.out_dataset.exists():
        shutil.rmtree(args.out_dataset)
    args.out_dataset.mkdir(parents=True, exist_ok=True)

    id_splits = _identity_split_people(args.orig_dir, seed=args.seed) if args.orig_dir.exists() else {"train": [], "valid": [], "test": []}
    rng = random.Random(args.seed)
    summary: Dict[str, Any] = {"out_dataset": str(args.out_dataset), "person_weights": str(args.person_weights), "splits": {}}

    for split in ("train", "valid", "test"):
        dst_split = args.out_dataset / split
        pos_cnt = _copy_positive_split(args.face_shield_dir / split, dst_split)
        quotas = SPLIT_NEG_QUOTAS[split]
        allowed_people = set(id_splits.get(split, []))

        # 1. Bare faces from Faces/Faces (grouped by person prefix before '_' to prevent leakage)
        faces_cnt = 0
        if args.faces_dir.exists():
            face_imgs = [
                p for p in sorted(args.faces_dir.iterdir())
                if p.is_file() and p.suffix.lower() in IMG_EXTS and (not allowed_people or p.name.rsplit("_", 1)[0] in allowed_people)
            ]
            rng.shuffle(face_imgs)
            for fp in face_imgs[: quotas["faces"]]:
                im = cv2.imread(str(fp))
                if im is not None:
                    _save_negative_image(im, dst_split, f"neg_face_{faces_cnt:05d}")
                    faces_cnt += 1

        # 2. Human upper-body/head crops from Original Images via human_detection/models/best.pt
        orig_imgs: List[Path] = []
        if args.orig_dir.exists():
            for person_name in sorted(allowed_people):
                pdir = args.orig_dir / person_name
                if pdir.is_dir():
                    orig_imgs.extend([p for p in pdir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
        orig_cnt = _extract_human_head_crops(
            person_model,
            orig_imgs,
            quotas["orig_crops"],
            dst_split,
            "orig_head",
            device=dev,
            seed=args.seed,
        )

        # 3. Real CCTV/street worker upper-body crops from WiderPerson via human_detection/models/best.pt
        wider_imgs: List[Path] = []
        wider_img_dir = args.wider_dir / split / "images"
        if wider_img_dir.exists():
            wider_imgs = [p for p in sorted(wider_img_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMG_EXTS]
        wider_cnt = _extract_human_head_crops(
            person_model,
            wider_imgs,
            quotas["wider_crops"],
            dst_split,
            "wider_head",
            device=dev,
            seed=args.seed + 1,
        )

        neg_total = faces_cnt + orig_cnt + wider_cnt
        summary["splits"][split] = {
            "positive_images": pos_cnt,
            "negative_faces": faces_cnt,
            "negative_orig_human_heads": orig_cnt,
            "negative_wider_human_heads": wider_cnt,
            "negative_total": neg_total,
            "total_images": pos_cnt + neg_total,
        }
        print(
            f"[prep] {split:5s}: pos={pos_cnt} | neg={neg_total} "
            f"(faces={faces_cnt}, orig_heads={orig_cnt}, wider_heads={wider_cnt})"
        )

    yaml_text = (
        f"path: {args.out_dataset.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "nc: 1\n"
        "names:\n"
        "  0: Face Shield\n"
        "source_dataset: face_shield + Faces + OriginalImages(human_head) + WiderPerson(human_head)\n"
    )
    (args.out_dataset / "data.yaml").write_text(yaml_text, encoding="utf-8")
    (PROJECT_ROOT / "data.yaml").write_text(yaml_text, encoding="utf-8")

    audit_path = PROJECT_ROOT / "outputs" / "dataset_balance_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[prep] Balanced dataset ready -> {args.out_dataset}")
    print(f"[prep] Updated {PROJECT_ROOT / 'data.yaml'} and wrote {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
