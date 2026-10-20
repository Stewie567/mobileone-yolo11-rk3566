#!/usr/bin/env python3
"""Create a deterministic, class-balanced NEU-DET calibration subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    images_dir = root / "images" / "train"
    labels_dir = root / "labels" / "train"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError("Expected images/train and labels/train")

    groups: dict[str, list[Path]] = {}
    for image in sorted(images_dir.iterdir()):
        if image.is_file() and image.suffix.lower() in IMAGE_EXTS:
            group = image.stem.rsplit("_", 1)[0]
            groups.setdefault(group, []).append(image)
    if not groups:
        raise RuntimeError("No training images found")

    names = sorted(groups)
    base, remainder = divmod(args.size, len(names))
    rng = random.Random(args.seed)
    selected: list[Path] = []
    quotas: dict[str, int] = {}
    for index, name in enumerate(names):
        quota = base + (1 if index < remainder else 0)
        quotas[name] = quota
        if len(groups[name]) < quota:
            raise ValueError(f"Class {name} has only {len(groups[name])} images, needs {quota}")
        selected.extend(rng.sample(groups[name], quota))
    selected.sort(key=lambda path: path.name)

    missing_labels = [str(path) for path in selected if not (labels_dir / f"{path.stem}.txt").is_file()]
    if missing_labels:
        raise FileNotFoundError(f"Missing labels for {len(missing_labels)} selected images")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Store Windows absolute paths for audit; the WSL upload step rewrites these to Linux-local paths.
    args.output.write_text("\n".join(str(path) for path in selected) + "\n", encoding="utf-8")

    box_counts: Counter[int] = Counter()
    for image in selected:
        for line in (labels_dir / f"{image.stem}.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                box_counts[int(float(line.split()[0]))] += 1
    audit = {
        "dataset_root": str(root),
        "source_split": "train",
        "seed": args.seed,
        "size": len(selected),
        "image_quota_by_filename_class": quotas,
        "box_count_by_label_class": dict(sorted(box_counts.items())),
        "manifest": str(args.output.resolve()),
        "manifest_sha256": sha256(args.output),
        "first_images": [path.name for path in selected[:10]],
    }
    args.audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
