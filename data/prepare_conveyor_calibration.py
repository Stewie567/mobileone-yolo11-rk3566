#!/usr/bin/env python3
"""Audit a YOLO dataset and select a diverse, deterministic calibration subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_stem(path: Path) -> str:
    return path.stem.split(".rf.", 1)[0]


def read_label(path: Path, num_classes: int) -> tuple[list[int], list[str]]:
    classes: list[int] = []
    errors: list[str] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{path}:{line_no}: expected 5 columns")
            continue
        try:
            cls = int(float(parts[0]))
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            errors.append(f"{path}:{line_no}: non-numeric label")
            continue
        if not 0 <= cls < num_classes:
            errors.append(f"{path}:{line_no}: class {cls} out of range")
        if any(not 0.0 <= x <= 1.0 for x in coords):
            errors.append(f"{path}:{line_no}: coordinate outside [0,1]")
        if coords[2] <= 0 or coords[3] <= 0:
            errors.append(f"{path}:{line_no}: non-positive box size")
        classes.append(cls)
    return classes, errors


def largest_remainder_quota(counts: dict[int, int], total: int) -> dict[int, int]:
    population = sum(counts.values())
    exact = {key: total * value / population for key, value in counts.items()}
    quota = {key: min(value, math.floor(exact[key])) for key, value in counts.items()}
    remaining = total - sum(quota.values())
    order = sorted(counts, key=lambda key: (exact[key] - quota[key], counts[key]), reverse=True)
    for key in order:
        if remaining == 0:
            break
        if quota[key] < counts[key]:
            quota[key] += 1
            remaining -= 1
    if remaining:
        raise RuntimeError("Unable to allocate calibration quotas")
    return quota


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    split_images: dict[str, list[Path]] = {}
    split_source_groups: dict[str, set[str]] = {}
    split_hashes: dict[str, dict[str, list[str]]] = {}
    split_box_counts: dict[str, Counter[int]] = {}
    split_image_presence: dict[str, Counter[int]] = {}
    errors: list[str] = []

    for split in ("train", "val", "test"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        labels = {p.stem: p for p in label_dir.glob("*.txt")}
        image_stems = {p.stem for p in images}
        errors.extend(f"missing label: {p}" for p in images if p.stem not in labels)
        errors.extend(f"missing image: {p}" for stem, p in labels.items() if stem not in image_stems)
        boxes: Counter[int] = Counter()
        presence: Counter[int] = Counter()
        hashes: dict[str, list[str]] = defaultdict(list)
        for image in images:
            classes, label_errors = read_label(labels[image.stem], args.num_classes)
            errors.extend(label_errors)
            boxes.update(classes)
            presence.update(set(classes))
            hashes[sha256(image)].append(image.name)
        split_images[split] = images
        split_source_groups[split] = {source_stem(p) for p in images}
        split_hashes[split] = dict(hashes)
        split_box_counts[split] = boxes
        split_image_presence[split] = presence

    exact_cross_split: list[dict[str, object]] = []
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        for digest in sorted(set(split_hashes[left]) & set(split_hashes[right])):
            exact_cross_split.append(
                {
                    "splits": [left, right],
                    "sha256": digest,
                    left: split_hashes[left][digest],
                    right: split_hashes[right][digest],
                }
            )

    train_label_dir = root / "labels" / "train"
    groups: dict[str, list[Path]] = defaultdict(list)
    for image in split_images["train"]:
        groups[source_stem(image)].append(image)
    if len(groups) < args.size:
        raise ValueError(f"Only {len(groups)} unique source groups for requested {args.size} samples")

    representatives: list[tuple[Path, set[int], Counter[int]]] = []
    for group_name in sorted(groups):
        variants = sorted(groups[group_name])
        image = variants[rng.randrange(len(variants))]
        classes, label_errors = read_label(train_label_dir / f"{image.stem}.txt", args.num_classes)
        errors.extend(label_errors)
        representatives.append((image, set(classes), Counter(classes)))

    if errors:
        (output / "dataset_errors.txt").write_text("\n".join(errors) + "\n", encoding="utf-8")
        raise RuntimeError(f"Dataset audit failed with {len(errors)} errors")

    group_presence = Counter()
    for _, present, _ in representatives:
        group_presence.update(present)

    strata: dict[int, list[tuple[Path, set[int], Counter[int]]]] = defaultdict(list)
    for item in representatives:
        _, present, _ = item
        if present:
            rarest = min(present, key=lambda cls: (group_presence[cls], cls))
        else:
            rarest = args.num_classes  # background-only stratum
        strata[rarest].append(item)
    quotas = largest_remainder_quota({key: len(value) for key, value in strata.items()}, args.size)

    selected: list[tuple[Path, set[int], Counter[int]]] = []
    for key in sorted(strata):
        candidates = list(strata[key])
        rng.shuffle(candidates)
        selected.extend(candidates[: quotas[key]])
    selected.sort(key=lambda item: item[0].name)
    if len(selected) != args.size or len({source_stem(item[0]) for item in selected}) != args.size:
        raise RuntimeError("Calibration selection is not unique by source group")

    manifest = output / f"calibration_{args.size}_seed{args.seed}_windows.txt"
    manifest.write_text("\n".join(str(item[0]) for item in selected) + "\n", encoding="utf-8")
    selected_boxes: Counter[int] = Counter()
    selected_presence: Counter[int] = Counter()
    for _, present, boxes in selected:
        selected_boxes.update(boxes)
        selected_presence.update(present)

    source_overlap = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(split_source_groups[left] & split_source_groups[right])
        source_overlap[f"{left}_{right}"] = {"count": len(overlap), "sample": overlap[:20]}

    audit = {
        "dataset_root": str(root),
        "num_classes": args.num_classes,
        "split_image_counts": {key: len(value) for key, value in split_images.items()},
        "split_unique_source_group_counts": {key: len(value) for key, value in split_source_groups.items()},
        "split_box_counts": {key: dict(sorted(value.items())) for key, value in split_box_counts.items()},
        "split_image_presence_counts": {
            key: dict(sorted(value.items())) for key, value in split_image_presence.items()
        },
        "source_group_overlap": source_overlap,
        "exact_cross_split_duplicate_groups": exact_cross_split,
        "calibration": {
            "source_split": "train",
            "strategy": "one variant per source group, stratified by rarest class presence",
            "seed": args.seed,
            "size": len(selected),
            "stratum_population": {str(key): len(value) for key, value in sorted(strata.items())},
            "stratum_quota": {str(key): value for key, value in sorted(quotas.items())},
            "box_counts": dict(sorted(selected_boxes.items())),
            "image_presence_counts": dict(sorted(selected_presence.items())),
            "unique_source_groups": len({source_stem(item[0]) for item in selected}),
            "manifest": str(manifest),
            "manifest_sha256": sha256(manifest),
        },
    }
    audit_path = output / "dataset_and_calibration_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
