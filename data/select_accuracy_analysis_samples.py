#!/usr/bin/env python3
"""Select a deterministic, class-covered subset for RKNN accuracy analysis."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-samples", type=int, default=35)
    parser.add_argument("--num-classes", type=int, default=7)
    parser.add_argument("--min-images-per-class", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_classes(label_path: Path, num_classes: int) -> set[int]:
    classes: set[int] = set()
    if not label_path.exists():
        return classes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        class_id = int(float(fields[0]))
        if not 0 <= class_id < num_classes:
            raise ValueError(f"Invalid class id {class_id} in {label_path}")
        classes.add(class_id)
    return classes


def main() -> None:
    args = parse_args()
    if args.num_samples < args.min_images_per_class:
        raise ValueError("num-samples must be >= min-images-per-class")
    if not args.images.is_dir() or not args.labels.is_dir():
        raise FileNotFoundError("images and labels must both be directories")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.output}. "
            "Choose a new directory to preserve reproducibility."
        )

    records: list[tuple[Path, Path, set[int]]] = []
    for image_path in sorted(args.images.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = args.labels / f"{image_path.stem}.txt"
        records.append(
            (image_path, label_path, read_classes(label_path, args.num_classes))
        )

    if args.num_samples > len(records):
        raise ValueError(
            f"Requested {args.num_samples} samples, but only {len(records)} images exist"
        )

    rng = random.Random(args.seed)
    candidates = records.copy()
    rng.shuffle(candidates)
    selected: list[tuple[Path, Path, set[int]]] = []
    coverage = [0] * args.num_classes

    while min(coverage) < args.min_images_per_class:
        best = max(
            candidates,
            key=lambda record: sum(
                1
                for class_id in record[2]
                if coverage[class_id] < args.min_images_per_class
            ),
        )
        gain = sum(
            1
            for class_id in best[2]
            if coverage[class_id] < args.min_images_per_class
        )
        if gain == 0:
            missing = [
                class_id
                for class_id, count in enumerate(coverage)
                if count < args.min_images_per_class
            ]
            raise RuntimeError(f"Cannot satisfy class coverage for classes: {missing}")
        selected.append(best)
        candidates.remove(best)
        for class_id in best[2]:
            coverage[class_id] += 1

    remaining_count = args.num_samples - len(selected)
    if remaining_count < 0:
        raise RuntimeError(
            "Class coverage requires more samples than num-samples; increase num-samples"
        )
    selected.extend(rng.sample(candidates, remaining_count))
    selected.sort(key=lambda record: record[0].name)

    output_images = args.output / "images"
    output_labels = args.output / "labels"
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    final_coverage = [0] * args.num_classes
    manifest_rows: list[tuple[str, str]] = []
    for image_path, label_path, classes in selected:
        shutil.copy2(image_path, output_images / image_path.name)
        if label_path.exists():
            shutil.copy2(label_path, output_labels / label_path.name)
        for class_id in classes:
            final_coverage[class_id] += 1
        manifest_rows.append((image_path.name, ",".join(map(str, sorted(classes)))))

    manifest_path = args.output / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "classes_present"])
        writer.writerows(manifest_rows)

    print(f"total source images: {len(records)}")
    print(f"selected images: {len(selected)}")
    print(f"seed: {args.seed}")
    for class_id, count in enumerate(final_coverage):
        print(f"class {class_id}: {count} selected images")
    print(f"output: {args.output.resolve()}")
    print(f"manifest: {manifest_path.resolve()}")


if __name__ == "__main__":
    main()
