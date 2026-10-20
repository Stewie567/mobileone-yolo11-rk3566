#!/usr/bin/env python3
"""Select a deterministic, class-aware, source-group-unique validation subset."""

from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def source_stem(path: Path) -> str:
    return path.stem.split(".rf.", 1)[0]


def classes_in(label: Path, num_classes: int) -> tuple[set[int], Counter[int]]:
    values = [int(float(line.split()[0])) for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(value < 0 or value >= num_classes for value in values):
        raise ValueError(f"Class outside [0,{num_classes - 1}] in {label}")
    return set(values), Counter(values)


def quotas(counts: dict[int, int], total: int) -> dict[int, int]:
    population = sum(counts.values())
    exact = {key: total * value / population for key, value in counts.items()}
    result = {key: min(value, math.floor(exact[key])) for key, value in counts.items()}
    for key in sorted(counts, key=lambda item: (exact[item] - result[item], counts[item]), reverse=True):
        if sum(result.values()) == total:
            break
        if result[key] < counts[key]:
            result[key] += 1
    if sum(result.values()) != total:
        raise RuntimeError("Unable to allocate subset quotas")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--size", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-classes", type=int, default=4)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    image_dir = root / "images" / args.split
    label_dir = root / "labels" / args.split
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    (output / "images").mkdir(parents=True)

    rng = random.Random(args.seed)
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(image_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            groups[source_stem(path)].append(path)
    if len(groups) < args.size:
        raise ValueError(f"Only {len(groups)} source groups for {args.size} requested samples")

    representatives: list[tuple[Path, set[int], Counter[int]]] = []
    for group in sorted(groups):
        variants = sorted(groups[group])
        image = variants[rng.randrange(len(variants))]
        present, boxes = classes_in(label_dir / f"{image.stem}.txt", args.num_classes)
        representatives.append((image, present, boxes))

    presence = Counter()
    for _, present, _ in representatives:
        presence.update(present)
    strata: dict[int, list[tuple[Path, set[int], Counter[int]]]] = defaultdict(list)
    for item in representatives:
        rarest = min(item[1], key=lambda cls: (presence[cls], cls)) if item[1] else args.num_classes
        strata[rarest].append(item)
    allocation = quotas({key: len(value) for key, value in strata.items()}, args.size)
    selected: list[tuple[Path, set[int], Counter[int]]] = []
    for key in sorted(strata):
        candidates = list(strata[key])
        rng.shuffle(candidates)
        selected.extend(candidates[: allocation[key]])
    selected.sort(key=lambda item: item[0].name)

    rows = []
    for image, present, boxes in selected:
        shutil.copy2(image, output / "images" / image.name)
        rows.append(
            {
                "image": image.name,
                "source_group": source_stem(image),
                "classes_present": ",".join(map(str, sorted(present))),
                "box_counts": ",".join(f"{key}:{value}" for key, value in sorted(boxes.items())),
            }
        )
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"selected={len(rows)} unique_source_groups={len({row['source_group'] for row in rows})}")
    print(f"stratum_population={dict(sorted((key, len(value)) for key, value in strata.items()))}")
    print(f"stratum_quota={dict(sorted(allocation.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
