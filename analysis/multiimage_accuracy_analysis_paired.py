#!/usr/bin/env python3
"""Run RKNN accuracy_analysis over many images without retaining huge snapshots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import re
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

from rknn.api import RKNN


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
LINE_RE = re.compile(r"^\[([^\]]+)\]\s+(\S+)(.*)$")
NUMBER_RE = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:nan|inf)",
    re.IGNORECASE,
)
METRICS = ("entire_cos", "entire_euc", "single_cos", "single_euc")
FRONTEND_LAYERS = {
    "images",
    "images_int8",
    "conv2d",
    "silu",
    "conv2d_1",
    "relu",
    "conv2d_2",
    "relu_1",
    "conv2d_3",
    "relu_2",
    "conv2d_4",
    "relu_3",
    "conv2d_5",
    "relu_4",
    "conv2d_6",
    "relu_5",
    "conv2d_7",
    "relu_6",
    "conv2d_8",
    "relu_7",
    "conv2d_9",
    "silu_1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--onnx", type=Path, required=True
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--sample-root", type=Path, default=Path("./accuracy_analysis_samples_35_seed42")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("./multiimage_accuracy_results_seed42")
    )
    parser.add_argument(
        "--temp-dir", type=Path, default=Path("./snapshot_multiimage_tmp_current")
    )
    parser.add_argument("--minimum-free-gb", type=float, default=2.0)
    parser.add_argument("--quantized-method", choices=("channel", "layer"), default="channel")
    parser.add_argument(
        "--max-new-samples",
        type=int,
        default=0,
        help="Stop after this many newly analysed images; 0 means no limit",
    )
    parser.add_argument(
        "--quantized-algorithm",
        choices=("normal", "mmse"),
        required=True,
        help="RKNN quantization algorithm; make this explicit for paired experiments",
    )
    parser.add_argument(
        "--expected-dataset-rows",
        type=int,
        default=500,
        help="Abort if the calibration manifest does not have this many non-empty rows",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(path: Path, expected_rows: int) -> list[Path]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} calibration rows, found {len(lines)} in {path}"
        )
    resolved = [Path(line) if Path(line).is_absolute() else path.parent / line for line in lines]
    missing = [item for item in resolved if not item.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing calibration images; first missing path: {missing[0]}")
    return resolved


def read_manifest(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            result[row["image"]] = row.get("classes_present", "")
    return result


def parse_error_analysis(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = LINE_RE.match(line.strip())
        if not match:
            continue
        op_type, layer_name, remainder = match.groups()
        tokens = NUMBER_RE.findall(remainder)
        values: list[float | None] = [None, None, None, None]
        if len(tokens) >= 4:
            values = [float(token) for token in tokens[:4]]
        rows.append(
            {
                "node_order": len(rows),
                "op_type": op_type,
                "layer_name": layer_name,
                **dict(zip(METRICS, values)),
            }
        )
    if not rows:
        raise ValueError(f"No node rows parsed from {path}")
    return rows


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def valid(values: list[float | None]) -> list[float]:
    return [value for value in values if value is not None and math.isfinite(value)]


def summarize(values: list[float | None]) -> dict[str, float | int | str]:
    cleaned = valid(values)
    if not cleaned:
        return {
            "n": 0,
            "mean": "",
            "sd": "",
            "median": "",
            "q25": "",
            "q75": "",
            "min": "",
            "max": "",
        }
    return {
        "n": len(cleaned),
        "mean": statistics.fmean(cleaned),
        "sd": statistics.stdev(cleaned) if len(cleaned) >= 2 else 0.0,
        "median": statistics.median(cleaned),
        "q25": percentile(cleaned, 0.25),
        "q75": percentile(cleaned, 0.75),
        "min": min(cleaned),
        "max": max(cleaned),
    }


def write_aggregates(
    image_paths: list[Path], manifest: dict[str, str], raw_dir: Path, output_root: Path
) -> None:
    long_rows: list[dict[str, object]] = []
    grouped: dict[tuple[int, str, str], dict[str, list[float | None]]] = defaultdict(
        lambda: {metric: [] for metric in (*METRICS, "cos_gap")}
    )

    for sample_index, image_path in enumerate(image_paths, start=1):
        raw_path = raw_dir / f"{image_path.stem}_error_analysis.txt"
        if not raw_path.exists():
            continue
        for row in parse_error_analysis(raw_path):
            entire_cos = row["entire_cos"]
            single_cos = row["single_cos"]
            cos_gap = None
            if (
                isinstance(entire_cos, float)
                and isinstance(single_cos, float)
                and math.isfinite(entire_cos)
                and math.isfinite(single_cos)
            ):
                cos_gap = single_cos - entire_cos
            long_row = {
                "sample_index": sample_index,
                "image": image_path.name,
                "classes_present": manifest.get(image_path.name, ""),
                **row,
                "cos_gap": cos_gap,
            }
            long_rows.append(long_row)
            key = (int(row["node_order"]), str(row["op_type"]), str(row["layer_name"]))
            for metric in METRICS:
                grouped[key][metric].append(row[metric])
            grouped[key]["cos_gap"].append(cos_gap)

    long_path = output_root / "per_image_node_metrics.csv"
    long_fields = [
        "sample_index",
        "image",
        "classes_present",
        "node_order",
        "op_type",
        "layer_name",
        *METRICS,
        "cos_gap",
    ]
    with long_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=long_fields)
        writer.writeheader()
        writer.writerows(long_rows)

    stats_rows: list[dict[str, object]] = []
    for (node_order, op_type, layer_name), metrics in sorted(grouped.items()):
        stats_row: dict[str, object] = {
            "node_order": node_order,
            "op_type": op_type,
            "layer_name": layer_name,
        }
        for metric in (*METRICS, "cos_gap"):
            for stat_name, stat_value in summarize(metrics[metric]).items():
                stats_row[f"{metric}_{stat_name}"] = stat_value
        stats_rows.append(stats_row)

    stats_fields = ["node_order", "op_type", "layer_name"]
    for metric in (*METRICS, "cos_gap"):
        stats_fields.extend(
            f"{metric}_{stat}" for stat in ("n", "mean", "sd", "median", "q25", "q75", "min", "max")
        )

    stats_path = output_root / "node_statistics.csv"
    with stats_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=stats_fields)
        writer.writeheader()
        writer.writerows(stats_rows)

    frontend_path = output_root / "frontend_node_statistics.csv"
    with frontend_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=stats_fields)
        writer.writeheader()
        writer.writerows(row for row in stats_rows if row["layer_name"] in FRONTEND_LAYERS)

    print(f"Wrote: {long_path}")
    print(f"Wrote: {stats_path}")
    print(f"Wrote: {frontend_path}")


def main() -> None:
    args = parse_args()
    args.onnx = args.onnx.resolve()
    args.dataset = args.dataset.resolve()
    args.sample_root = args.sample_root.resolve()
    args.output_root = args.output_root.resolve()
    args.temp_dir = args.temp_dir.resolve()
    images_dir = args.sample_root / "images"
    manifest_path = args.sample_root / "manifest.csv"
    for required in (args.onnx, args.dataset, images_dir, manifest_path):
        if not required.exists():
            raise FileNotFoundError(required)

    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {images_dir}")

    calibration_paths = validate_dataset(args.dataset, args.expected_dataset_rows)

    args.output_root.mkdir(parents=True, exist_ok=True)
    raw_dir = args.output_root / "raw_error_analysis"
    raw_dir.mkdir(exist_ok=True)
    if args.temp_dir.exists():
        raise FileExistsError(
            f"Temporary directory already exists: {args.temp_dir}. "
            "Inspect it before removing or choose another --temp-dir."
        )

    free_gb = shutil.disk_usage(Path.cwd()).free / (1024**3)
    print(f"Images: {len(image_paths)}")
    print(f"Free disk: {free_gb:.2f} GiB")
    if free_gb < args.minimum_free_gb:
        raise RuntimeError(
            f"At least {args.minimum_free_gb:.2f} GiB free space is required"
        )

    try:
        toolkit_version = importlib.metadata.version("rknn-toolkit2")
    except importlib.metadata.PackageNotFoundError:
        toolkit_version = "unknown"
    run_config = {
        "quantized_algorithm": args.quantized_algorithm,
        "quantized_dtype": "w8a8",
        "quantized_method": args.quantized_method,
        "onnx": str(args.onnx),
        "onnx_sha256": sha256(args.onnx),
        "dataset": str(args.dataset),
        "dataset_rows": len(calibration_paths),
        "dataset_sha256": sha256(args.dataset),
        "sample_root": str(args.sample_root),
        "sample_count": len(image_paths),
        "manifest_sha256": sha256(manifest_path),
        "target_platform": "rk3566",
        "mean_values": [[0, 0, 0]],
        "std_values": [[255, 255, 255]],
        "rknn_toolkit2": toolkit_version,
    }
    config_path = args.output_root / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != run_config:
        raise RuntimeError("Existing analysis uses different inputs/config; choose a new output root")
    config_path.write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(run_config, ensure_ascii=False, indent=2))
    print(f"Wrote: {config_path}")

    manifest = read_manifest(manifest_path)
    rknn = RKNN(verbose=True)
    try:
        print("--> Config")
        rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform="rk3566",
            quantized_algorithm=args.quantized_algorithm,
            quantized_dtype="w8a8",
            quantized_method=args.quantized_method,
        )

        print("--> Load ONNX")
        ret = rknn.load_onnx(model=str(args.onnx))
        if ret != 0:
            raise RuntimeError(f"load_onnx failed: {ret}")

        print(f"--> Build INT8 once ({args.quantized_algorithm})")
        ret = rknn.build(do_quantization=True, dataset=str(args.dataset))
        if ret != 0:
            raise RuntimeError(f"build failed: {ret}")

        new_samples = 0
        for index, image_path in enumerate(image_paths, start=1):
            raw_path = raw_dir / f"{image_path.stem}_error_analysis.txt"
            if raw_path.exists():
                print(f"[{index:02d}/{len(image_paths)}] SKIP {image_path.name}")
                continue

            print(f"[{index:02d}/{len(image_paths)}] ANALYZE {image_path.name}")
            ret = rknn.accuracy_analysis(
                inputs=[str(image_path)], output_dir=str(args.temp_dir)
            )
            if ret != 0:
                raise RuntimeError(f"accuracy_analysis failed for {image_path}: {ret}")

            source = args.temp_dir / "error_analysis.txt"
            if not source.exists():
                raise FileNotFoundError(source)
            parse_error_analysis(source)
            staging = raw_path.with_suffix(raw_path.suffix + ".tmp")
            shutil.copy2(source, staging)
            staging.replace(raw_path)
            shutil.rmtree(args.temp_dir)
            print(f"[{index:02d}/{len(image_paths)}] SAVED {raw_path.name}")
            new_samples += 1
            if args.max_new_samples > 0 and new_samples >= args.max_new_samples:
                print(f"Reached --max-new-samples={args.max_new_samples}")
                break

        write_aggregates(image_paths, manifest, raw_dir, args.output_root)
        completed = sum(
            (raw_dir / f"{image_path.stem}_error_analysis.txt").exists()
            for image_path in image_paths
        )
        print(f"Completed samples: {completed}/{len(image_paths)}")
    finally:
        rknn.release()


if __name__ == "__main__":
    main()
