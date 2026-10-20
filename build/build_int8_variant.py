#!/usr/bin/env python3
"""Build a strictly paired Normal or MMSE full-INT8 RKNN model."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from rknn.api import RKNN


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--algorithm", choices=("normal", "mmse"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, default=500)
    parser.add_argument("--target", default="rk3566")
    args = parser.parse_args()
    onnx = args.onnx.resolve()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    if not onnx.is_file() or not dataset.is_file():
        raise FileNotFoundError(f"onnx={onnx.exists()} dataset={dataset.exists()}")
    rows = [line.strip() for line in dataset.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(rows) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} calibration rows, got {len(rows)}")
    missing = []
    for row in rows:
        image = Path(row)
        if not image.is_absolute():
            image = dataset.parent / image
        if not image.is_file():
            missing.append(str(image))
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} calibration images: {missing[:5]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    print("===== CONTROLLED FULL-INT8 BUILD =====", flush=True)
    print(f"algorithm         : {args.algorithm}", flush=True)
    print("quantized_dtype   : w8a8", flush=True)
    print("quantized_method  : channel", flush=True)
    print(f"target_platform   : {args.target}", flush=True)
    print("mean_values       : [[0, 0, 0]]", flush=True)
    print("std_values        : [[255, 255, 255]]", flush=True)
    print(f"onnx_sha256       : {sha256(onnx)}", flush=True)
    print(f"dataset_sha256    : {sha256(dataset)}", flush=True)
    print(f"calibration_rows  : {len(rows)}", flush=True)

    runtime_dataset = output.with_suffix(".calibration.runtime.txt")
    runtime_dataset.write_text("\n".join(str((dataset.parent / row).resolve()) if not Path(row).is_absolute() else row for row in rows) + "\n", encoding="utf-8")
    rknn = RKNN(verbose=True)
    try:
        ret = rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            quantized_dtype="w8a8",
            quantized_algorithm=args.algorithm,
            quantized_method="channel",
            target_platform=args.target,
        )
        if ret != 0:
            raise RuntimeError(f"config failed: {ret}")
        ret = rknn.load_onnx(model=str(onnx))
        if ret != 0:
            raise RuntimeError(f"load_onnx failed: {ret}")
        ret = rknn.build(do_quantization=True, dataset=str(runtime_dataset))
        if ret != 0:
            raise RuntimeError(f"build failed: {ret}")
        ret = rknn.export_rknn(str(output))
        if ret != 0:
            raise RuntimeError(f"export failed: {ret}")
    finally:
        rknn.release()
    print(f"output_size_bytes : {output.stat().st_size}", flush=True)
    print(f"output_sha256     : {sha256(output)}", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
