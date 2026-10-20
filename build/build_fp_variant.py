#!/usr/bin/env python3
"""Build a controlled non-quantized RKNN model for RK3566."""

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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", default="rk3566")
    args = parser.parse_args()
    onnx = args.onnx.resolve()
    output = args.output.resolve()
    if not onnx.is_file():
        raise FileNotFoundError(onnx)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    print("===== CONTROLLED NON-QUANTIZED BUILD =====", flush=True)
    print(f"target_platform : {args.target}", flush=True)
    print("mean_values     : [[0, 0, 0]]", flush=True)
    print("std_values      : [[255, 255, 255]]", flush=True)
    print(f"onnx_sha256     : {sha256(onnx)}", flush=True)
    rknn = RKNN(verbose=True)
    try:
        ret = rknn.config(
            mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform=args.target
        )
        if ret != 0:
            raise RuntimeError(f"config failed: {ret}")
        ret = rknn.load_onnx(model=str(onnx))
        if ret != 0:
            raise RuntimeError(f"load_onnx failed: {ret}")
        ret = rknn.build(do_quantization=False)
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
