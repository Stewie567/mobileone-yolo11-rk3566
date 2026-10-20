#!/usr/bin/env python3
"""Collect RKNN per-operator performance for one prebuilt model on an RK3566.

Run this script once for Hybrid-5 and once for Hybrid-6, redirecting each run to
its own log.  The model is not rebuilt, so the original quantization boundary is
preserved.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from rknn.api import RKNN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--target", default="rk3566")
    parser.add_argument(
        "--device-id",
        default=None,
        help="Device identifier shown by RKNN.list_devices(); omit for one board.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(args.model)
    if not args.image.is_file():
        raise FileNotFoundError(args.image)

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"OpenCV cannot read image: {args.image}")
    if image.shape[:2] != (640, 640):
        image = cv2.resize(image, (640, 640), interpolation=cv2.INTER_LINEAR)
    image = np.expand_dims(image, axis=0)

    rknn = RKNN(verbose=True)
    try:
        print(f"MODEL: {args.model.resolve()}", flush=True)
        print(f"IMAGE: {args.image.resolve()}", flush=True)
        print("--> Load RKNN", flush=True)
        ret = rknn.load_rknn(str(args.model))
        if ret != 0:
            raise RuntimeError(f"load_rknn failed: {ret}")

        print("--> List devices", flush=True)
        rknn.list_devices()

        print("--> Init device runtime (profiling mode)", flush=True)
        ret = rknn.init_runtime(
            target=args.target,
            device_id=args.device_id,
            perf_debug=True,
            eval_mem=True,
        )
        if ret != 0:
            raise RuntimeError(f"init_runtime failed: {ret}")

        print("--> SDK version", flush=True)
        print(rknn.get_sdk_version(), flush=True)

        # A normal inference validates the input path and board connection.
        print("--> Inference", flush=True)
        outputs = rknn.inference(inputs=[image], data_format=["nhwc"])
        if outputs is None:
            raise RuntimeError("inference returned None")
        print(f"output_count: {len(outputs)}", flush=True)

        print("--> Per-operator performance", flush=True)
        ret = rknn.eval_perf(is_print=True, fix_freq=True)
        if ret is None:
            print("eval_perf completed (no Python return value)", flush=True)

        print("--> Memory profile", flush=True)
        rknn.eval_memory(is_print=True)
        print("done", flush=True)
        return 0
    finally:
        rknn.release()


if __name__ == "__main__":
    raise SystemExit(main())
