#!/usr/bin/env python3
"""Parse three RKNN per-operator profiles for each Hybrid-1 ... Hybrid-6."""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path


BOUNDARIES = {1: "conv2d", 2: "relu_3", 3: "relu_2", 4: "relu_1", 5: "relu", 6: "silu"}


def sample_sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def parse_shape(shape: str) -> tuple[int, ...]:
    return tuple(int(value) for value in shape.strip("()").split(","))


def parse_log(path: Path, variant: int, run: int) -> dict[str, object]:
    text = path.read_text(encoding="utf-8", errors="replace")
    conversion_line = next(
        (line for line in text.splitlines() if re.match(r"^\d+\s+exDataConvert\s+", line)),
        None,
    )
    if conversion_line is None:
        raise ValueError(f"No exDataConvert row: {path}")
    tokens = conversion_line.split()
    if len(tokens) < 10:
        raise ValueError(f"Unexpected exDataConvert row: {conversion_line}")

    input_shape = tokens[4]
    dims = parse_shape(input_shape)
    elements = 1
    for dim in dims:
        elements *= dim

    def capture(pattern: str, cast=float, required=True):
        match = re.search(pattern, text, re.MULTILINE)
        if match is None:
            if required:
                raise ValueError(f"Missing pattern {pattern!r}: {path}")
            return None
        return cast(match.group(1))

    return {
        "variant": f"Hybrid-{variant}",
        "variant_id": variant,
        "run": run,
        "boundary": BOUNDARIES[variant],
        "source_log": path.name,
        "api": capture(r"^API:\s+(.+)$", str),
        "driver": capture(r"^DRV:\s+(.+)$", str),
        "npu_governor": capture(r"^NPU_GOVERNOR:\s+(\S+)$", str, False),
        "npu_freq_hz": capture(r"^NPU_FREQ_HZ:\s+(\d+)$", int, False),
        "dmc_governor": capture(r"^DMC_GOVERNOR:\s+(\S+)$", str, False),
        "dmc_freq_hz": capture(r"^DMC_FREQ_HZ:\s+(\d+)$", int, False),
        "conversion_node": tokens[-1],
        "conversion_input_shape": input_shape,
        "conversion_elements": elements,
        "conversion_fp16_kib": elements * 2 / 1024,
        "conversion_time_us": int(tokens[7]),
        "conversion_rw_kb": int(tokens[8]),
        "perf_run_us": capture(r"^RKNN_QUERY_PERF_RUN:\s+(\d+)\s+us$", int),
        "total_operator_us": capture(r"^Total Operator Elapsed Per Frame Time\(us\):\s+([0-9.]+)$"),
        "internal_rw_kb": capture(r"^Total Internal Memory Read/Write Per Frame Size\(KB\):\s+([0-9.]+)$"),
        "weight_rw_kb": capture(r"^Total Weight Memory Read/Write Per Frame Size\(KB\):\s+([0-9.]+)$"),
        "total_rw_kb": capture(r"^Total Memory Read/Write Per Frame Size\(KB\):\s+([0-9.]+)$"),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    raw = args.profile_dir.resolve()
    rows: list[dict[str, object]] = []
    for variant in range(1, 7):
        for run in range(1, 4):
            path = raw / f"hybrid{variant}_operator_profile_run{run}.log"
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.append(parse_log(path, variant, run))

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "all_boundary_profile_runs.csv", rows)

    summary: list[dict[str, object]] = []
    for variant in range(1, 7):
        group = [row for row in rows if row["variant_id"] == variant]
        conv = [float(row["conversion_time_us"]) for row in group]
        op_total = [float(row["total_operator_us"]) for row in group]
        perf = [float(row["perf_run_us"]) for row in group]
        first = group[0]
        summary.append(
            {
                "variant": first["variant"],
                "boundary": first["boundary"],
                "conversion_node": first["conversion_node"],
                "conversion_input_shape": first["conversion_input_shape"],
                "conversion_elements": first["conversion_elements"],
                "conversion_fp16_kib": f"{float(first['conversion_fp16_kib']):.3f}",
                "conversion_rw_kb": first["conversion_rw_kb"],
                "conversion_time_mean_us": f"{statistics.mean(conv):.3f}",
                "conversion_time_sd_us": f"{sample_sd(conv):.3f}",
                "profile_total_mean_us": f"{statistics.mean(op_total):.3f}",
                "profile_total_sd_us": f"{sample_sd(op_total):.3f}",
                "perf_run_mean_us": f"{statistics.mean(perf):.3f}",
                "perf_run_sd_us": f"{sample_sd(perf):.3f}",
                "total_rw_kb": first["total_rw_kb"],
            }
        )
    write_csv(out_dir / "all_boundary_profile_summary.csv", summary)
    print(f"parsed_runs={len(rows)}")
    print(out_dir / "all_boundary_profile_runs.csv")
    print(out_dir / "all_boundary_profile_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
