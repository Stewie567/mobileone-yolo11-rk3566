#!/usr/bin/env python3
"""Summarize paired seed-robustness and architecture-generalization results."""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path


NAME_RE = re.compile(
    r"^(?P<family>mobileone_yolo11n|yolo11n)_int8_(?P<algorithm>normal|mmse)_cal500_seed(?P<seed>\d+)$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--existing-overall", type=Path)
    parser.add_argument("--existing-benchmark-runs", type=Path)
    return parser.parse_args()


def sample_sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def identity(stem: str) -> dict[str, str]:
    match = NAME_RE.match(stem)
    if not match:
        raise ValueError(f"Unexpected model stem: {stem}")
    return match.groupdict()


def parse_benchmarks(results: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted((results / "benchmarks").glob("*_run*.log")):
        match = re.match(r"(.+)_run(\d+)\.log$", path.name)
        if not match:
            continue
        stem, run = match.groups()
        meta = identity(stem)
        text = path.read_text(encoding="utf-8", errors="replace")
        latency = re.search(r"average latency\s*:\s*([0-9.]+)\s*ms", text)
        fps = re.search(r"pure rknn_run FPS\s*:\s*([0-9.]+)", text)
        if not latency or not fps:
            raise RuntimeError(f"Cannot parse benchmark: {path}")
        rows.append(
            {
                **meta,
                "variant": stem,
                "run": int(run),
                "latency_ms": float(latency.group(1)),
                "fps": float(fps.group(1)),
                "source": str(path),
            }
        )
    return rows


def add_existing_seed42_benchmarks(rows: list[dict], path: Path | None) -> None:
    if not path:
        return
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for old in csv.DictReader(handle):
            variant = old.get("variant", "")
            if variant not in {"normal500", "mmse500"}:
                continue
            algorithm = "normal" if variant == "normal500" else "mmse"
            rows.append(
                {
                    "family": "mobileone_yolo11n",
                    "algorithm": algorithm,
                    "seed": "42",
                    "variant": f"mobileone_yolo11n_int8_{algorithm}_cal500_seed42",
                    "run": int(old["run"]),
                    "latency_ms": float(old.get("average_latency_ms") or old["latency_ms"]),
                    "fps": float(old["fps"]),
                    "source": str(path),
                }
            )


def parse_maps(results: Path) -> tuple[list[dict], list[dict]]:
    overall: list[dict] = []
    per_class: list[dict] = []
    class_re = re.compile(
        r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$"
    )
    for path in sorted((results / "maps").glob("*_map.txt")):
        stem = path.name[: -len("_map.txt")]
        meta = identity(stem)
        text = path.read_text(encoding="utf-8", errors="replace")
        patterns = {
            "images": r"images:\s*(\d+)",
            "missing_predictions": r"missing prediction txt:\s*(\d+)",
            "precision": r"Precision\s*:\s*([0-9.]+)",
            "recall": r"Recall\s*:\s*([0-9.]+)",
            "map50": r"mAP@0\.50\s*:\s*([0-9.]+)",
            "map50_95": r"mAP@0\.50:0\.95\s*:\s*([0-9.]+)",
        }
        values: dict[str, float | int] = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text)
            if not match:
                raise RuntimeError(f"Cannot parse {key} from {path}")
            values[key] = int(match.group(1)) if key in {"images", "missing_predictions"} else float(match.group(1))

        predictions = 0
        for line in text.splitlines():
            match = class_re.match(line)
            if not match:
                continue
            class_id, gt, pred, precision, recall, ap50, ap50_95 = match.groups()
            predictions += int(pred)
            per_class.append(
                {
                    **meta,
                    "variant": stem,
                    "class_id": int(class_id),
                    "gt": int(gt),
                    "predictions": int(pred),
                    "precision": float(precision),
                    "recall": float(recall),
                    "ap50": float(ap50),
                    "ap50_95": float(ap50_95),
                }
            )
        overall.append({**meta, "variant": stem, **values, "predictions": predictions, "source": str(path)})
    return overall, per_class


def add_existing_seed42_overall(rows: list[dict], path: Path | None) -> None:
    if not path:
        return
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for old in csv.DictReader(handle):
            variant = old.get("variant", "")
            if variant not in {"normal500", "mmse500"}:
                continue
            algorithm = "normal" if variant == "normal500" else "mmse"
            rows.append(
                {
                    "family": "mobileone_yolo11n",
                    "algorithm": algorithm,
                    "seed": "42",
                    "variant": f"mobileone_yolo11n_int8_{algorithm}_cal500_seed42",
                    "images": 500,
                    "missing_predictions": 0,
                    "precision": float(old["precision"]),
                    "recall": float(old["recall"]),
                    "map50": float(old["map50"]),
                    "map50_95": float(old["map50_95"]),
                    "predictions": int(old["predictions"]),
                    "source": str(path),
                }
            )


def main() -> None:
    args = parse_args()
    results = args.results.resolve()
    benchmark_rows = parse_benchmarks(results)
    add_existing_seed42_benchmarks(benchmark_rows, args.existing_benchmark_runs)
    overall_rows, class_rows = parse_maps(results)
    add_existing_seed42_overall(overall_rows, args.existing_overall)

    benchmark_rows.sort(key=lambda r: (r["family"], int(r["seed"]), r["algorithm"], int(r["run"])))
    overall_rows.sort(key=lambda r: (r["family"], int(r["seed"]), r["algorithm"]))

    bench_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in benchmark_rows:
        bench_groups[(row["family"], row["seed"], row["algorithm"])].append(row)

    bench_summary: dict[tuple[str, str, str], dict] = {}
    for key, group in bench_groups.items():
        latencies = [float(row["latency_ms"]) for row in group]
        fps_values = [float(row["fps"]) for row in group]
        bench_summary[key] = {
            "latency_mean_ms": statistics.mean(latencies),
            "latency_sample_sd_ms": sample_sd(latencies),
            "fps_mean": statistics.mean(fps_values),
            "fps_sample_sd": sample_sd(fps_values),
        }

    overall_index = {(r["family"], r["seed"], r["algorithm"]): r for r in overall_rows}
    pair_rows: list[dict] = []
    for family, seed, algorithm in sorted(overall_index):
        if algorithm != "normal":
            continue
        normal = overall_index[(family, seed, "normal")]
        mmse = overall_index.get((family, seed, "mmse"))
        if not mmse:
            raise RuntimeError(f"Missing MMSE pair for {family} seed {seed}")
        normal_bench = bench_summary[(family, seed, "normal")]
        mmse_bench = bench_summary[(family, seed, "mmse")]
        pair_rows.append(
            {
                "family": family,
                "seed": int(seed),
                "normal_map50": normal["map50"],
                "mmse_map50": mmse["map50"],
                "delta_map50": float(mmse["map50"]) - float(normal["map50"]),
                "normal_map50_95": normal["map50_95"],
                "mmse_map50_95": mmse["map50_95"],
                "delta_map50_95": float(mmse["map50_95"]) - float(normal["map50_95"]),
                "normal_precision": normal["precision"],
                "mmse_precision": mmse["precision"],
                "delta_precision": float(mmse["precision"]) - float(normal["precision"]),
                "normal_recall": normal["recall"],
                "mmse_recall": mmse["recall"],
                "delta_recall": float(mmse["recall"]) - float(normal["recall"]),
                "normal_predictions": normal["predictions"],
                "mmse_predictions": mmse["predictions"],
                "prediction_change_pct": (float(mmse["predictions"]) / float(normal["predictions"]) - 1.0) * 100.0,
                "normal_latency_mean_ms": normal_bench["latency_mean_ms"],
                "normal_latency_sd_ms": normal_bench["latency_sample_sd_ms"],
                "mmse_latency_mean_ms": mmse_bench["latency_mean_ms"],
                "mmse_latency_sd_ms": mmse_bench["latency_sample_sd_ms"],
                "delta_latency_ms": mmse_bench["latency_mean_ms"] - normal_bench["latency_mean_ms"],
            }
        )

    write_csv(
        results / "benchmark_runs.csv",
        benchmark_rows,
        ["family", "algorithm", "seed", "variant", "run", "latency_ms", "fps", "source"],
    )
    write_csv(
        results / "overall_metrics.csv",
        overall_rows,
        [
            "family", "algorithm", "seed", "variant", "images", "missing_predictions",
            "precision", "recall", "map50", "map50_95", "predictions", "source",
        ],
    )
    write_csv(
        results / "per_class_metrics.csv",
        class_rows,
        [
            "family", "algorithm", "seed", "variant", "class_id", "gt", "predictions",
            "precision", "recall", "ap50", "ap50_95",
        ],
    )
    pair_fields = list(pair_rows[0].keys()) if pair_rows else []
    write_csv(results / "paired_summary.csv", pair_rows, pair_fields)

    mobile_pairs = [row for row in pair_rows if row["family"] == "mobileone_yolo11n"]
    yolo_pairs = [row for row in pair_rows if row["family"] == "yolo11n"]
    lines = [
        "# RQ3 多种子稳健性与普通YOLO11n泛化结果",
        "",
        "## 严格配对结果",
        "",
        "| 模型族 | Seed | Normal AP50 | MMSE AP50 | ΔAP50 | Normal AP50:95 | MMSE AP50:95 | ΔAP50:95 | Δ时延 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in pair_rows:
        lines.append(
            f"| {row['family']} | {row['seed']} | {float(row['normal_map50']):.5f} | "
            f"{float(row['mmse_map50']):.5f} | {float(row['delta_map50']):+.5f} | "
            f"{float(row['normal_map50_95']):.5f} | {float(row['mmse_map50_95']):.5f} | "
            f"{float(row['delta_map50_95']):+.5f} | {float(row['delta_latency_ms']):+.3f} |"
        )
    if mobile_pairs:
        d50 = [float(row["delta_map50"]) for row in mobile_pairs]
        d95 = [float(row["delta_map50_95"]) for row in mobile_pairs]
        lines.extend(
            [
                "",
                "## 多种子结论",
                "",
                f"MobileOne-YOLO11n在{len(mobile_pairs)}个500图校准子集上的MMSE AP50增益为"
                f"{statistics.mean(d50):+.5f}±{sample_sd(d50):.5f}，AP50:95增益为"
                f"{statistics.mean(d95):+.5f}±{sample_sd(d95):.5f}（跨seed均值±样本标准差）。",
                f"所有seed的AP50增益方向一致：{all(value > 0 for value in d50)}。",
            ]
        )
    if yolo_pairs:
        row = yolo_pairs[0]
        lines.extend(
            [
                "",
                "## 跨结构泛化结论",
                "",
                f"普通YOLO11n上，MMSE相对Normal的AP50变化为{float(row['delta_map50']):+.5f}，"
                f"AP50:95变化为{float(row['delta_map50_95']):+.5f}，时延变化为"
                f"{float(row['delta_latency_ms']):+.3f} ms。该结果用于界定MMSE收益是否为MobileOne结构特异。",
            ]
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "- 所有配对仅改变`quantized_algorithm`，但跨seed统计只有三个MobileOne子集，报告描述性均值和离散程度，不夸大为总体显著性证明。",
            "- 普通YOLO11n只完成一个seed的结构泛化对照，能够检验方向，但不能替代更多模型/数据集验证。",
            "- benchmark为统一锁频后的纯`rknn_run()`时延，不包含预处理、后处理和I/O。",
        ]
    )
    (results / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"pairs={len(pair_rows)}")
    print(f"benchmark_runs={len(benchmark_rows)}")
    print(f"overall_rows={len(overall_rows)}")
    print(f"output={results}")


if __name__ == "__main__":
    main()
