#!/usr/bin/env python3
"""Build paired Normal-500 versus MMSE-500 layer-error comparisons."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


KEYS = ("image", "node_order", "op_type", "layer_name")
METRICS = ("entire_cos", "single_cos", "entire_euc", "single_euc", "cos_gap")
FRONTEND = {
    "images", "images_int8", "conv2d", "silu", "conv2d_1", "relu",
    "conv2d_2", "relu_1", "conv2d_3", "relu_2", "conv2d_4", "relu_3",
    "conv2d_5", "relu_4", "conv2d_6", "relu_5", "conv2d_7", "relu_6",
    "conv2d_8", "relu_7", "conv2d_9", "silu_1",
}


def value(text: str) -> float | None:
    if not text:
        return None
    result = float(text)
    return result if math.isfinite(result) else None


def mean(values: list[float]) -> float | str:
    return statistics.fmean(values) if values else ""


def sd(values: list[float]) -> float | str:
    return statistics.stdev(values) if len(values) > 1 else (0.0 if values else "")


def median(values: list[float]) -> float | str:
    return statistics.median(values) if values else ""


def load(path: Path) -> dict[tuple[str, str, str, str], dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {tuple(row[key] for key in KEYS): row for row in rows}
    if len(result) != len(rows):
        raise RuntimeError(f"Duplicate paired key in {path}")
    return result


def write(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--mmse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    normal = load(args.normal / "per_image_node_metrics.csv")
    mmse = load(args.mmse / "per_image_node_metrics.csv")
    if normal.keys() != mmse.keys():
        normal_only = len(normal.keys() - mmse.keys())
        mmse_only = len(mmse.keys() - normal.keys())
        raise RuntimeError(f"Graph/sample mismatch: normal_only={normal_only}, mmse_only={mmse_only}")

    args.output.mkdir(parents=True, exist_ok=True)
    paired_rows: list[dict[str, object]] = []
    for key in sorted(normal, key=lambda item: (int(item[1]), item[0])):
        nrow, mrow = normal[key], mmse[key]
        row: dict[str, object] = {
            "image": key[0],
            "node_order": int(key[1]),
            "op_type": key[2],
            "layer_name": key[3],
            "classes_present": nrow["classes_present"],
        }
        for metric in METRICS:
            nvalue, mvalue = value(nrow[metric]), value(mrow[metric])
            row[f"normal_{metric}"] = "" if nvalue is None else nvalue
            row[f"mmse_{metric}"] = "" if mvalue is None else mvalue
            if nvalue is None or mvalue is None:
                delta: float | str = ""
            elif metric.endswith("cos") or metric == "cos_gap":
                delta = mvalue - nvalue
            else:
                delta = nvalue - mvalue
            suffix = "delta" if metric.endswith("cos") or metric == "cos_gap" else "reduction"
            row[f"{metric}_{suffix}"] = delta
        paired_rows.append(row)

    write(args.output / "paired_per_image_node_deltas.csv", paired_rows)

    grouped: dict[tuple[int, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in paired_rows:
        grouped[(int(row["node_order"]), str(row["op_type"]), str(row["layer_name"]))].append(row)

    summaries: list[dict[str, object]] = []
    for (node_order, op_type, layer_name), rows in sorted(grouped.items()):
        summary: dict[str, object] = {
            "node_order": node_order,
            "op_type": op_type,
            "layer_name": layer_name,
            "paired_samples": len(rows),
            "is_frontend": layer_name in FRONTEND,
        }
        for metric in METRICS:
            suffix = "delta" if metric.endswith("cos") or metric == "cos_gap" else "reduction"
            nvalues = [float(row[f"normal_{metric}"]) for row in rows if row[f"normal_{metric}"] != ""]
            mvalues = [float(row[f"mmse_{metric}"]) for row in rows if row[f"mmse_{metric}"] != ""]
            deltas = [float(row[f"{metric}_{suffix}"]) for row in rows if row[f"{metric}_{suffix}"] != ""]
            summary[f"normal_{metric}_mean"] = mean(nvalues)
            summary[f"mmse_{metric}_mean"] = mean(mvalues)
            summary[f"{metric}_{suffix}_mean"] = mean(deltas)
            summary[f"{metric}_{suffix}_sd"] = sd(deltas)
            summary[f"{metric}_{suffix}_median"] = median(deltas)
            summary[f"{metric}_improved_fraction"] = (
                sum(delta > 0 for delta in deltas) / len(deltas) if deltas else ""
            )
        summaries.append(summary)

    write(args.output / "paired_node_comparison.csv", summaries)
    write(
        args.output / "paired_frontend_comparison.csv",
        [row for row in summaries if row["is_frontend"]],
    )

    ranked = sorted(
        summaries,
        key=lambda row: float(row["entire_cos_delta_mean"] or -math.inf),
        reverse=True,
    )
    lines = [
        "# Normal-500 vs MMSE-500：35图逐层误差配对分析",
        "",
        f"- 配对图像数：{len({row['image'] for row in paired_rows})}",
        f"- 图节点数：{len(summaries)}",
        f"- 逐图—节点配对数：{len(paired_rows)}",
        "- `entire_cos_delta = MMSE - Normal`，正值表示MMSE改善累计余弦相似度。",
        "- 欧氏距离的`reduction = Normal - MMSE`，正值表示MMSE降低误差。",
        "",
        "## 累计余弦相似度改善最大的15个节点",
        "",
        "| 排名 | 节点序号 | 类型 | 节点 | Normal | MMSE | Δentire cosine | 改善图像比例 |",
        "|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(ranked[:15], start=1):
        lines.append(
            f"| {index} | {row['node_order']} | {row['op_type']} | `{row['layer_name']}` | "
            f"{float(row['normal_entire_cos_mean']):.5f} | {float(row['mmse_entire_cos_mean']):.5f} | "
            f"{float(row['entire_cos_delta_mean']):+.5f} | "
            f"{float(row['entire_cos_improved_fraction']):.1%} |"
        )
    lines.extend([
        "",
        "## 解释注意事项",
        "",
        "本文件只进行严格配对统计，不自动把相关性写成因果性。正式机制结论还应结合敏感融合块、检测输出分支以及任务级预测行为共同解释。",
        "",
    ])
    (args.output / "paired_accuracy_analysis_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"paired_rows={len(paired_rows)}")
    print(f"nodes={len(summaries)}")
    print(args.output)


if __name__ == "__main__":
    main()
