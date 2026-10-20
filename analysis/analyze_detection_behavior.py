#!/usr/bin/env python3
"""Analyze TP/FP/FN, confidence, and FP causes for paired RKNN predictions."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def xywh_to_xyxy(values):
    x, y, w, h = values
    return np.asarray([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dtype=float)


def read_gt(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 5:
            rows.append((int(float(fields[0])), xywh_to_xyxy(map(float, fields[1:5]))))
    return rows


def read_predictions(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 6:
            rows.append(
                (
                    int(float(fields[0])),
                    float(fields[1]),
                    xywh_to_xyxy(map(float, fields[2:6])),
                )
            )
    return rows


def iou_one_to_many(box, boxes):
    if not boxes:
        return np.zeros(0, dtype=float)
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area2 = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-12)


def parse_variant(path: Path):
    name = path.name
    family = "mobileone_yolo11n" if name.startswith("mobileone_") else "yolo11n"
    algorithm = "mmse" if "_mmse_" in name else "normal"
    match = re.search(r"seed(\d+)", name)
    seed = int(match.group(1)) if match else -1
    return name, family, algorithm, seed


def load_dataset(images_dir: Path, labels_dir: Path, pred_dir: Path):
    images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    data = {}
    missing = 0
    for image in images:
        pred_path = pred_dir / f"{image.stem}.txt"
        missing += int(not pred_path.exists())
        data[image.stem] = {
            "gt": read_gt(labels_dir / f"{image.stem}.txt"),
            "pred": read_predictions(pred_path),
        }
    return data, missing


def match_dataset(data, conf_threshold=0.0, iou_threshold=0.5):
    detections = []
    fn_rows = []
    for image_id, item in data.items():
        gt = item["gt"]
        matched = np.zeros(len(gt), dtype=bool)
        predictions = sorted(
            (p for p in item["pred"] if p[1] >= conf_threshold),
            key=lambda row: row[1],
            reverse=True,
        )
        for cls, confidence, box in predictions:
            same_indices = [i for i, (gt_cls, _) in enumerate(gt) if gt_cls == cls]
            same_boxes = [gt[i][1] for i in same_indices]
            same_ious = iou_one_to_many(box, same_boxes)
            best_same_iou = float(same_ious.max()) if len(same_ious) else 0.0
            outcome = None
            matched_gt = -1

            if len(same_ious):
                order = np.argsort(-same_ious)
                for local_index in order:
                    gt_index = same_indices[int(local_index)]
                    if same_ious[local_index] >= iou_threshold and not matched[gt_index]:
                        outcome = "tp"
                        matched_gt = gt_index
                        matched[gt_index] = True
                        break

            if outcome is None and best_same_iou >= iou_threshold:
                outcome = "duplicate_fp"

            if outcome is None:
                other_boxes = [gt_box for gt_cls, gt_box in gt if gt_cls != cls]
                other_ious = iou_one_to_many(box, other_boxes)
                if len(other_ious) and float(other_ious.max()) >= iou_threshold:
                    outcome = "classification_fp"
                elif best_same_iou >= 0.1:
                    outcome = "localization_fp"
                else:
                    outcome = "background_fp"

            detections.append(
                {
                    "image": image_id,
                    "class": cls,
                    "confidence": confidence,
                    "outcome": outcome,
                    "best_same_class_iou": best_same_iou,
                    "matched_gt_index": matched_gt,
                }
            )

        for gt_index, ((gt_cls, _), is_matched) in enumerate(zip(gt, matched)):
            if not is_matched:
                fn_rows.append({"image": image_id, "class": gt_cls, "gt_index": gt_index})
    return detections, fn_rows


def safe_div(a, b):
    return a / b if b else 0.0


def metrics_from_matches(detections, fn_rows):
    counts = Counter(row["outcome"] for row in detections)
    tp = counts["tp"]
    fp = len(detections) - tp
    fn = len(fn_rows)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {
        "predictions": len(detections),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "duplicate_fp": counts["duplicate_fp"],
        "classification_fp": counts["classification_fp"],
        "localization_fp": counts["localization_fp"],
        "background_fp": counts["background_fp"],
    }


def quantile_rows(variant, family, algorithm, seed, detections):
    output = []
    grouped = defaultdict(list)
    for row in detections:
        grouped[row["outcome"]].append(row["confidence"])
        grouped["all"].append(row["confidence"])
        grouped["all_fp" if row["outcome"] != "tp" else "all_tp"].append(row["confidence"])
    for outcome, values in sorted(grouped.items()):
        arr = np.asarray(values, dtype=float)
        output.append(
            {
                "variant": variant,
                "family": family,
                "algorithm": algorithm,
                "seed": seed,
                "outcome": outcome,
                "count": len(arr),
                "mean": float(arr.mean()),
                "q10": float(np.quantile(arr, 0.10)),
                "q25": float(np.quantile(arr, 0.25)),
                "median": float(np.quantile(arr, 0.50)),
                "q75": float(np.quantile(arr, 0.75)),
                "q90": float(np.quantile(arr, 0.90)),
            }
        )
    return output


def write_csv(path: Path, rows):
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--pred-dir", required=True, type=Path, action="append")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    fixed_thresholds = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50]
    grid_thresholds = np.arange(0.0, 1.0, 0.01)
    all_detection_rows = []
    all_threshold_rows = []
    all_summary_rows = []
    all_class_rows = []
    all_quantile_rows = []

    for pred_dir in args.pred_dir:
        variant, family, algorithm, seed = parse_variant(pred_dir)
        data, missing = load_dataset(args.images, args.labels, pred_dir)
        raw_detections, raw_fn = match_dataset(data, 0.0, args.iou)
        raw_metrics = metrics_from_matches(raw_detections, raw_fn)

        grid_results = []
        for threshold in grid_thresholds:
            detections, fn_rows = match_dataset(data, float(threshold), args.iou)
            metrics = metrics_from_matches(detections, fn_rows)
            grid_results.append((float(threshold), metrics))
        best_threshold, best_metrics = max(grid_results, key=lambda row: row[1]["f1"])

        for threshold in fixed_thresholds:
            detections, fn_rows = match_dataset(data, threshold, args.iou)
            metrics = metrics_from_matches(detections, fn_rows)
            all_threshold_rows.append(
                {
                    "variant": variant,
                    "family": family,
                    "algorithm": algorithm,
                    "seed": seed,
                    "confidence_threshold": threshold,
                    **metrics,
                }
            )

        all_summary_rows.append(
            {
                "variant": variant,
                "family": family,
                "algorithm": algorithm,
                "seed": seed,
                "images": len(data),
                "missing_prediction_files": missing,
                "ground_truth": raw_metrics["tp"] + raw_metrics["fn"],
                **{f"raw_{k}": v for k, v in raw_metrics.items()},
                "best_grid_threshold": best_threshold,
                **{f"best_{k}": v for k, v in best_metrics.items()},
            }
        )

        for row in raw_detections:
            all_detection_rows.append(
                {"variant": variant, "family": family, "algorithm": algorithm, "seed": seed, **row}
            )
        all_quantile_rows.extend(quantile_rows(variant, family, algorithm, seed, raw_detections))

        detections_025, fn_025 = match_dataset(data, 0.25, args.iou)
        for cls in range(7):
            class_det = [row for row in detections_025 if row["class"] == cls]
            class_fn = [row for row in fn_025 if row["class"] == cls]
            metrics = metrics_from_matches(class_det, class_fn)
            all_class_rows.append(
                {
                    "variant": variant,
                    "family": family,
                    "algorithm": algorithm,
                    "seed": seed,
                    "class": cls,
                    "confidence_threshold": 0.25,
                    **metrics,
                }
            )

    write_csv(args.output / "model_summary.csv", all_summary_rows)
    write_csv(args.output / "threshold_metrics.csv", all_threshold_rows)
    write_csv(args.output / "per_class_at_conf025.csv", all_class_rows)
    write_csv(args.output / "confidence_quantiles.csv", all_quantile_rows)
    write_csv(args.output / "detection_outcomes_raw.csv", all_detection_rows)

    print(f"models={len(all_summary_rows)}")
    print(f"detections={len(all_detection_rows)}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
