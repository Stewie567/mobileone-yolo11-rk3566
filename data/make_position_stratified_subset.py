#!/usr/bin/env python3
"""Create a deterministic position-stratified calibration subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--per-block", type=int, default=25)
    args = parser.parse_args()

    source = args.input.resolve()
    rows = [line.strip() for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    expected = args.blocks * args.per_block
    if len(rows) != 2000:
        raise ValueError(f"Expected 2000 source rows, got {len(rows)}")
    if len(set(rows)) != len(rows):
        raise ValueError("Source list contains duplicate paths")
    if len(rows) % args.blocks:
        raise ValueError("Source rows must divide evenly into blocks")

    missing = [row for row in rows if not (source.parent / row).resolve().is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images; first: {missing[0]}")

    block_size = len(rows) // args.blocks
    rng = random.Random(args.seed)
    selected_indices: list[int] = []
    block_records: list[dict[str, int]] = []
    for block in range(args.blocks):
        start = block * block_size
        stop = start + block_size
        picks = sorted(rng.sample(range(start, stop), args.per_block))
        selected_indices.extend(picks)
        block_records.append(
            {
                "block": block,
                "source_start_index": start,
                "source_stop_index_exclusive": stop,
                "selected": len(picks),
            }
        )

    if len(selected_indices) != expected or len(set(selected_indices)) != expected:
        raise RuntimeError("Subset cardinality or uniqueness check failed")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(rows[i] for i in selected_indices) + "\n", encoding="utf-8")

    audit = {
        "method": "position-stratified random sampling without replacement",
        "seed": args.seed,
        "source_list": str(source),
        "source_rows": len(rows),
        "source_sha256": sha256(source),
        "blocks": args.blocks,
        "block_size": block_size,
        "samples_per_block": args.per_block,
        "output_list": str(output),
        "output_rows": expected,
        "output_sha256": sha256(output),
        "all_selected_images_exist": True,
        "selected_indices_zero_based": selected_indices,
        "block_records": block_records,
    }
    audit_path = args.audit.resolve()
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"source_rows={len(rows)}")
    print(f"output_rows={expected}")
    print(f"source_sha256={audit['source_sha256']}")
    print(f"output_sha256={audit['output_sha256']}")
    print(f"output={output}")
    print(f"audit={audit_path}")


if __name__ == "__main__":
    main()
