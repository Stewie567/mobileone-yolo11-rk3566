"""Reconstruct both protocols from the archived measurements. The output directory must be empty."""
import argparse
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

import accuracy_tables
import audit_events
import diagnostics
import figure_data
import protocol
import replay
import score_tables
import sheets
import timing_tables
from stat_common import lookup, read, require

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_release


def compare(out):
    """Check sampled endpoints against published run, condition and numerical summaries."""
    count = 0
    for name, keys in [("Contrasts", ["protocol", "code", "metric"]),
                       ("Load", ["model", "mode", "rate_hz"]),
                       ("Replay classes", ["condition", "name"]),
                       ("Queue", ["protocol", "condition"]),
                       ("Replay", ["protocol", "run"]),
                       ("Accuracy", ["protocol", "model"])]:
        expected = lookup(read(ROOT / "checks" / (name + ".csv")), keys)
        actual = lookup(read(out / "sheets" / (name + ".csv")), keys)
        require(set(actual) == set(expected), "reference rows", name)
        for key, expected_row in expected.items():
            for field, value in expected_row.items():
                if field not in keys:
                    got = actual[key][field]
                    require(math.isclose(float(got), float(value), abs_tol=1e-9, rel_tol=1e-11),
                            "reference mismatch", name, key, field, value, got)
                    count += 1
    return count


def main(out):
    if not __debug__:
        raise RuntimeError("Run Python without optimization so all assertions execute.")
    out = out.resolve()
    if ROOT == out or ROOT in out.parents or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError("Choose an empty output directory outside this study.")
    receipt = dict(python=platform.python_version(), numpy=np.__version__, files=check_release.check())
    out.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for name in ["familiar", "held-out"]:
        base = ROOT / "data" / name
        folder = out / name
        print(f"Reconstructing {name}", flush=True)
        manifests[name] = protocol.partition(base, folder)
        protocol.deployment(base, folder)
        accuracy_tables.run(base, folder)
        score_tables.run(base, folder)
        timing_tables.run(base, folder)
        replay.run(base, folder)
        receipt[name] = audit_events.run(base, folder)
        require(receipt[name]["runs"] == 78 and receipt[name]["conditions"] == 26
                and receipt[name]["counts"]["arrivals"] == 28080, "replay coverage")
        if name == "familiar":
            diagnostics.run(base, folder)
    protocol.overlap(manifests, out)
    sheets.run(out)
    receipt["plot_rows"] = figure_data.run(out, ROOT / "figures")
    receipt["reference_values"] = compare(out)
    require(check_release.check() == receipt["files"], "inventory changed during analysis")
    (out / "run.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(f"Verified {receipt['reference_values']} numerical references. See run.json in the output directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
