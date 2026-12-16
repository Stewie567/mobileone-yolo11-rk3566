"""Check the published paper records offline. Requires only Python 3.10+."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H6 = "MobileOne-Hybrid-6"
DEFAULT = "u8_nhwc"
BOUND = "f16_bind_lut"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def data(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def rows(path, count):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    require(len(table) == count, f"{path}: expected {count} rows, found {len(table)}")
    return table


def check_tables():
    scope = data("configs/paper_scope.json")
    title = scope["paper_title"]
    for file in ("README.md", "docs/PAPER.md", "docs/RESULTS_ZH.md"):
        require(title in (ROOT / file).read_text(encoding="utf-8"), file)
    for label in scope["paper_figures"]["labels"]:
        figure = ROOT / scope["paper_figures"]["editable_svg"] / f"Figure_{label}.svg"
        require(figure.is_file(), str(figure))
    configurations = rows(scope["primary"]["metrics"], 12)
    require([x["config_id"] for x in configurations] == scope["primary"]["models"], "Table 1")
    intervals = rows(scope["paired_AP_uncertainty"]["results"], 12)
    require(Counter(x["method"] for x in intervals) == {"source_group": 6, "image": 6}, "Table 2")
    neu = rows(scope["external"]["corrected_metrics"], 4)
    calls = rows("examples/results/neu_historical_calls.csv", 4)
    require({x["model"] for x in neu} == {x["model"] for x in calls}, "Table S1")
    require(all(x["model"].replace("MobileOne-YOLO11n-", "MobileOne-") == x["config_id"]
                for x in calls), "NEU paper labels")
    for graph, size, n in (("mobileone", 184, 33), ("yolo11n", 248, 23)):
        nodes = rows(f"examples/results/{graph}_node_statistics.csv", size)
        sigmoid, = (x for x in nodes if x["layer_name"] == "sigmoid")
        require(int(sigmoid["entire_cos_n"]) == n, f"{graph}: finite observations")
    history = rows(scope["supplementary_processing"]["results"], 9)
    budgets = rows("examples/results/Budget_Sensitivity.csv", 72)
    require(Counter(x["config_id"] for x in budgets) == {x["config_id"]: 8 for x in history},
            "Historical configurations")
    require(all(int(x["observations"]) == 702 for x in budgets), "Figure S2")
    print("OK: paper title, figures, accuracy tables, node counts and historical batches")


def check_inputs():
    gate = data("realtime/records/validation/correctness_gate.json")
    accepted = {x["id"] for x in gate if x["accepted"]}
    require(len(gate) == 19 and len(accepted) == 18, "Input validation")
    rejected, = (x for x in gate if not x["accepted"])
    require((rejected["id"], rejected["raw_output_mismatches"], rejected["prediction_mismatches"])
            == ("H6_u8_nchw", 234, 233), "Channel-first control")
    for x in rows("realtime/results/input_only_rounds.csv", 6):
        rows(f"realtime/records/micro/{x['id']}/input_only.csv", 101)
    runs = rows("realtime/results/input_rounds.csv", 54)
    require(Counter(x["id"].split("_", 1)[1] for x in runs) == {k: 3 for k in accepted},
            "Timing runs must use accepted settings")
    summaries = rows("realtime/results/input_summary.csv", 18)
    paths = {x["mode"]: x for x in summaries if x["model"] == H6}
    require(len(paths) == 6, "Figure 3")
    for mode, npu, total in ((DEFAULT, 38.015, 85.520), (BOUND, 38.004, 47.543)):
        require(round(float(paths[mode]["run_ms_mean"]), 3) == npu, mode)
        require(round(float(paths[mode]["total_ms_mean"]), 3) == total, mode)
    print("OK: 19 input checks, six input-only runs and 54 processing runs")


def check_replays():
    replay = rows("realtime/results/stream_rounds.csv", 78)
    require(Counter(x["phase"] for x in replay) == {"streams": 72, "long_streams": 6},
            "Replay phases")
    require(len({r["id"] for r in replay}) == 78, "Duplicate replay ID")
    for r in replay:
        require(int(r["completed"]) + int(r["dropped"]) == int(r["arrivals"]), r["id"])
    totals = tuple(sum(int(r[k]) for r in replay) for k in ("arrivals", "completed", "dropped"))
    require(totals == (28080, 24310, 3770), "Arrival accounting")
    for rate, mode, policy, field, expected in (
        ("20", DEFAULT, "fifo", "completed_in_arrival_window", 418),
        ("20", BOUND, "fifo", "completed_in_arrival_window", 720),
        ("30", BOUND, "fifo", "timely_100ms_count", 12),
        ("30", BOUND, "latest", "timely_100ms_count", 759),
        ("30", BOUND, "latest", "dropped", 321),
    ):
        subset = [r for r in replay if (r["model"], r["mode"], r["duration"],
                  r["count_or_rate"], r["policy"]) == (H6, mode, "12", rate, policy)]
        require({r["round"] for r in subset} == {"1", "2", "3"}, (rate, mode, policy))
        require(sum(int(r["arrivals"]) for r in subset) == 36 * int(rate), "Denominator")
        require(sum(int(r[field]) for r in subset) == expected, (rate, mode, policy, field))
    summary = rows("realtime/results/stream_summary.csv", 26)
    p95 = {r["policy"]: round(float(r["response_p95_ms_mean"]), 2) for r in summary
           if (r["model"], r["mode"], r["duration_s"], r["arrival_rate"]) == (H6, BOUND, "12", "30")}
    require(p95 == {"fifo": 4924.46, "latest": 79.74}, "Response P95")
    print("OK: 78 replays, 28,080 arrivals, 24,310 completions and 3,770 replacements")


def check_records():
    origins = {r["destination"]: r["published_sha256"] for r in data("realtime/file_origins.json")}
    for phase, count in (("input_formal", 54), ("streams", 72), ("long_streams", 6)):
        directory = ROOT / "realtime" / "records" / phase
        files = sorted(directory.glob("*/frames.csv"))
        require(len(files) == count, phase)
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            require(hashlib.sha256(path.read_bytes()).hexdigest() == origins[name], name)
    print("OK: 132 frame and arrival records match the public SHA-256 hashes")


def check_inputs_and_figures():
    """Detect changes to data or figure files even when the selected statistics agree."""
    manifest = ROOT / "provenance" / "release_files.sha256"
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    folders = ("examples/results/", "realtime/results/", "examples/figures/paper/")
    published = {name for name in expected if name.startswith(folders)}
    present = {p.relative_to(ROOT).as_posix() for folder in folders
               for p in (ROOT / folder).rglob("*") if p.is_file() and not p.name.startswith(".")}
    require(published and published <= present, sorted(published - present))
    for name in sorted(published):
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected[name], name)
    print(f"OK: {len(published)} result files and figures match the release manifest")


if __name__ == "__main__":
    check_tables()
    check_inputs()
    check_replays()
    check_records()
    check_inputs_and_figures()
