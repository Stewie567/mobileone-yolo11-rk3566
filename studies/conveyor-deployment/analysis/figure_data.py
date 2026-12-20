"""Regenerate each plotting input and reconcile it with the copy next to the renderer."""
from math import isclose
from stat_common import groupby, lookup, read, require, save

ROUTES = {
    "u8_nhwc": "UINT8 default",
    "f32_nhwc": "FP32 cast",
    "f16_nhwc": "FP16 cast",
    "f16_pass_scalar": "FP16 scalar pass-through",
    "f16_pass_lut": "FP16 LUT pass-through",
    "f16_bind_lut": "FP16 LUT bound",
}
IMPL = {
    ("belt_M_H6", "u8_nhwc"): "H6 default",
    ("belt_M_H6", "f16_bind_lut"): "H6 bound",
    ("belt_M_MMSE", "u8_nhwc"): "MobileOne-MMSE",
    ("belt_Y_MMSE", "u8_nhwc"): "YOLO11n-MMSE",
}
TRACES = {
    ("H6 default", "20", "FIFO"),
    ("H6 bound", "20", "FIFO"),
    ("H6 bound", "30", "FIFO"),
    ("H6 bound", "30", "Latest"),
}


def run(out, supplied):
    data = out / "familiar"
    timings, matrix, trace = [], [], []
    for r in read(data / "input_runs.csv"):
        if r["model"] == "belt_M_H6":
            remaining = sum(float(r[k]) for k in ["preprocess_ms", "get_ms", "post_ms", "cleanup_ms"])
            timings.append(dict(route=ROUTES[r["mode"]], run=r["rep"], images=r["images"],
                                prepare_ms=r["prepare_ms"], input_api_ms=r["input_api_ms"],
                                run_ms=r["run_ms"], remaining_ms=remaining, total_ms=r["total_ms"]))
    loads = lookup(read(data / "validation_load_inputs.csv"), ["model", "mode", "rate_hz"])
    events = groupby(read(data / "event_trace.csv"), ["id"])
    for r in read(data / "replay_runs.csv"):
        if r["duration"] != "12":
            continue
        model = r["model"], r["mode"]
        policy = "FIFO" if r["policy"] == "fifo" else "Latest"
        identity = dict(implementation=IMPL[model], rate_per_s=r["hz"], policy=policy, run=r["rep"])
        estimate = loads[(*model, r["hz"])]["S_ms"]
        matrix.append(dict(**identity, validation_service_ms=estimate, arrivals=r["arrivals"],
                           starts=r["started_in_window"], timely=r["by100"], replaced=r["replaced"],
                           annotations=r["annotations"], matches_timely=r["tp25_by100"],
                           matches_late=r["tp25_late"], matches_replaced_reference=r["tp25_replaced_reference"]))
        if (IMPL[model], r["hz"], policy) in TRACES:
            for e in events[r["id"],]:
                trace.append(dict(**identity, scheduled_ms=e["scheduled_ms"], response_ms=e["response_ms"]))
    totals = {}
    for name, rows in [("input_timing", timings), ("replay", matrix), ("response", trace)]:
        path = out / "plot_data" / (name + ".csv")
        save(path, rows)
        reference = read(supplied / path.name)
        require(len(reference) == len(rows), "figure rows", name)
        for i, (x, y) in enumerate(zip(read(path), reference)):
            require(x.keys() == y.keys(), "plot columns", name)
            for k in y:
                if x[k] != y[k]:
                    require(x[k] and y[k] and isclose(float(x[k]), float(y[k]), rel_tol=1e-11, abs_tol=1e-9),
                            "plot value", name, i, k)
        totals[name] = len(rows)
    return totals
