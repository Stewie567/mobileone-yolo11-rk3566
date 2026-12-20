"""Reconstruct post hoc queue estimates from the public board timestamps."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GRID = np.arange(201)
SYSTEMS = {("belt_M_H6", "u8_nhwc"): "D", ("belt_M_H6", "f16_bind_lut"): "B",
           ("belt_M_MMSE", "u8_nhwc"): "M", ("belt_Y_MMSE", "u8_nhwc"): "Y"}
FIELDS = ["split", "key", "hz", "duration", "policy"]
REPEATS = (1, 2, 3)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def records(split, phase):
    """Join timestamps to their public measurement plans using the run ID."""
    root = DATA / split
    validation = phase == "valservice"
    plan = "supplement.csv" if validation else "matrix.csv"
    source = "validation" if validation else "stream"
    jobs = {r["id"]: r for r in read(root / plan) if r["phase"] == phase}
    grouped = defaultdict(list)
    for r in read(root / "board" / (source + ".csv.gz")):
        grouped[r["id"]].append(r)
    check(jobs.keys() == grouped.keys(), "Measurement jobs and logs disagree")
    for job, spec in jobs.items():
        rows = grouped[job]
        n = int(spec["count"])
        check(len(rows) == n and all(int(r["seq"]) == i for i, r in enumerate(rows)), job)
        key = SYSTEMS[spec["model"], spec["mode"]]
        yield key, int(spec["rep"]), spec, rows


def stamps(rows, name):
    # Integer nanoseconds avoid subtraction across large floating-point timestamps.
    return np.array([round(float(r[name + "_ms"]) * 1e6) for r in rows], dtype=np.int64)


def validation():
    values = defaultdict(dict)
    for key, run, spec, rows in records("familiar", "valservice"):
        times = (stamps(rows, "end") - stamps(rows, "start")) / 1e6
        check(run not in values[key] and len(rows) == 326 and np.all(times > 0), spec["id"])
        values[key][run] = times
    check(set(values) == set(SYSTEMS.values()), "Missing validation series")
    check(all(sorted(v) == list(REPEATS) for v in values.values()), "Missing validation run")
    return {k: np.array([v[r] for r in REPEATS]) for k, v in values.items()}


def replays(split):
    """Retain replacements in n. Include all completions after the window closes."""
    grouped = defaultdict(dict)
    for key, run, spec, rows in records(split, "stream"):
        hz, duration = int(spec["hz"]), int(spec["duration"])
        policy = spec["policy"]
        condition = (split, key, hz, duration, policy)
        arrival = stamps(rows, "arrival")
        j = np.flatnonzero([r["status"] == "1" for r in rows])
        start, end = [stamps(rows, name)[j] for name in ("start", "end")]
        check(len(rows) == hz * duration and j[-1] == len(rows) - 1, spec["id"])
        check(np.all(np.diff(arrival) > 0) and np.all(start >= arrival[j])
              and np.all(start[1:] >= end[:-1]) and np.all(end > start), spec["id"])
        if policy == "latest":
            check(np.all(start[:-1] <= arrival[j[:-1] + 1]), spec["id"])
        else:
            check(policy == "fifo" and len(rows) == len(j), spec["id"])
        check(run not in grouped[condition], spec["id"])
        grouped[condition][run] = dict(j=j, A=arrival, start=start, end=end,
                                       W=(start - arrival[j]) / 1e6,
                                       R=(end - arrival[j]) / 1e6,
                                       service=(end - start) / 1e6)
    check(len(grouped) == 26 and all(sorted(g) == list(REPEATS) for g in grouped.values()),
          "Expected 26 replay conditions with three runs each")
    return grouped


def finite(S, T, n, policy):
    """Ideal service in arrival order or latest waiting frame, arrival first on ties."""
    if policy == "fifo" or S <= T:
        i = np.arange(n)
        return i, S + i * max(S - T, 0)
    # The last arrival is served even if selection occurs after the window closes.
    final = int(np.ceil((n - 1) * T / S - 1e-11))
    starts = np.arange(final + 1) * S
    i = np.minimum(n - 1, np.floor(starts / T + 1e-11).astype(int))
    check(i[-1] == n - 1 and np.all(np.diff(i) > 0), "Invalid Latest sequence")
    return i, starts + S - i * T


def coverage(response, n, deadline, side="right"):
    return np.searchsorted(np.sort(response), deadline, side=side) * (100.0 / n)


def uniform(S, T, deadline):
    check(S > T, "The uniform-phase approximation requires overload")
    return np.clip(np.asarray(deadline) - S, 0, T) * (100 / S)


def event_check(S, T, n, policy, selected, response):
    # Cross-check the closed sequence by processing one service event at a time.
    free = 0.0
    i = 0
    served, elapsed = [], []
    while i < n:
        start = max(free, i * T)
        if policy == "latest":
            while i + 1 < n and (i + 1) * T <= start + 1e-8:
                i += 1
        free = start + S
        served.append(i)
        elapsed.append(free - i * T)
        i += 1
    check(np.array_equal(selected, served) and np.allclose(response, elapsed, rtol=0, atol=1e-7),
          "Event sequence disagrees with closed solution")


def p95(a):
    return np.quantile(a, 0.95, method="linear")


def predict(S, T, n, policy, method):
    j, response = finite(S, T, n, policy)
    if method == "uniform":
        check(policy == "latest" and S > T, "Invalid uniform-phase comparison")
        values = np.array([n * T / S, S + 0.95 * T, *uniform(S, T, [50, 100])])
        curve = uniform(S, T, GRID)
    else:
        event_check(S, T, n, policy, j, response)
        values = np.array([len(j), p95(response), *coverage(response, n, [50, 100])])
        curve = coverage(response, n, GRID)
    return values, curve, response


def supremum(obs, denominator, pred, n, S, T, method):
    # The difference is constant or affine between these knots. Check both
    # limits at each jump so that a 1 ms grid cannot miss a short disagreement.
    knots = np.unique(np.r_[obs, pred] if method == "finite" else np.r_[obs, S, S + T])
    candidates = []
    for side in ("left", "right"):
        y = coverage(obs, denominator, knots, side)
        yhat = coverage(pred, n, knots, side) if method == "finite" else uniform(S, T, knots)
        err = np.abs(y - yhat)
        i = int(err.argmax())
        candidates.append((err[i], knots[i], side))
    # For individual runs report the earliest maximizing knot. The condition
    # summary also records the side, preferring the inclusive limit on ties.
    if denominator == n:
        return max(candidates, key=lambda row: (row[0], -row[1]))
    return max(candidates)


def mean_curve(rows):
    """Compensated addition for nearly tied discrepancies at different deadlines."""
    total = np.zeros(rows.shape[1])
    correction = np.zeros_like(total)
    for row in rows:
        increment = row - correction
        updated = total + increment
        correction = (updated - total) - increment
        total = updated
    return total / len(rows)


def discrepancy(a):
    """Two-sided distance from a uniform CDF on the unit interval."""
    z = np.sort(a)
    i = np.arange(len(z)) / len(z)
    return max(np.max(i + 1 / len(z) - z), np.max(z - i))


def diagnostics(out, label, sample, S, T, ideal):
    j, A, start, end = (sample[c] for c in ("j", "A", "start", "end"))
    W, R, service = (sample[c] for c in ("W", "R", "service"))
    close = label["duration"] * 1_000_000_000
    gap = (start - np.maximum(A[j], np.r_[0, end[:-1]])) / 1e6
    summary = dict(**label, Sval=S, S_measured=service.mean(), bias=service.mean() - S,
                   cv_pct=100 * service.std(ddof=1) / service.mean(), svc_min=min(service),
                   svc_max=max(service), gap_avg=gap.mean(), gap_max=gap.max(),
                   jitter_max=max(A / 1e6 - np.arange(len(A)) * T),
                   max_interval_dev=max(abs(np.diff(A) / 1e6 - T)),
                   drain=sum(end >= close), starts_drain=sum(start >= close),
                   last_W=W[-1], last_R=R[-1], WgeT=sum(W >= T),
                   last_WgeT=int(W[-1] >= T), RgeSvalT=sum(R >= S + T),
                   RltSval=sum(R < S), K=len(j))
    if label["policy"] == "fifo":
        interarrival = np.diff(A) / 1e6
        rebuilt = np.maximum(0, W[:-1] + service[:-1] - interarrival) + gap[1:]
        check(np.allclose(rebuilt, W[1:], rtol=0, atol=1e-7), "FIFO accounting error")
        # Attribution diagnostic only. Never use test service for a prediction.
        reconstructed = np.zeros(len(W))
        for i in range(len(interarrival)):
            reconstructed[i + 1] = max(0, reconstructed[i] + service[i] - interarrival[i])
        summary.update(ideal_rec_max_ms=max(abs(reconstructed - W)),
                       linear_MAE_ms=np.abs(ideal - R).mean(), pred_slope=max(S - T, 0),
                       observed_slope=np.polyfit(np.arange(len(W)), R, 1)[0],
                       last_err=abs(R[-1] - ideal[-1]), monotone=int(np.all(np.diff(R) >= 0)),
                       start_wait=W[0])
    else:
        summary["near_bound_excess"] = max(W[:-1] - np.diff(A)[j[:-1]] / 1e6)
        out["latest_last"].append(dict(
            **label, seq=j[-1], s_ms=start[-1] / 1e6, e_ms=end[-1] / 1e6,
            W_ms=W[-1], S_ms=service[-1], R_ms=R[-1], T=T, K=len(j), Kpred=len(ideal),
            started_after_close=int(start[-1] >= close), finished_after_close=int(end[-1] >= close),
            ideal_last_W=ideal[-1] - S))
        # Exclude only the final arrival from phase diagnostics, never from coverage.
        u = W[:-1] / T
        phase = (start[:-1] / 1e6 / T) % 1
        u0 = (ideal[:-1] - S) / T
        bins = np.histogram(u, bins=np.arange(11) * 0.1)[0]
        out["phases"].append(dict(
            **label, n=len(u), over=int(S > T), W_disc=discrepancy(u),
            phase_disc=discrepancy(phase), ideal_disc=discrepancy(u0),
            mean_frac=u.mean(), q95_frac=p95(u), W_max=max(W[:-1]),
            first_circular_moment=abs(np.mean(np.exp(2j * np.pi * u))),
            successive_step_concentration=abs(np.mean(np.exp(2j * np.pi * np.diff(u)))),
            corr_WS=np.corrcoef(u, service[:-1])[0, 1],
            S_mean=service.mean(), S_sd=service.std(ddof=1),
            **{f"bin{i}": count for i, count in enumerate(bins)}))
    out["mechanisms"].append(summary)


METRICS = ("K", "R95", "C50", "C100")


def values(array, prefix="", suffix=""):
    return {prefix + name + suffix: value for name, value in zip(METRICS, array)}


def condition(out, descriptor, samples, val):
    split, key, hz, duration, policy = descriptor
    n, T = hz * duration, 1000 / hz
    S = val.mean(axis=1).mean()
    base = dict(zip(FIELDS, descriptor))
    source = "validation" if split == "familiar" else "transfer"
    regime = "over" if S > T else "under"
    obs = [samples[r]["R"] for r in REPEATS]
    metrics = np.array([[len(R), p95(R), *coverage(R, n, [50, 100])] for R in obs])
    curves = np.array([coverage(R, n, GRID) for R in obs])
    mean = metrics.mean(0)
    y = mean_curve(curves)
    methods = ("finite", "uniform") if policy == "latest" and S > T else ("finite",)
    for method in methods:
        pred, yhat, ideal = predict(S, T, n, policy, method)
        group = dict(**base, method=method)
        info = dict(**group, regime=regime, source=source, Sval=S, T=T, n=n)
        for i, r in enumerate(REPEATS):
            if method == "finite":
                diagnostics(out, dict(**base, run=r), samples[r], S, T, ideal)
            delta = abs(yhat - curves[i])
            sup, at, _ = supremum(obs[i], n, ideal, n, S, T, method)
            out["runs"].append(dict(
                **info, run=r, **values(metrics[i]), **values(pred, "pred_"),
                **values(abs(pred - metrics[i]), "abs_"), MAE_grid=delta.mean(),
                max_grid=delta.max(), D_max_grid=GRID[delta.argmax()], sup_all_D=sup, D_sup=at))
        error = abs(y - yhat)
        for d, lo, hi in zip(GRID, curves.min(0), curves.max(0)):
            out["deadlines"].append(dict(**group, D=d, actual=y[d], obs_min=lo,
                                         obs_max=hi, pred=yhat[d], abs_err=error[d]))
        # Same n in every run. Pooling here gives the mean of the three CDFs.
        # The reported response quantile is always calculated within each run.
        sup, at, side = supremum(np.concatenate(obs), n * len(obs), ideal, n, S, T, method)
        out["conditions"].append(dict(
            **info, **values(mean), **values(pred, "pred_"),
            **values(abs(pred - metrics).mean(0), "run_MAE_"),
            **values(abs(pred - mean), "abs_"), **values(metrics.std(axis=0, ddof=1), suffix="_sd"),
            gridMAE=error.mean(), gridMax=error.max(), gridMaxD=GRID[error.argmax()],
            sup_pp=sup, D_ms=at, side=side))
        if source == "validation":
            estimates = np.array([predict(s, T, n, policy, method)[0] for s in val.mean(axis=1)])
            out["val_sensitivity"].append(dict(
                **group, regime=regime, **values(estimates.min(0), "min_"),
                **values(estimates.max(0), "max_")))


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        for scope in (str(row["duration"]), row["regime"], "all"):
            groups[row["split"], row["method"], row["policy"], scope].append(row)
    for (split, method, policy, scope), subset in sorted(groups.items()):
        result = dict(split=split, method=method, policy=policy, scope=scope, conditions=len(subset))
        for m in METRICS:
            worst = max(subset, key=lambda r: r["abs_" + m])
            result[m + "_MAE"] = np.mean([r["abs_" + m] for r in subset])
            result[m + "_max"] = worst["abs_" + m]
            result[m + "_worst"] = "{key}-{hz}-{duration}".format(**worst)
            result[m + "_MAE_runs"] = np.mean([r["run_MAE_" + m] for r in subset])
        result["gridMAE"] = np.mean([r["gridMAE"] for r in subset])
        result["gridMax"] = max(r["gridMax"] for r in subset)
        yield result


def calculate():
    for s, t, n in [(40, 50, 4), (50, 50, 20), (75, 50, 240), (100, 50, 8),
                    (150, 50, 2), (50, 40, 1), (80, 50, 7)]:
        for policy in ("fifo", "latest"):
            event_check(s, t, n, policy, *finite(s, t, n, policy))
    tables = defaultdict(list)
    val = validation()
    for key, series in sorted(val.items()):
        for r, a in zip(REPEATS, series):
            tables["validation_runs"].append(dict(key=key, run=r, n=len(a), mean=a.mean(),
                                                   sd=a.std(ddof=1), p95=p95(a), max=a.max()))
    for split in ("familiar", "held-out"):
        for desc, samples in sorted(replays(split).items()):
            condition(tables, desc, samples, val[desc[1]])
    tables["aggregate"] = list(aggregate(tables["conditions"]))
    expected = {"conditions": 68, "runs": 204, "phases": 84, "latest_last": 84,
                "mechanisms": 156, "validation_runs": 12, "deadlines": 68 * len(GRID)}
    for table, count in expected.items():
        check(len(tables[table]) == count, f"Unexpected size for {table}")
    return tables


def write(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".14g") if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def verify(rows):
    expected = list(read(Path(__file__).with_name("conditions.csv")))
    check(len(rows) == len(expected), "Unexpected reference length")
    for i, (actual, ref) in enumerate(zip(rows, expected), start=2):
        check(actual.keys() == ref.keys(), "Unexpected columns")
        for field, value in actual.items():
            ok = (value == ref[field] if isinstance(value, str) else
                  np.isclose(value, float(ref[field]), atol=1e-9, rtol=1e-10))
            check(ok, f"Mismatch at row {i}, field {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT) or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        parser.error("Choose a new or empty directory outside this package")
    results = calculate()
    verify(results["conditions"])
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        write(out / (name + ".csv"), rows)
    print("Verified 52 finite cases and 16 uniform-phase comparisons across 156 replay runs.")


if __name__ == "__main__":
    main()
