"""Additional measurements for the familiar protocol only."""
from collections import Counter
from decimal import Decimal
from statistics import mean, stdev, median
from stat_common import CLASSES, groupby, lookup, read, require, save, ref_id


def validation(base, output, plans):
    order = sorted([r for r in read(base / "partition.csv") if r["split"] == "val"], key=lambda r: int(r["order"]))
    records = groupby(read(base / "board/validation.csv.gz"), ["id"])
    runs = []
    for p in plans:
        if p["phase"] != "valservice":
            continue
        frames = records[p["id"],]
        require(len(order) == len(frames) == int(p["count"]), "validation images")
        services = []
        for i, (img, r) in enumerate(zip(order, frames)):
            require(img["image_id"] == r["image_id"] and int(r["seq"]) == i, "validation order")
            elapsed = Decimal(r["end_ms"]) - Decimal(r["start_ms"])
            require(elapsed >= Decimal(r["total_ms"]), "service interval")
            services.append(elapsed)
        runs.append(dict(**p, service_ms_mean=float(mean(services))))
    require(len(runs) == len(records) == 12, "validation processes")
    save(output / "validation_runs.csv", runs)
    estimates = []
    for (model, mode), group in groupby(runs, ["model", "mode"]).items():
        require(sorted(int(r["rep"]) for r in group) == [1, 2, 3], "validation replicates")
        S = mean(r["service_ms_mean"] for r in group)
        for hz in [10, 20, 30]:
            load = hz * S / 1000
            estimates.append(dict(model=model, mode=mode, rate_hz=hz, S_ms=S, nominal_images_s=1000/S,
                                  rho_val=load, capacity_fraction=min(1, 1/load)))
    save(output / "validation_load_inputs.csv", estimates)


def candidates(base, output, plans):
    rows = read(base / "board/candidates.csv.gz")
    refs = lookup(read(base / "board/predict.csv.gz"), ["id", "image_id"])
    labels = lookup(read(base / "detection/images.csv.gz"), ["id", "image_id"])
    groups = groupby(rows, ["model"])
    require(len(groups) == 12 and set(groups) == {(p["model"],) for p in plans if p["phase"] == "candidates"}, "candidate checks")
    results = []
    for (model,), frames in groups.items():
        require(len(frames) == 310, "candidate images")
        for i, r in enumerate(frames):
            key = ref_id(model, "test"), r["image_id"]
            require(int(r["seq"]) == i and all(r[k] == refs[key][k] for k in ["seq", "raw_sha256", "det_hash"]), "probe identity")
            require(r["workpoint_kept"] == labels[key]["pred25"] and r["nms_after"] == labels[key]["pred"], "retained")
            require(int(r["nms_before"]) == sum(int(r[k]) for k in ["nms_after", "nms_suppressed", "degenerate", "unexamined_at_cap"]), "candidate partition")
        result = dict(model=model, images=len(frames), grid_positions=sum(int(r["grid_positions"]) for r in frames))
        for k in ["nms_before", "nms_after", "workpoint_kept", "top_class_ties", "nms_suppressed",
                  "at_cap", "unexamined_at_cap", "degenerate"]:
            x = [int(r[k]) for r in frames]
            for name, func in [("sum", sum), ("mean", mean), ("p50", median), ("max", max)]:
                result[k + "_" + name] = func(x)
        result.update(zero_images=sum(int(r["nms_after"]) == 0 for r in frames),
                      max_fp64_dfl_pixel_error=max(float(r["fp64_dfl_max_abs_px"]) for r in frames))
        results.append(result)
    save(output / "candidates.csv", results)


def class_counts(base, output):
    labels = groupby(read(base / "detection/classes.csv.gz"), ["id", "image_id"])
    index = lookup(read(base / "detection/index.csv"), ["id"])
    images = read(base / "detection/images.csv.gz")
    for img in images:
        rows = labels[img["id"], img["image_id"]]
        require([r["cls"] for r in rows] == ["0", "1", "2", "3"], "class sequence")
        for k in ["gt", "pred", "pred25", "tp25"]:
            require(sum(int(r[k]) for r in rows) == int(img[k]), "class sum", img["id"], k)
    fixed = []
    for (id_, cls), rows in groupby([r for block in labels.values() for r in block], ["id", "cls"]).items():
        m = index[id_,]
        gt, pred, tp = [sum(int(r[k]) for r in rows) for k in ["gt", "pred25", "tp25"]]
        fixed.append(dict(id=id_, model=m["model"], mode=m["mode"], split=m["split"], cls=cls, name=CLASSES[int(cls)],
                          images=len(rows), gt=gt, pred25=pred, tp=tp, fp=pred-tp, fn=gt-tp,
                          precision=tp/pred if pred else None, recall=tp/gt if gt else None,
                          f1=2*tp/(gt+pred) if gt+pred else None))
    save(output / "fixed_by_class.csv", fixed)
    totals = []
    frames = groupby(read(output / "event_trace.csv"), ["id"])
    for run in read(output / "replay_runs.csv"):
        counts = [Counter() for _ in CLASSES]
        ref = ref_id(run["model"], "test", run["mode"])
        for ev in frames[run["id"],]:
            served = ev["state"] != "replaced"
            timely = ev["state"] == "timely"
            early = served and Decimal(ev["response_ms"]) <= 50
            for row in labels[ref, ev["image_id"]]:
                g, m, p = [int(row[k]) for k in ["gt", "tp25", "pred25"]]
                counts[int(row["cls"])].update(dict(
                    annotations=g, tp25_all_if_processed=m, annotations_completed=g*served,
                    annotations_by50=g*early, annotations_by100=g*timely, tp25_by50=m*early,
                    tp25_by100=m*timely, tp25_late=m*(served and not timely), tp25_replaced_reference=m*(not served),
                    always_unmatched_reference=g-m, annotations_late=g*(served and not timely),
                    annotations_replaced=g*(not served), pred25_by100=p*timely, unmatched25_by100=(p-m)*timely,
                    tp25_in_drain=m*(timely and not int(ev["in_window"]))))
        for k in set(counts[0]) & set(run):
            require(sum(c[k] for c in counts) == int(run[k]), "class reconciliation", k)
        for i, count in enumerate(counts):
            head = {k: run[k] for k in ["id", "model", "mode", "hz", "duration", "policy", "rep"]}
            totals.append(dict(**head, cls=i, name=CLASSES[i], **count,
                               timely_annotation_pct=100*count["tp25_by100"]/count["annotations"] if count["annotations"] else None))
    save(output / "replay_class_runs.csv", totals)
    identity = ["model", "mode", "hz", "duration", "policy", "cls", "name"]
    summary = []
    for key, runs in groupby(totals, identity).items():
        row = dict(zip(identity, key))
        row["runs"] = len(runs)
        for k in [*counts[0], "timely_annotation_pct"]:
            vals = [r[k] for r in runs]
            if k != "timely_annotation_pct":
                row[k + "_sum"] = sum(vals)
            for suffix, func in [("mean", mean), ("sd", stdev)]:
                row[k + "_" + suffix] = func(vals) if None not in vals else None
        summary.append(row)
    save(output / "replay_classes.csv", summary)


def run(base, output):
    plans = read(base / "supplement.csv")
    validation(base, output, plans)
    candidates(base, output, plans)
    class_counts(base, output)
