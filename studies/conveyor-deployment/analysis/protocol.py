"""Reconcile partition membership, compiler entries and measured model identities."""
from collections import Counter
from stat_common import CLASSES, groupby, lookup, read, require, save


def partition(base, output):
    rows = read(base / "partition.csv")
    familiar = base.name == "familiar"
    require(len(rows) == len(lookup(rows, ["image_id"])) == 2252, "membership")
    for field in ["sha256", "pixels"]:
        require(len({row[field] for row in rows}) == len(rows), field)
    for field in (["group", "source", "event"] if familiar else ["group"]):
        for key, members in groupby(rows, [field]).items():
            require(key[0] and len({r["split"] for r in members}) == 1, "cross-split group", field, key)
    for field, source, n in [("calibration", "train", 500), ("diagnostic", "val", 35)]:
        selected = [r for r in rows if r[field] != ""]
        require(sorted(int(r[field]) for r in selected) == list(range(n)), field)
        require(all(r["split"] == source for r in selected), field, source)
    require(all(sum(int(r[c]) for c in CLASSES) == int(r["boxes"]) for r in rows), "box counts")
    train = {r["visual"] for r in rows if r["split"] == "train"}
    summaries = []
    for (split,), selected in groupby(rows, ["split"]).items():
        if split != "train":
            require(sorted(int(r["order"]) for r in selected) == list(range(len(selected))), split)
        for scope in ["all"] + sorted({r["group"] for r in selected}):
            part = [r for r in selected if scope == "all" or r["group"] == scope]
            summary = dict(split=split, scope=scope, images=len(part),
                           groups=len({r["group"] for r in part}), sources=len({r["source"] for r in part}),
                           events=len({r["event"] for r in part}) if familiar else None,
                           visual_groups=len({r["visual"] for r in part}),
                           seen_visual=sum(r["visual"] in train for r in part),
                           boxes=sum(int(r["boxes"]) for r in part))
            for c in CLASSES:
                positives = [r for r in part if int(r[c])]
                summary[c] = sum(int(r[c]) for r in part)
                summary[c + "_images"] = len(positives)
                summary[c + "_groups"] = len({r["group"] for r in positives})
                summary[c + "_sources"] = len({r["source"] for r in positives})
            summaries.append(summary)
    save(output / "support.csv", summaries)
    return {r["sha256"]: r for r in rows}


def overlap(partitions, out):
    a, b = partitions["familiar"], partitions["held-out"]
    require(a.keys() == b.keys(), "source image set")
    require(all(a[i][k] == b[i][k] for i in a for k in ["label_sha256", "pixels", *CLASSES]), "source identity")
    pairs = Counter((a[i]["split"], b[i]["split"]) for i in a)
    save(out / "overlap.csv", [dict(familiar=s, held_out=t, images=pairs[s, t])
                               for s in ["train", "val", "test"] for t in ["train", "val", "test"]])


def deployment(base, output):
    training = lookup(read(base / "training.csv"), ["training"])
    builds = lookup(read(base / "models.csv"), ["model"])
    logs = lookup(read(base / "board/runs.csv"), ["id"])
    plan = groupby(read(base / "matrix.csv"), ["model"])
    ops = groupby(read(base / "operators.csv"), ["model"])
    attrs = groupby(read(base / "tensor_attributes.csv"), ["model"])
    require(len(builds) == 12 and set(builds) == set(plan) == set(ops) == set(attrs), "models")
    for row in read(base / "detection/index.csv"):
        key = row["model"],
        digest = training[key]["last_sha256"] if row["mode"] == "torch" else builds[key]["rknn_sha256"]
        require(row["model_sha256"] == digest, "static detector", key)
    results = []
    for key, build in builds.items():
        ref = training[build["training"],]
        require(all(build[k] == ref[k] for k in ["last_sha256", "onnx_sha256"]), "source model", key)
        require(len(list(filter(None, build["requested_fp16"].split("|")))) == int(build["prefix_nodes"]), "prefix", key)
        for row in plan[key]:
            require(logs[row["id"],]["model_sha256"] == build["rknn_sha256"], "board model", row["id"])
        tensors = [r["attribute"].split() for r in attrs[key]]
        require([t[0] for t in tensors] == ["input", "native"] + ["output"] * 9, "tensor order")
        entries = ops[key]
        conv = [r for r in entries if r["op"].startswith("Conv")]
        types = Counter(r["dtype"] for r in entries)
        results.append(dict(model=key[0], training=build["training"], variant=build["variant"],
                            prefix_nodes=build["prefix_nodes"], endpoint=build["endpoint"],
                            size_bytes=build["bytes"], entries=len(entries), fp16_entries=types["FLOAT16"],
                            int8_entries=types["INT8"], other_entries=len(entries)-types["FLOAT16"]-types["INT8"],
                            fp16_conv=sum(r["dtype"] == "FLOAT16" for r in conv),
                            int8_conv=sum(r["dtype"] == "INT8" for r in conv), convs=len(conv),
                            runtime_input=tensors[0][4], native_input=tensors[1][4],
                            runtime_outputs="|".join(t[4] for t in tensors[2:]),
                            runs=len(plan[key]), input_bytes=int(tensors[0][7]), native_bytes=int(tensors[1][7]),
                            output_bytes=sum(int(t[7]) for t in tensors[2:])))
    save(output / "deployment.csv", results)
