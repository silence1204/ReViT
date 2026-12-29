"""W27 CPU replay. Freeze the W25-to-W26 comparison before opening pose CSVs."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from infer.cache import file_sha256
from scripts import w18_server as old
from scripts import w25_bridge as bridge
from scripts import w26_server as prev
from scripts import w26_transfer as t
from scripts import w27_calibration as cal
from scripts import w27_report as report
from scripts.w9_action_manifest import atomic_json
from scripts.w13_server import check
from scripts.w23_server import read_json
from scripts.w24_server import read_csv

# Commit, prediction archive, selection manifest, paired dates.
PINS = {
    "W25": (prev.SOURCE, prev.DIGEST, prev.MANIFEST, 10),
    "W26": ("8200fde77f38f5d248b88c270626da09e56561fd",
            "7632443e540c857380d94629e39479a48bb4704c6b8df8e604ebd953eb94f52c",
            "02b46e8b20c270abd142c6f192d23d86d402e2b9a3eb1a45ea7e7dd814c0b80e", 11),
}


def selected(clips, gt, batch):
    dates = sorted({c["seq"] for c in clips})
    kinds = ("stop", "moving" if batch == "W25" else "slow")
    check(len(dates) == PINS[batch][3] and len({c["clip"] for c in clips}) == len(clips) == 2 * len(dates)
          and set(dates) <= set(gt) and {(c["seq"], c["kind"]) for c in clips}
          == {(s, k) for s in dates for k in kinds}, f"Incomplete {batch} pairs")
    return {s: gt[s] for s in dates}


def inputs(folder, plan, batch):
    run = read_json(folder / "run.json")
    commit, digest, manifest, count = PINS[batch]
    check(run["protocol"] == batch and run["stage"] == "validate" and run["commit"] == commit
          and run["frozen"]["predictions.npz"] == digest, f"Wrong {batch} archive")
    refs = run["w23_files"] if batch == "W25" else run["frozen"]
    check(refs["manifest.json"] == manifest, f"Wrong {batch} manifest")
    if batch == "W26":
        check((run["source"], run["source_digest"]) == PINS["W25"][:2] and run["pairs"] == count
              and run["manifest_sha256"] == manifest, "W26 calibration source mismatch")
    files = {}
    for path, expected in ((folder / "measurements.json", run["frozen"]),
                           (folder / "predictions.npz", run["frozen"]),
                           (plan / "links.json", refs), (plan / "manifest.json", refs)):
        files[str(path)] = expected[path.name]
        check(file_sha256(path) == files[str(path)], f"Changed {path}")
    clips = read_json(plan / "manifest.json")["clips"]
    gt = selected(clips, run["gt"], batch)
    ids = {c["clip"] for c in clips}
    events = [e for e in read_json(folder / "measurements.json") if e["mode"] == "s3"]
    links = [r for r in read_json(plan / "links.json") if r.get("mode", "s3") == "s3"]
    check(len(events) == len(ids) and {e["clip"] for e in events} == ids
          and len(links) == len(ids) * 26, f"Incomplete {batch} observations")
    methods = cal.BASE if batch == "W26" else ("hard", "forward", "gate", "full")
    keys = ["vectors"] + [m + k for m in methods for k in ("_x", "_edges")]
    records = {}
    with np.load(folder / "predictions.npz", allow_pickle=False) as data:
        for e in events:
            name = e["clip"]
            prefix = name + ("_s3_" if batch == "W25" else "_")
            track = {k: data[prefix + k] for k in keys}
            obs = cal.validate([r for r in links if r["clip"] == name], track["hard_x"], e)
            obs.update(clip=name, forward=e["forward"])
            controls = dict(forward=e["forward"])
            if batch == "W26":
                controls["dev_gt"] = t.DEV_GT if obs["a"] is not None else None
            for method, correction in controls.items():
                x, edges = bridge.render(track, obs["a"], obs["b"], correction)
                check(np.allclose(x, track[method + "_x"], atol=1e-9, rtol=0)
                      and np.allclose(edges, track[method + "_edges"], atol=1e-8, rtol=1e-7),
                      f"Wrong {batch} {method} replay {name}")
            records[name] = (track, obs)
    return clips, records, dict(gt=gt, files=files, commit=commit, weights=run["weights"],
                               vggt_source=run["vggt_source"])


def freeze(out, records):
    arrays, decisions = {}, []
    for name, (track, obs) in sorted(records.items()):
        corrections = cal.offsets(obs, obs["forward"])
        decisions.append(dict(**obs, **corrections))
        for method, amount in corrections.items():
            x, edges = bridge.render(track, obs["a"], obs["b"], amount)
            arrays[f"{name}_{method}_x"] = x
            arrays[f"{name}_{method}_edges"] = edges
    atomic_json(out / "decisions.json", decisions)
    np.savez_compressed(out / "predictions.npz", **arrays)
    return {f: file_sha256(out / f) for f in ("decisions.json", "predictions.npz")}


def verify(out, meta):
    for name, digest in meta["frozen"].items():
        check(file_sha256(out / name) == digest, f"Changed W27 {name}")
    for batch in ("W25", "W26"):
        for path, digest in meta[batch]["files"].items():
            check(file_sha256(Path(path)) == digest, f"Changed source {path}")
    dates = set(meta["W26"]["gt"])
    pooled = dates | set(meta["W25"]["gt"])
    rows = read_csv(out / "tracks.csv")
    expected = {(s, k, m) for s in dates for k in t.KINDS for m in cal.METHODS}
    check(len(rows) == len(expected) and {(r["seq"], r["kind"], r["method"]) for r in rows} == expected,
          "Incomplete W27 tracks")
    folds = read_json(out / "folds.json")
    seen = []
    for fold in folds:
        check(set(fold["train"]) == pooled - set(fold["test"]), "Invalid W27 split")
        seen.extend(fold["test"])
    check(sorted(seen) == sorted(pooled), "Incomplete W27 folds")
    held = read_csv(out / "sites.csv")
    check(len(held) == len(pooled) and {r["seq"] for r in held} == pooled, "Incomplete W27 site replay")
    crossed = read_json(out / "exchange.json")
    check(len(crossed) == len(dates)**2 and {(r["recipient"], r["donor"]) for r in crossed}
          == {(s, d) for s in dates for d in dates}, "Incomplete W27 exchange")
    check(read_json(out / "summary.json")["dates"] == len(dates)
          and meta["commit"] in (out / "W27_RESULT.md").read_text(encoding="utf-8"), "Incomplete W27 report")


def run(args):
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W27 output", out, flush=True)
    source, target = args.w25_dir.resolve(), args.w26_dir.resolve()
    clips25, dev, a = inputs(source, args.w23_dir.resolve(), "W25")
    clips26, test, b = inputs(target, target, "W26")
    check(set(a["gt"]).isdisjoint(b["gt"]) and all(a[k] == b[k] for k in ("weights", "vggt_source")),
          "W25 and W26 share dates or differ in model")
    frozen = freeze(out, test)
    meta = dict(protocol="W27", commit=old.revision(), W25=a, W26=b, frozen=frozen,
                constant=t.DEV_GT, typical=t.FIXED, core_px=cal.CORE_PX)
    atomic_json(out / "run.json", meta)
    print("W27 frozen", len(test), "clips", frozen["predictions.npz"], flush=True)
    truth = old.load_truth(args.boreas_root.resolve(), {**a["gt"], **b["gt"]})
    report.generate(out, meta, truth, clips25, dev, clips26, test)
    verify(out, meta)
    print("W27 verified", len(b["gt"]), "pairs and", len(truth), "site-held-out dates", flush=True)
    print("W27 complete. Return", out / "W27_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("w23-dir", "w25-dir", "w26-dir", "boreas-root", "out-dir"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())
