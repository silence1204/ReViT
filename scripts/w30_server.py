"""CPU-only W30 replay of the frozen W29 archive. No downloads or model calls."""
import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from infer.cache import file_sha256
from scripts import w18_server as old
from scripts import w29_server as prior
from scripts import w30_report as report
from scripts import w30_transfer as t
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w16_server import cache_version
from scripts.w23_server import read_json
from scripts.w24_server import read_csv

PIN = "4b6a9c9a196cf3efb099f007cf8762793261deb5"
DIAGNOSTIC = ("d81517364a8bed5ae9dae3c0e18f7279dd40b8a36ef6327f25f2e236a9c3c3df",
              "207eb494f8157f686b4fa5816f31f7d0dfaa39bf2a191b52d13bce92981e9200")


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                                   text=True).strip()


def inputs(args):
    folder, parent = args.w29_dir, args.source_dir
    run = read_json(folder / "run.json")
    batch = run["batch"]
    check(run["protocol"] == "W29" and run["stage"] == "validate" and run["commit"] == PIN
          and batch in ("W26", "W28") and cache_version(run) == run["cache_version"], "Wrong W29 run")
    frozen = run["frozen"]
    if batch == "W26":
        check((frozen["schedule.json"], frozen["predictions.npz"]) == DIAGNOSTIC and run["count"] == 22,
              "Wrong W26 diagnostic archive")
    for name in ("schedule.json", "predictions.npz", "timing.csv", "decisions.json"):
        check(file_sha256(folder / name) == frozen[name], f"Changed W29 {name}")
    check(file_sha256(parent / "run.json") == run["source_run"], "Wrong W29 parent")
    src = read_json(parent / "run.json")
    check(src["protocol"] == batch and src["stage"] == "validate"
          and src["commit"] == run["source_commit"] == (prior.W28 if batch == "W28" else prior.W26[0])
          and src["frozen"] == run["source_files"] and src["cache_version"] == cache_version(src)
          and all(src[f] == run[f] for f in ("vggt_source", "weights")), "Wrong W29 parent metadata")
    for name in ("manifest.json", "images.json"):
        check(file_sha256(parent / name) == src["frozen"][name], f"Changed parent {name}")
    clips = read_json(parent / "manifest.json")["clips"]
    images = read_json(parent / "images.json")
    plans = read_json(folder / "schedule.json")
    dates = {c["seq"] for c in clips}
    check(0 < len(clips) == run["count"] == len(plans) == len({(c["seq"], c["kind"]) for c in clips})
          and set(plans) == set(images) == {c["clip"] for c in clips}
          and run["gt"] == {s: src["gt"][s] for s in dates}, "Incomplete W29 clips")
    for c in clips:
        name = c["clip"]
        plan = plans[name]
        check(c["kind"] in ("stop", "slow") and len(c["paths"]) == 60
              and [g["path"] for g in images[name]] == c["paths"]
              and plan["ids"] == prior.k.schedule(plan["runs"])
              and plan["times"] == [int(Path(p).stem) for p in c["paths"]], "Wrong W29 schedule")
    decisions = read_json(folder / "decisions.json")
    events = {(r["clip"], r["stream"]): r for r in decisions}
    check(len(events) == len(decisions) and set(events) == {(k, s) for k in plans for s in prior.k.STREAMS},
          "Incomplete W29 decisions")
    return run, src, clips, images, plans, events


def windows(args, run, src, images, plans):
    """Resolve memory hits back to the first disk read, even when it was in dense."""
    times = read_csv(args.w29_dir / "timing.csv")
    origin, base = {}, {}
    current, past = run["cache_version"], src["cache_version"]
    for r in times:
        name, key, sig = r["clip"], r["signature"], r["old_signature"]
        if r["source"] == "memory":
            check(key in origin and origin[key][2] == r["sha256"], "Unknown W29 memory hit")
        else:
            check(key not in origin and r["source"] in ("historical", "gpu", "cached"), "Wrong W29 cache source")
            if r["source"] == "historical":
                path = args.source_dir.parent / "cache" / past / sig[:2] / (sig + ".npz")
                origin[key] = (path, sig, r["sha256"])
            else:
                path = args.w29_dir.parent / "cache" / current / key[:2] / (key + ".npz")
                origin[key] = (path, key, r["sha256"])
        if r["stream"] == "motion" and r["role"].isdigit():
            i = int(r["role"])
            ids = plans[name]["ids"]["motion"][2*i:2*i+8]
            group = [images[name][j] for j in ids]
            check(len(ids) == 8 and ids == list(map(int, r["indices"].split()))
                  and prior.signature(current, group) == key and prior.signature(past, group) == sig
                  and (name, i) not in base, "Wrong W29 motion window")
            base[name, i] = (ids, *origin[key])
    expected = {(name, i) for name, p in plans.items() for i in range((len(p["ids"]["motion"])-6)//2)}
    check(set(base) == expected and len(times) == run["windows"], "Incomplete W29 timing")
    return base


def freeze(args, out, run, src, images, plans, events):
    base = windows(args, run, src, images, plans)
    selected = {k: events[k, "motion"] for k in plans}
    donors = {k: e["amounts"]["target"] for k, e in selected.items() if e["amounts"]["target"] is not None}
    arrays, receipts, gap = {}, [], 0.
    with np.load(args.w29_dir / "predictions.npz", allow_pickle=False) as z:
        for name, plan in sorted(plans.items()):
            group = []
            count = (len(plan["ids"]["motion"])-6)//2
            check(count == selected[name]["base_windows"], "Wrong W29 budget")
            for i in range(count):
                ids, path, sig, digest = base[name, i]
                check(path.is_file(), f"Missing W29 cache {path}")
                group.append(dict(frame_idxs=ids, **prior.historical(path, sig, digest)))
                receipts.append(dict(clip=name, window=i, path=str(path), sha256=digest))
            poses = t.predict(group, plan, selected[name], donors)
            for m in t.REPLAY:
                delta = np.abs(poses[m] - z[f"{name}_motion_{m}"])
                check(delta.shape == (59, 4, 4) and np.isfinite(delta).all(), "Invalid W29 replay")
                gap = max(gap, float(delta.max()))
            for m, (stream, method) in t.ARCHIVE.items():
                poses[m] = z[f"{name}_{stream}_{method}"]
            arrays.update({name + "_" + m: p for m, p in poses.items()})
            print("W30 replay", name, count, flush=True)
    check(gap <= 1e-7, f"W29 replay mismatch {gap}")
    write_table(out / "windows.csv", receipts)
    atomic_json(out / "events.json", list(events.values()))
    np.savez_compressed(out / "predictions.npz", **arrays)
    return gap, len(receipts), len(donors)


def run(args):
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W30 output", out, flush=True)
    previous, src, clips, images, plans, events = inputs(args)
    gap, count, n = freeze(args, out, previous, src, images, plans, events)
    meta = dict(protocol="W30", commit=revision(), batch=previous["batch"], count=len(clips),
                source=str(args.w29_dir), source_commit=PIN, source_files=previous["frozen"],
                gt=previous["gt"], mean=t.MEAN, max_replay_error=gap, windows=count, donors=n,
                frozen={f: file_sha256(out / f) for f in ("windows.csv", "events.json", "predictions.npz")})
    atomic_json(out / "run.json", meta)
    print("W30 predictions frozen", flush=True)
    truth = old.load_truth(args.boreas_root, previous["gt"])
    report.generate(out, meta, clips, truth)
    for name, digest in meta["frozen"].items():
        check(file_sha256(out / name) == digest, f"Changed W30 {name}")
    scores = read_csv(out / "tracks.csv")
    check(len(scores) == len(clips)*len(t.METHODS) and {(r["clip"], r["method"]) for r in scores}
          == {(c["clip"], m) for c in clips for m in t.METHODS}, "Incomplete W30 tracks")
    summary = read_json(out / "summary.json")
    check(sum(summary.get(k, {}).get("n", 0) for k in ("stop", "slow")) == len(clips)
          and meta["commit"] in (out / "W30_RESULT.md").read_text(encoding="utf-8"), "Incomplete W30 report")
    print("W30 verified", meta["batch"], len(clips), flush=True)
    print("W30 complete. Return", out / "W30_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("w29-dir", "source-dir", "boreas-root", "out-dir"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())
