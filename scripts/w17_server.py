"""W17. Pin timelines, infer shared controls, freeze predictions, then load GT."""
import argparse
import csv
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np

from geometry.boreas_gt import load_camera_poses
from infer.cache import file_sha256
from scripts import w14_inference as inf
from scripts import w16_server as old
from scripts import w16_reference as ref
from scripts import w17_graph as graph
from scripts import w17_report as report
from scripts.w9_action_manifest import atomic_json, image_timeline
from scripts.w12_policy import ROOT, write_table
from scripts.w13_server import check, sha
from scripts.w14_server import provenance
from scripts.w15_server import audit_timeline, fetch_missing

DATES = ("boreas-2021-04-08-12-44", "boreas-2021-04-13-14-49", "boreas-2021-04-20-14-11",
         "boreas-2021-05-06-13-19", "boreas-2021-08-05-13-34", "boreas-2021-11-23-14-27")
PATH_DIGEST = "1eb8fb640a55aafdb80141a927f4cb77dce9f2752fd5e6ba19a915e29cdc0608"
SOURCE = report.SOURCE


def new_plan(root, out, fetch):
    check(set(DATES).isdisjoint(set(old.DATES) | set(old.w15.DATES)), "Reused W15/W16 date")
    orders = {b: graph.orders(b) for b in graph.BASES}
    return build_plan(root, out, fetch, DATES, graph.NODES, orders, PATH_DIGEST, 81)


def build_plan(root, out, fetch, dates, nodes, orders, path_digest, per_track):
    """Shared six-track preflight. Keep CSV indices and ordered inputs in the manifest."""
    plan, gt, paths, audit = {}, {}, [], {}
    for seq in dates:
        rel = f"{seq}/applanix/camera_poses.csv"
        if fetch and not (root / rel).is_file():
            fetch_missing(root, rel)
        gt[seq] = file_sha256(root / rel)
        times = image_timeline(root, seq)
        audit[seq] = audit_timeline(seq, times, nodes[0], nodes[-1])
        plan[seq] = {i: dict(path=f"{seq}/camera/{times[i]}.png") for i in nodes}
        paths.extend(v["path"] for v in plan[seq].values())
    check(len(set(paths)) == len(paths) == 360, "Incomplete plan")
    digest = sha("\n".join(sorted(paths)).encode())
    check(digest == path_digest, f"path digest mismatch: {digest}")
    calls = [tuple(ids) for block in orders.values() for ids in block.values()]
    check(len(set(calls)) == len(calls) == per_track and set().union(*calls) == set(nodes),
          "Invalid window plan")
    atomic_json(out / "timeline.json", audit)
    atomic_json(out / "manifest.json", dict(images=plan, orders=orders, timelines=gt))
    return plan, gt, [p for p in paths if not (root / p).is_file()]


def infer(plan, root, cache, runner, version):
    orders = {b: graph.orders(b) for b in graph.BASES}
    return infer_windows(plan, root, cache, runner, version, orders, "W17", 486)


def infer_windows(plan, root, cache, runner, version, orders, tag, total):
    results, stats = {}, []
    for seq, frames in plan.items():
        for b, calls in orders.items():
            block = results[seq, b] = {}
            for name, ids in calls.items():
                sig = sha(json.dumps([version, name, ids, [frames[i] for i in ids]],
                                     sort_keys=True).encode())
                path = cache / seq / str(b) / (name+".npz")
                paths = [str(root / frames[i]["path"]) for i in ids]
                data, hit, seconds = inf.cached_call(path, sig, False,
                                                      lambda: inf.capture(runner, paths, False))
                block[name] = dict(frame_idxs=ids, **data)
                stats.append(dict(seq=seq, base=b, window=name, signature=sig, hit=int(hit), seconds=seconds))
            print(f"{tag} {len(stats)}/{total} windows, {sum(r['hit'] for r in stats)} reused", flush=True)
    check(len(stats) == total, f"Missing {tag} calls")
    return results, stats


def gpu_stage(args, plan, missing, root, out, meta, predict=None):
    import torch
    from infer.vggt_runner import VGGTRunner
    check(args.gpu is not None and 0 <= args.gpu < torch.cuda.device_count(), "Set the allocated --gpu")
    torch.cuda.set_device(args.gpu)
    check(torch.cuda.is_bf16_supported(), "VGGT needs bfloat16")
    if missing:
        check(args.fetch, "Pass --fetch to get missing PNGs")
        with ThreadPoolExecutor(max_workers=4) as pool:
            for n, _ in enumerate(pool.map(partial(fetch_missing, root), missing), 1):
                if n % 30 == 0 or n == len(missing):
                    print(f"{meta['protocol']} downloaded {n}/{len(missing)}", flush=True)
    for mapping in plan.values():
        for frame in mapping.values():
            frame["sha256"] = file_sha256(root / frame["path"])
    atomic_json(out / "images.json", plan)
    meta.update(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(args.gpu),
                cuda=torch.version.cuda, images_sha256=file_sha256(out / "images.json"))
    version = old.cache_version(meta)
    meta["cache_version"] = version
    atomic_json(out / "run.json", meta)
    torch.cuda.reset_peak_memory_stats()
    runner = VGGTRunner(device=f"cuda:{args.gpu}")
    start = time.perf_counter()
    predict = predict or infer
    results, stats = predict(plan, root, args.out_dir.resolve() / "cache" / version, runner, version)
    torch.cuda.synchronize()
    meta.update(wall_sec=time.perf_counter()-start, reused=sum(r["hit"] for r in stats),
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write_table(out / "timing.csv", stats)
    return results


def freeze(results, out, meta):
    """Store all long & local edges before accessing any reference poses."""
    arrays, stats, links = {}, {}, []
    for seq in DATES:
        stats[seq] = {}
        for name in graph.LONG:
            order, mode = name.split("_")
            windows = [results[seq, b][k] for b in graph.BASES for k in graph.ORDERS[order]]
            edges, info, constraints = graph.fuse(windows, mode)
            arrays[f"{seq}_{name}"] = edges
            stats[seq][name] = info
            links.extend(dict(seq=seq, method=name, **r) for r in constraints)
        for b in graph.BASES:
            windows = results[seq, b]
            arrays[f"{seq}_{b}_positions"] = windows["C"]["T_wc"][:, :3, 3]
            for name in graph.SHORT:
                order, _, kind = name.partition("_")
                edges, info = ref.fuse(windows, order, kind or "legacy", b)
                arrays[f"{seq}_{b}_{name}"] = edges
                stats[seq][f"{b}_{name}"] = info
    np.savez_compressed(out/"predictions.npz", **arrays)
    write_table(out/"links.csv", links)
    atomic_json(out/"diagnostics.json", stats)
    meta.update(predictions_sha256=file_sha256(out/"predictions.npz"),
                diagnostics_sha256=file_sha256(out/"diagnostics.json"))
    atomic_json(out/"run.json", meta)


def verify(out, commit):
    def read(name):
        return json.loads((out/name).read_text(encoding="utf-8"))

    def exact(name, fields, expected):
        with (out/name).open(encoding="utf-8-sig", newline="") as f:
            keys = [tuple(row[k] for k in fields) for row in csv.DictReader(f)]
        check(len(keys) == len(expected) and set(keys) == expected, f"Incomplete or duplicate {name}")

    meta = read("run.json")
    check(meta["commit"] == commit and meta["stage"] == "validate" and meta["protocol"] == "W17",
          "Wrong W17 version")
    check(meta["paths_sha256"] == PATH_DIGEST and set(meta["gt"]) == set(DATES), "Wrong W17 split")
    for name in ("predictions.npz", "diagnostics.json", "manifest.json", "images.json"):
        check(meta[name.split(".")[0]+"_sha256"] == file_sha256(out/name), f"Changed {name}")
    exact("long.csv", ["seq", "method"], {(s, m) for s in DATES for m in graph.LONG})
    exact("short.csv", ["seq", "base", "method"],
          {(s, str(b), m) for s in DATES for b in graph.BASES for m in graph.SHORT})
    exact("timing.csv", ["seq", "base", "window"],
          {(s, str(b), k) for s in DATES for b in graph.BASES for k in graph.orders(b)})
    exact("links.csv", ["seq", "method", "i", "j"],
          {(s, m, str(i), str(i+d)) for s in DATES for m in graph.LONG
           for d in (1, 2) for i in range(27-d)})
    summary = read("summary.json")
    check(summary["primary"] == graph.PRIMARY and set(summary["long"]) == set(graph.LONG)
          and set(summary["short"]) == set(graph.SHORT) and set(summary["dates"]) == set(DATES)
          and commit in (out/"W17_RESULT.md").read_text(encoding="utf-8"), "Invalid W17 summary")


def run(args):
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W17 output", out, flush=True)
    root = args.boreas_root.resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    meta = dict(protocol="W17", stage=args.stage, commit=commit)
    if args.stage == "replay":
        check(args.w16_dir is not None, "Set --w16-dir")
        history = args.w16_dir.resolve()
        meta.update(source=SOURCE, clips_sha256=file_sha256(history/"clips.csv"))
        atomic_json(out/"run.json", meta)
        report.replay(history, out, old.DATES, commit)
        print("W17 complete. Return", out/"W17_REPLAY.md", flush=True)
        return
    plan, gt, missing = new_plan(root, out, args.fetch)
    model = provenance(root, DATES)
    check(model["gt"] == gt and model["commit"] == commit, "Changed timeline or revision")
    meta.update(**model, manifest_sha256=file_sha256(out/"manifest.json"), paths_sha256=PATH_DIGEST)
    atomic_json(out/"run.json", meta)
    print(f"W17 preflight OK: 6 tracks, 360 images, 486 windows, {len(missing)} missing PNGs", flush=True)
    if args.stage == "preflight":
        return
    results = gpu_stage(args, plan, missing, root, out, meta)
    freeze(results, out, meta)
    truth = {}
    for seq, digest in gt.items():
        path = root / seq / "applanix/camera_poses.csv"
        check(file_sha256(path) == digest, f"GT file mismatch {path}")
        truth[seq] = load_camera_poses(str(path))[1]
    report.generate(out, truth, meta)
    verify(out, commit)
    print("W17 verified validate", flush=True)
    print("W17 complete. Return", out/"W17_RESULT.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("replay", "preflight", "validate"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--w16-dir", type=Path)
    parser.add_argument("--boreas-root", type=Path, default=Path("/var/tmp/ljq2/data/boreas"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--gpu", type=int)
    run(parser.parse_args())
