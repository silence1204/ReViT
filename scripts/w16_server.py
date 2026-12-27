"""W16 CPU replay and separate held-out GPU evaluation."""
import argparse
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
from scripts import w9_local_actions as w9
from scripts import w14_inference as inf
from scripts import w15_policy as w15
from scripts import w16_reference as ref
from scripts import w16_report as report
from scripts.w9_action_manifest import atomic_json, image_timeline, GROUPS
from scripts.w12_policy import ROOT, write_table
from scripts.w13_server import identity, check, sha
from scripts.w14_server import provenance
from scripts.w15_server import audit_timeline, fetch_missing

DATES = ("boreas-2021-01-26-11-22", "boreas-2021-03-30-14-23", "boreas-2021-04-29-15-55",
         "boreas-2021-06-17-17-52", "boreas-2021-09-14-20-00", "boreas-2021-10-22-11-36")
PATH_DIGEST = "5e6afa88bd575d6678682924d861658ad6b6173b9f7c5cf34661a3e3aec3823d"
SOURCE = "14a8826182ffd2a62ce38b7e4fd818feb59dc9aa"
FROZEN = "2dbb5d6dadb172d5f6b837ab9c0b1ac6f85924a893c1e9634887eb68af67e8f8"


def read_old(path, key, name, ids, mapping, version):
    check(ids == ref.orders(key[3])[name], f"Wrong W15 order {key}/{name}")
    expected = sha(json.dumps([version, name, ids, [mapping[str(i)] for i in ids]],
                              sort_keys=True).encode())
    with np.load(path, allow_pickle=False) as data:
        check(str(data["signature"]) == expected, f"W15 signature mismatch {path}")
        record = dict(T_wc=data["T_wc"])
    check(inf.valid(record, False), f"Bad W15 output {path}")
    return dict(frame_idxs=ids, **record)


def replay_inputs(folder):
    """Read only the five orders needed for CPU diagnosis. Never repair W15 cache files."""
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    check(meta["commit"] == SOURCE and meta["protocol"] == "W15" and not meta["preflight_only"],
          "Expected the completed W15-R1 run")
    check(file_sha256(folder / "windows.json") == meta["windows_sha256"] and
          file_sha256(folder / "frozen.csv") == meta["frozen_sha256"] == FROZEN, "W15 archive mismatch")
    version = meta["cache_version"]
    check(version == cache_version(meta), "W15 model version mismatch")
    groups = w15.batches()
    expected = {c["key"] for batch in groups.values() for c in batch}
    results = {}
    for row in json.loads((folder / "windows.json").read_text(encoding="utf-8")):
        key = (row["seq"], row["group"], row["stride"], row["base"])
        check(key in expected and key not in results, "Incorrect W15 clip")
        base = folder.parent / "cache" / version / w9.clip_name(key)
        results[key] = {n: read_old(base / (n+".npz"), key, n, row["windows"][n], row["frames"], version)
                        for n in ref.OLD_NAMES}
    check(set(results) == expected and set(meta["validation_gt"]) == set(w15.DATES), "Missing W15 data")
    return results, meta


def new_plan(root, out, fetch):
    check(set(DATES).isdisjoint(w15.DATES), "Date overlap with W15")
    plan, manifest, gt, paths, audit = {}, [], {}, [], {}
    for seq in DATES:
        rel = f"{seq}/applanix/camera_poses.csv"
        if fetch and not (root / rel).is_file():
            fetch_missing(root, rel)
        gt[seq] = file_sha256(root / rel)
        times = image_timeline(root, seq)
        audit[seq] = audit_timeline(seq, times, 1000, 3920)
        for i in range(10):
            base = 1000 + i*300
            key = (seq, GROUPS[i%5], 20, base)
            orders = ref.orders(base)
            frames = {j: dict(path=f"{seq}/camera/{times[j]}.png") for j in range(base, base+221, 20)}
            check(set(frames) == {j for ids in orders.values() for j in ids}, "Unknown W16 frame")
            paths.extend(f["path"] for f in frames.values())
            plan[key] = frames
            manifest.append(dict(**identity(key, i//5), frames=frames, windows=orders))
    check(len(plan) == 60 and len(set(paths)) == len(paths) == 720, "Incomplete W16 plan")
    digest = sha("\n".join(sorted(paths)).encode())
    check(digest == PATH_DIGEST, f"New image path digest mismatch: {digest}")
    atomic_json(out / "timeline.json", audit)
    atomic_json(out / "manifest.json", manifest)
    return plan, gt, [p for p in paths if not (root / p).is_file()]


def infer(plan, root, cache, runner, version):
    results, stats = {}, []
    for key, mapping in plan.items():
        results[key] = {}
        for name, ids in ref.orders(key[3]).items():
            sig = sha(json.dumps([version, name, ids, [mapping[i] for i in ids]],
                                 sort_keys=True).encode())
            path = cache / w9.clip_name(key) / (name + ".npz")
            paths = [str(root / mapping[i]["path"]) for i in ids]
            data, hit, seconds = inf.cached_call(path, sig, False,
                                                  lambda: inf.capture(runner, paths, False))
            results[key][name] = dict(frame_idxs=ids, **data)
            stats.append(dict(clip=w9.clip_name(key), window=name, signature=sig,
                              hit=int(hit), seconds=seconds))
        print(f"W16 {len(stats)}/660 windows, {sum(r['hit'] for r in stats)} reused", flush=True)
    check(len(stats) == 660, "Missing W16 calls")
    return results, stats


def cache_version(meta):
    return sha(json.dumps({k: meta[k] for k in ("commit", "weights", "vggt_source",
                                                "torch", "gpu", "cuda")}, sort_keys=True).encode())


def gpu_stage(args, plan, missing, root, out, meta):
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
                    print(f"W16 downloaded {n}/{len(missing)}", flush=True)
    for mapping in plan.values():
        for frame in mapping.values():
            frame["sha256"] = file_sha256(root / frame["path"])
    atomic_json(out / "images.json", {w9.clip_name(k): m for k, m in plan.items()})
    meta.update(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(args.gpu),
                cuda=torch.version.cuda, images_sha256=file_sha256(out / "images.json"))
    version = cache_version(meta)
    meta["cache_version"] = version
    atomic_json(out / "run.json", meta)
    torch.cuda.reset_peak_memory_stats()
    runner = VGGTRunner(device=f"cuda:{args.gpu}")
    start = time.perf_counter()
    results, stats = infer(plan, root, args.out_dir.resolve() / "cache" / version, runner, version)
    torch.cuda.synchronize()
    meta.update(wall_sec=time.perf_counter()-start, reused=sum(r["hit"] for r in stats),
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write_table(out / "timing.csv", stats)
    return results


def run(args):
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W16 output", out, flush=True)
    root = args.boreas_root.resolve()
    meta = dict(protocol="W16", stage=args.stage, commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    if args.stage == "replay":
        check(args.w15_dir is not None, "Replay requires --w15-dir")
        results, previous = replay_inputs(args.w15_dir.resolve())
        meta.update(gt=previous["validation_gt"], source=SOURCE, cache_version=previous["cache_version"])
    else:
        plan, gt, missing = new_plan(root, out, args.fetch)
        model = provenance(root, DATES)
        check(model["gt"] == gt, "Changed timeline")
        meta.update(**model, manifest_sha256=file_sha256(out / "manifest.json"), paths_sha256=PATH_DIGEST)
        atomic_json(out / "run.json", meta)
        print(f"W16 preflight OK: 60 clips, 720 images, 660 windows, {len(missing)} missing PNGs", flush=True)
        if args.stage == "preflight":
            return
        results = gpu_stage(args, plan, missing, root, out, meta)
    atomic_json(out / "run.json", meta)
    truth = {}
    for date, digest in meta["gt"].items():
        path = root / date / "applanix/camera_poses.csv"
        check(file_sha256(path) == digest, f"GT file mismatch {path}")
        truth[date] = load_camera_poses(str(path))[1]
    filename = report.generate(out, results, truth, meta)
    print("W16 complete. Return", out / filename, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("replay", "preflight", "validate"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--w15-dir", type=Path)
    parser.add_argument("--boreas-root", type=Path, default=Path("/var/tmp/ljq2/data/boreas"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--gpu", type=int)
    run(parser.parse_args())
