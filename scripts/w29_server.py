"""W29 image-only compression and matched-cost extra queries on a frozen clip manifest."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from infer.cache import file_sha256
from scripts import w18_server as old
from scripts import w22_depth as depth
from scripts import w27_server as archive
from scripts import w29_keyframes as k
from scripts import w29_report as report
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check, sha
from scripts.w14_server import provenance
from scripts.w16_server import cache_version
from scripts.w17_report import table
from scripts.w23_server import read_json
from scripts.w24_server import read_csv
from scripts.w25_server import start_gpu, finish_gpu

W26 = archive.PINS["W26"]
W28 = "4510b66c56e2615f09213c0a870c382ab26c3621"


def history(folder, root):
    src = read_json(folder / "run.json")
    batch = src["protocol"]
    check(src["stage"] == "validate" and batch in ("W26", "W28")
          and src["commit"] == (W26[0] if batch == "W26" else W28), "Bad W29 source run")
    frozen = src["frozen"]
    if batch == "W26":
        check((frozen["predictions.npz"], frozen["manifest.json"], src["pairs"]) == W26[1:],
              "Not the pinned W26 source")
    check(src["manifest_sha256"] == frozen["manifest.json"] and cache_version(src) == src["cache_version"],
          "Wrong source schedule or cache version")
    required = ["manifest.json", "images.json", "predictions.npz", "measurements.json", "timing.csv"]
    if batch == "W28":
        required.append("adjusted.npz")
    for name in required:
        check(file_sha256(folder / name) == frozen[name], f"Changed source {name}")
    clips = read_json(folder / "manifest.json")["clips"]
    images = read_json(folder / "images.json")
    n = 2 * src["pairs"] if batch == "W26" else src["count"]
    check(0 < n <= 48 and len(images) == len(clips) == n == len({(c["seq"], c["kind"]) for c in clips})
          and set(images) == {c["clip"] for c in clips}, "Incomplete W29 source")
    dates = sorted({c["seq"] for c in clips})
    meta = provenance(root, dates)
    check(meta["gt"] == {s: src["gt"][s] for s in dates}
          and all(meta[f] == src[f] for f in ("weights", "vggt_source")), "W29 model or pose CSV mismatch")
    paths = set()
    for c in clips:
        frames = images[c["clip"]]
        check(c["kind"] in ("stop", "slow") and len(frames) == 60 and
              [g["path"] for g in frames] == c["paths"], "Bad source image mapping")
        for g in frames:
            path = root / g["path"]
            check(path.is_file() and file_sha256(path) == g["sha256"], f"Missing or changed image {path}")
            paths.add(g["path"])
    check(len(paths) == 60*n, "W29 duplicate image")
    meta.update(protocol="W29", batch=batch, count=n, source=str(folder), source_commit=src["commit"],
                source_run=file_sha256(folder / "run.json"), source_files=frozen, threshold=k.THRESHOLD)
    return src, clips, images, meta


def schedule(root, images):
    plans = {}
    for key, frames in sorted(images.items()):
        ts = [int(Path(g["path"]).stem) for g in frames]
        check(all(a < b for a, b in zip(ts, ts[1:])), "Nonmonotone W29 image timestamps")
        desc = [k.thumbnail(root / g["path"]) for g in frames]
        runs = k.static_runs(desc)
        ids = k.schedule(runs)
        plans[key] = dict(times=ts, runs=runs, ids=ids)
        print("W29 schedule", key, len(ids["motion"]), "keyframes", runs, flush=True)
    return plans


def receipt(out, meta, plans):
    budget = 0
    rows = []
    for name, plan in plans.items():
        count = len(plan["ids"]["motion"])
        unique = set(tuple(ids) for ids in plan["ids"].values())
        upper = sum((len(ids)-6)//2 + 1 + 4*int(k.placement(ids, plan["runs"]) is not None) for ids in unique)
        budget += upper
        rows.append([name, count, 60-count, str(plan["runs"]), upper])
    lines = ["# ReViT W29 关键帧计划", "", f"- 提交 {meta['commit']}，输出 {out}",
             f"- 输入 {meta['batch']}，{meta['count']} 条。清单 SHA-256 {meta['schedule_sha256']}",
             f"- 预计最多 {budget} 个八帧窗，尚未扣去跨方案重用和历史缓存。尚未执行 GPU 推理。"]
    lines += table("片段|保留帧|删帧|近静止区间|查询与基础窗上限", rows)
    (out / "W29_READY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("W29 preflight OK", out / "W29_READY.md", flush=True)


def signature(version, group):
    return sha(json.dumps([version, "s3", depth.STEP, group], sort_keys=True).encode())


def historical(path, sig, digest):
    """Never modify a previous run's cache."""
    check(file_sha256(path) == digest, f"Changed historical cache {path}")
    with np.load(path, allow_pickle=False) as z:
        check(str(z["signature"]) == sig, "Wrong historical cache signature")
        w = {f: z[f] for f in depth.FIELDS}
    check(depth.valid(w), "Bad historical cache contents")
    return w


def infer(root, out, folder, src, images, plans, runner, meta):
    ledger = {r["signature"]: r["sha256"] for r in read_csv(folder / "timing.csv")}
    compatible = all(src[f] == meta[f] for f in ("gpu", "cuda", "torch"))
    version, past = meta["cache_version"], src["cache_version"]
    arrays, timing, decisions = {}, [], []
    for name, plan in sorted(plans.items()):
        memory = {}
        for stream in k.STREAMS:
            ids = plan["ids"][stream]

            def capture(indices, role):
                group = [images[name][i] for i in indices]
                paths = [str(root / g["path"]) for g in group]
                key, sig = signature(version, group), signature(past, group)
                tick = time.perf_counter()
                if key in memory:
                    data, digest = memory[key]
                    how = "memory"
                else:
                    previous = folder.parent / "cache" / past / sig[:2] / (sig + ".npz")
                    if compatible and sig in ledger and previous.is_file():
                        digest = ledger[sig]
                        data = historical(previous, sig, digest)
                        how = "historical"
                    else:
                        path = out.parent / "cache" / version / key[:2] / (key + ".npz")
                        data, hit = depth.cached(path, key, lambda: depth.capture(runner, paths, "s3"))
                        digest, how = file_sha256(path), "cached" if hit else "gpu"
                    memory[key] = (data, digest)
                timing.append(dict(clip=name, stream=stream, role=role, source=how,
                                   indices=" ".join(map(str, indices)), signature=key, old_signature=sig,
                                   sha256=digest, seconds=time.perf_counter()-tick))
                return data

            windows = [capture(ids[i:i+8], str(i//2)) for i in range(0, len(ids)-7, 2)]
            decision, poses = k.predict(ids, plan["runs"], windows, capture)
            decisions.append(dict(clip=name, stream=stream, **decision))
            for method, z in poses.items():
                arrays[f"{name}_{stream}_{method}"] = k.restore(z, ids, plan["times"])
        print(f"W29 inference {name} unique windows {len(memory)}", flush=True)
    np.savez_compressed(out / "predictions.npz", **arrays)
    write_table(out / "timing.csv", timing)
    atomic_json(out / "decisions.json", decisions)
    return timing


def verify(out, meta, plans):
    for name, digest in meta["frozen"].items():
        check(file_sha256(out / name) == digest, f"Changed W29 {name}")
    check(meta["frozen"]["schedule.json"] == meta["schedule_sha256"], "Changed W29 keyframes")
    decisions = read_json(out / "decisions.json")
    ids = {(name, s) for name in plans for s in k.STREAMS}
    check(len(ids) == len(decisions) and {(r["clip"], r["stream"]) for r in decisions} == ids,
          "Incomplete W29 decisions")
    expected = set()
    for r in decisions:
        name, s = r["clip"], r["stream"]
        n = (len(plans[name]["ids"][s])-6)//2
        check(n == r["base_windows"], "Changed W29 window budget")
        expected.update((name, s, str(j)) for j in range(n))
        expected.update((name, s, m) for m in ("native", "target", *k.GRID) if r[m] is not None)
    times = read_csv(out / "timing.csv")
    check(len(times) == len(expected) and {(r["clip"], r["stream"], r["role"]) for r in times}
          == expected, "W29 role budget mismatch")
    tracks = read_csv(out / "tracks.csv")
    check(len(tracks) == len(ids)*len(k.METHODS) and {(r["clip"], r["stream"], r["method"]) for r in tracks}
          == {(c, s, m) for c, s in ids for m in k.METHODS}, "Incomplete W29 tracks")
    summary = read_json(out / "summary.json")
    check(sum(summary.get(kind, {}).get("n", 0) for kind in ("stop", "slow")) == meta["count"]
          and meta["commit"] in (out / "W29_RESULT.md").read_text(encoding="utf-8"), "Incomplete W29 report")


def run(args):
    folder, root = args.source_dir.resolve(), args.boreas_root.resolve()
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W29 output", out, flush=True)
    src, clips, images, meta = history(folder, root)
    tick = time.perf_counter()
    plans = schedule(root, images)
    elapsed = time.perf_counter() - tick
    atomic_json(out / "schedule.json", plans)
    meta.update(stage=args.stage, schedule_sha256=file_sha256(out / "schedule.json"))
    print("W29 source", meta["batch"], meta["count"], flush=True)
    if args.stage == "preflight":
        atomic_json(out / "run.json", meta)
        receipt(out, meta, plans)
        return out
    check(args.plan_dir is not None and read_json(args.plan_dir / "run.json") == dict(meta, stage="preflight")
          and file_sha256(args.plan_dir / "schedule.json") == meta["schedule_sha256"], "W29 preflight mismatch")
    runner = start_gpu(args, meta)
    meta.update(cache_version=cache_version(meta), selection_sec=elapsed)
    atomic_json(out / "run.json", meta)
    tick = time.perf_counter()
    timing = infer(root, out, folder, src, images, plans, runner, meta)
    finish_gpu(args, meta)
    meta.update(wall_sec=time.perf_counter()-tick, windows=len(timing))
    for key in ("gpu", "historical", "memory", "cached"):
        meta["inferred" if key == "gpu" else key] = sum(r["source"] == key for r in timing)
    meta["frozen"] = {k: file_sha256(out / k) for k in
                      ("schedule.json", "decisions.json", "timing.csv", "predictions.npz")}
    atomic_json(out / "run.json", meta)
    print("W29 predictions frozen", flush=True)
    truth = old.load_truth(root, meta["gt"])
    report.generate(out, meta, clips, truth, folder)
    verify(out, meta, plans)
    print("W29 verified clips", meta["count"], flush=True)
    print("W29 complete. Return", out / "W29_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "validate"), required=True)
    for option in ("source-dir", "boreas-root", "out-dir"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--plan-dir", type=Path)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    if args.stage == "validate":
        check(args.gpu is not None and args.gpu >= 0, "Set --gpu")
    run(args)
