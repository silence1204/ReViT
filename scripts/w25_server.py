"""W25 event-driven two-sided scale transfer. Reuse immutable W23/W24 predictions."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from infer.cache import file_sha256
from scripts import w18_server as old
from scripts import w22_depth as d
from scripts import w23_pairs as pairs
from scripts import w24_server as prev
from scripts import w25_bridge as b
from scripts import w25_report as report
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check, sha
from scripts.w14_server import provenance
from scripts.w17_report import table
from scripts.w23_server import read_json

SOURCE = "567f5f19197f18d414c31ce54bab521140ecffb0"
DIGEST = "b45111cd1457b74252977ab7b99b24e59fc87b3d4b85bbe8f42446f7f35c8a7b"


def anchor(cache, version, mode, sig, digest):
    path = cache / version / mode / sig[:2] / (sig + ".npz")
    check(path.is_file() and file_sha256(path) == digest, f"Missing or changed W23 anchor {path}")
    with np.load(path, allow_pickle=False) as z:
        check(str(z["signature"]) == sig, f"Wrong W23 signature {path}")
        w = {k: z[k] for k in d.FIELDS}
    check(d.valid(w), f"Invalid W23 anchor {path}")
    return w


def history(args):
    h23, h24 = args.w23_dir.resolve(), args.w24_dir.resolve()
    plan, frames, sigs, origin = prev.history(h23)
    meta = read_json(h24 / "run.json")
    check(meta["protocol"] == "W24" and meta["commit"] == SOURCE and meta["source"] == prev.SOURCE
          and meta["cache_version"] == origin["cache_version"] and meta["source_files"] == origin["frozen"]
          and meta["frozen"]["predictions.npz"] == DIGEST, "Wrong W24 archive")
    for name in ("predictions.npz", "switches.csv", "cache.csv"):
        check(file_sha256(h24 / name) == meta["frozen"][name], f"Changed W24 {name}")
    gt = {c["seq"]: origin["gt"][c["seq"]] for c in plan["clips"]}
    model = provenance(args.boreas_root.resolve(), sorted(gt))
    check(gt == meta["gt"] == model["gt"] and all(model[k] == origin[k] for k in ("weights", "vggt_source")),
          "Changed W23 weights, model or timeline")
    run = dict(protocol="W25", stage=args.stage, source=SOURCE, w23_dir=str(h23), w24_dir=str(h24),
               w24_files=meta["frozen"], w23_files=origin["frozen"], anchor_version=origin["cache_version"],
               **model)
    return run, plan, frames, sigs


def schedule(args, meta, frames, sigs):
    """Use only hard switches to select positions, without the W23 scene or GT interval."""
    h24 = args.w24_dir
    ledger = prev.read_csv(h24 / "cache.csv")
    keys = {(r["clip"], r["mode"], int(r["window"])): r for r in ledger}
    check(len(ledger) == len(keys) and set(keys) == set(sigs), "Incomplete W24 cache ledger")
    switches = prev.read_csv(h24 / "switches.csv")
    links = read_json(args.w23_dir / "links.json")
    check(len(switches) == len(links) == 52 * len(frames), "Incomplete W24 switches")
    events, anchors = [], {}
    with np.load(h24 / "predictions.npz", allow_pickle=False) as data:
        for clip, images in frames.items():
            for mode in d.MODES:
                prefix = f"{clip}_{mode}_"
                flags = [r for r in switches if r["clip"] == clip and r["mode"] == mode]
                evidence = [r for r in links if r["clip"] == clip and r["mode"] == mode]
                mask = [int(r["hard"]) for r in flags]
                expected = [int(r["depth"] is not None and r["parallax"] is not None
                                and r["parallax"] <= d.PATCH) for r in evidence]
                check(all([int(r["link"]) for r in block] == list(range(26)) for block in (flags, evidence))
                      and mask == expected and np.allclose(np.diff(data[prefix + "hard_x"]),
                      pairs.switch(evidence, "full"), atol=1e-8, rtol=1e-7), f"Changed W24 switches {prefix}")
                span = b.select(mask)
                event = dict(clip=clip, mode=mode, a=None, b=None, frames=[], anchors=[])
                if span is not None:
                    a, c = span
                    selected = [images[j] for j in b.indices(a, c)]
                    for frame in selected:
                        path = args.boreas_root / frame["path"]
                        check(path.is_file() and file_sha256(path) == frame["sha256"],
                              f"Missing or changed W23 image {path}")
                    event.update(a=a, b=c, frames=selected)
                    for i in span:
                        record = keys[clip, mode, i]
                        group = images[2 * i:2 * i + 8]
                        sig = sha(json.dumps([meta["anchor_version"], mode, d.STEP, group], sort_keys=True).encode())
                        check(sig == sigs[clip, mode, i] == record["signature"], f"Changed W23 anchor {prefix}{i}")
                        anchors[clip, mode, i] = anchor(args.cache_root, meta["anchor_version"], mode, sig, record["sha256"])
                        event["anchors"].append(dict(window=i, signature=sig, sha256=record["sha256"]))
                events.append(event)
    return events, anchors


def start_gpu(args, meta):
    from infer.vggt_runner import VGGTRunner
    check(args.gpu is not None and 0 <= args.gpu < torch.cuda.device_count(), "Set the allocated --gpu")
    torch.cuda.set_device(args.gpu)
    check(torch.cuda.is_bf16_supported(), "VGGT needs bfloat16")
    torch.cuda.reset_peak_memory_stats()
    meta.update(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(args.gpu), cuda=torch.version.cuda)
    return VGGTRunner(device=f"cuda:{args.gpu}")


def finish_gpu(args, meta):
    torch.cuda.synchronize(args.gpu)
    meta["peak_mib"] = torch.cuda.max_memory_allocated(args.gpu) / 2**20


def queries(args, meta, events, anchors, data):
    runner = start_gpu(args, meta)
    start = time.perf_counter()
    version = sha(json.dumps(meta, sort_keys=True).encode())
    cache = args.out_dir.resolve() / "cache" / version
    measurements, timing = [], []
    for event in events:
        clip, mode, a, c = (event[k] for k in ("clip", "mode", "a", "b"))
        row = dict(clip=clip, mode=mode, a=a, b=c, original=None, forward=None, reverse=None, paired_depth=None, bridge=None)
        if a is not None:
            estimates = []
            for reverse in (False, True):
                frames = event["frames"][::-1] if reverse else event["frames"]
                sig = sha(json.dumps([version, mode, d.STEP, frames], sort_keys=True).encode())
                path = cache / mode / sig[:2] / (sig + ".npz")
                paths = [str(args.boreas_root.resolve() / f["path"]) for f in frames]
                tick = time.perf_counter()
                w, hit = d.cached(path, sig, lambda: d.capture(runner, paths, mode))
                elapsed = time.perf_counter() - tick
                estimates.append(b.measure(anchors[clip, mode, a], anchors[clip, mode, c], w, reverse))
                timing.append(dict(clip=clip, mode=mode, reverse=int(reverse), hit=int(hit), seconds=elapsed,
                                   signature=sig, sha256=file_sha256(path)))
            x = data[f"{clip}_{mode}_hard_x"]
            original = float(x[c] - x[a])
            row.update(original=original, **b.offsets(original, *estimates))
            print(f"W25 queries {len(timing)}/{meta['queries']} {clip} {mode} {a}->{c}", flush=True)
        measurements.append(row)
    finish_gpu(args, meta)
    meta.update(cache_version=version, wall_sec=time.perf_counter() - start, reused=sum(r["hit"] for r in timing))
    b.pool(measurements)
    return measurements, timing


def freeze(args, out, meta, events, anchors):
    arrays = {}
    with np.load(args.w24_dir / "predictions.npz", allow_pickle=False) as data:
        measurements, timing = queries(args, meta, events, anchors, data)
        for r in measurements:
            prefix = f"{r['clip']}_{r['mode']}_"
            track = {prefix_key[len(prefix):]: data[prefix_key] for prefix_key in data.files
                     if prefix_key.startswith(prefix)}
            for m in b.NEW:
                track[m + "_x"], track[m + "_edges"] = b.render(track, r["a"], r["b"], r[m])
            arrays.update({prefix + k: v for k, v in track.items() if not k.startswith("budget_")})
    check(len(timing) == meta["queries"] and file_sha256(args.w24_dir / "predictions.npz") == DIGEST,
          "Incomplete W25 measurements or changed W24 file")
    np.savez_compressed(out / "predictions.npz", **arrays)
    atomic_json(out / "measurements.json", measurements)
    write_table(out / "timing.csv", timing)
    meta["frozen"] = {f: file_sha256(out / f) for f in
                      ("events.json", "predictions.npz", "measurements.json", "timing.csv")}
    check(meta["frozen"]["events.json"] == meta["events_sha256"], "W25 schedule changed")
    atomic_json(out / "run.json", meta)
    print(f"W25 frozen {len(measurements)} tracks, {len(timing)} queries", flush=True)

def verify(out, meta, plan):
    for name, digest in meta["frozen"].items():
        check(file_sha256(out / name) == digest, f"Changed {name}")
    ids = {(c["clip"], m) for c in plan["clips"] for m in d.MODES}
    events = read_json(out / "events.json")
    active = {(e["clip"], e["mode"]) for e in events if e["a"] is not None}
    rows = read_json(out / "measurements.json")
    check(len(rows) == len(ids) and {(r["clip"], r["mode"]) for r in rows} == ids,
          "Incomplete W25 measurements")
    for file, field, expected in (
            ("tracks.csv", "method", {(c, m, k) for c, m in ids for k in b.METHODS}),
            ("timing.csv", "reverse", {(c, m, k) for c, m in active for k in ("0", "1")})):
        rows = prev.read_csv(out / file)
        check(len(rows) == len(expected) and {(r["clip"], r["mode"], r[field]) for r in rows} == expected,
              f"Incomplete W25 {file}")
    check(read_json(out / "summary.json")["dates"] == prev.PAIRS and
          meta["commit"] in (out / "W25_RESULT.md").read_text(encoding="utf-8"), "Incomplete W25 report")


def run(args):
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W25 output", out, flush=True)
    meta, plan, frames, sigs = history(args)
    events, anchors = schedule(args, meta, frames, sigs)
    atomic_json(out / "events.json", events)
    meta.update(events_sha256=file_sha256(out / "events.json"), queries=2 * sum(e["a"] is not None for e in events))
    atomic_json(out / "run.json", meta)
    if args.stage == "preflight":
        lines = ["# ReViT W25 预检回执", "", f"- 提交 {meta['commit']}，输出 {out}",
                 f"- 计划摘要 {meta['events_sha256']}",
                 f"- 已核验 W23 与 W24。预计新增 {meta['queries']} 次八帧推理。尚未运行 GPU 或评分。"]
        lines += table("片段|顺序|左窗|右窗", [[e[k] for k in ("clip", "mode", "a", "b")] for e in events])
        (out / "W25_READY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("W25 planned queries", meta["queries"], flush=True)
        print("W25 preflight OK", out / "W25_READY.md", flush=True)
        return out
    check(args.plan_dir is not None and meta["queries"] > 0, "Need W25 preflight with triggered events")
    past = read_json(args.plan_dir / "run.json")
    check(past == dict(meta, stage="preflight") and
          file_sha256(args.plan_dir / "events.json") == meta["events_sha256"], "W25 preflight mismatch")
    freeze(args, out, meta, events, anchors)
    truth = old.load_truth(args.boreas_root.resolve(), meta["gt"])
    report.generate(out, meta, plan, truth, read_json(out / "measurements.json"))
    verify(out, meta, plan)
    print("W25 verified pairs", prev.PAIRS, flush=True)
    print("W25 complete. Return", out / "W25_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "validate"), required=True)
    parser.add_argument("--w23-dir", type=Path, required=True)
    parser.add_argument("--w24-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True, help="W23 cache parent of version directory")
    parser.add_argument("--boreas-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--plan-dir", type=Path)
    parser.add_argument("--gpu", type=int)
    run(parser.parse_args())
