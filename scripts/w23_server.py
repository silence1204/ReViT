"""W23 matched stop/motion challenge. Separate offline curation from network evaluation."""
import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import torch

from infer.cache import file_sha256
from scripts import w15_policy, w16_server, w18_server as old, w19_archive as archive
from scripts import w22_depth as d
from scripts import w23_pairs as p
from scripts import w23_report as report
from scripts.w9_action_manifest import atomic_json, image_timeline
from scripts.w12_policy import write_table
from scripts.w13_server import check, sha
from scripts.w14_server import provenance
from scripts.w15_server import fetch_missing
from scripts.w17_report import table

SOURCE = "299f8b4c9b47d16e55f36c60deb5ee87e85cf309"
DIGEST = "28c5b03c7e4fb8ac98664cf7cf39b2f7d77e62e0e7f28825c0e25fa7ac8c48d9"
DATES = w15_policy.DATES+w16_server.DATES


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def curate(root, out, meta):
    """Select on ground-truth motion alone. These labels never enter the inference records."""
    clips, audit = [], {}
    for seq in DATES:
        times = image_timeline(root, seq)
        xyz = np.genfromtxt(root/seq/"applanix/camera_poses.csv", delimiter=",", skip_header=1,
                            usecols=(1, 2, 3), dtype=float)
        pair, audit[seq] = p.select(times, xyz)
        for row in pair:
            paths = [f"{seq}/camera/{times[i]}.png" for i in p.nodes(row["start"])]
            clips.append(dict(clip=f"c{len(clips):02d}", seq=seq, paths=paths, **row))
        print(f"W23 selection {seq} {audit[seq]}", flush=True)
    paths = [path for r in clips for path in r["paths"]]
    check(len(set(paths)) == len(paths) == 60*len(clips), "Repeated W23 image paths")
    plan = dict(clips=clips, audit=audit)
    atomic_json(out/"manifest.json", plan)
    meta.update(manifest_sha256=file_sha256(out/"manifest.json"), pairs=len(clips)//2,
                missing=sum(not (root/path).is_file() for path in paths))
    atomic_json(out/"run.json", meta)
    lines = ["# ReViT W23 选段回执", "", f"- 提交 {meta['commit']}，目录 {out}",
             f"- 选段清单 SHA-256 {meta['manifest_sha256']}",
             f"- {meta['pairs']} 个配对日期，{len(paths)} 张图片，缺少 {meta['missing']} 张，"
             f"预计 {len(clips)*54} 个八帧窗。尚未运行推理。",
             "- 候选数按起点统计，彼此可能重叠。每个日期最多采用一个配对。"]
    lines += table("日期|低运动候选|行驶候选|时间或位置异常|入选", [
        [s, a["stops"], a["controls"], a["bad"], int(a["selected"])] for s,a in audit.items()])
    lines += table("日期|类型|起点|路程 m|比较窗号", [
        [r["seq"], r["kind"], r["start"], r["meters"], f"{r['left']}→{r['right']}"] for r in clips])
    (out/"W23_READY.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("W23 paired dates", meta["pairs"], flush=True)
    print("W23 preflight OK", out/"W23_READY.md", flush=True)


def read_plan(folder, root, out, meta):
    prev = read_json(folder/"run.json")
    check(prev["stage"] == "preflight" and all(prev[k] == meta[k] for k in
          ("protocol","commit","source","gt","vggt_source","weights")), "W23 preflight mismatch")
    check(file_sha256(folder/"manifest.json") == prev["manifest_sha256"], "Changed W23 manifest")
    plan = read_json(folder/"manifest.json")
    clips = plan["clips"]
    selected = [s for s in DATES if plan["audit"][s]["selected"]]
    check(len(selected) == prev["pairs"] > 0 and [(c["seq"], c["kind"]) for c in clips] ==
          [(s, k) for s in selected for k in p.KINDS], "Unpaired W23 schedule")
    for i, seq in enumerate(selected):
        a, b = clips[2*i:2*i+2]
        check(abs(a["start"]-b["start"]) >= p.STRIDE*p.SIZE and
              (a["left"], a["right"]) == (b["left"], b["right"]), "Overlapping or unmatched clips")
        times = image_timeline(root, seq)
        for j, row in enumerate((a,b)):
            check(row["start"] >= p.START and row["clip"] == f"c{2*i+j:02d}" and
                  row["paths"] == [f"{seq}/camera/{times[t]}.png" for t in p.nodes(row["start"])],
                  "Incorrect W23 image mapping")
    atomic_json(out/"manifest.json", plan)
    check(file_sha256(out/"manifest.json") == prev["manifest_sha256"], "W23 plan copy mismatch")
    meta.update(manifest_sha256=prev["manifest_sha256"], pairs=len(selected), plan_dir=str(folder))
    return plan


def prepare(plan, root, out, fetch):
    paths = [path for c in plan["clips"] for path in c["paths"]]
    check(len(set(paths)) == len(paths), "W23 repeated input")
    missing = [rel for rel in paths if not (root/rel).is_file()]
    print(f"W23 missing images {len(missing)}/{len(paths)}", flush=True)
    if missing:
        check(fetch, "Missing W23 images, pass --fetch")
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, _ in enumerate(pool.map(partial(fetch_missing, root), missing), 1):
                if i % 30 == 0 or i == len(missing):
                    print(f"W23 downloaded {i}/{len(missing)}", flush=True)
    images = {r["clip"]: [dict(path=f, sha256=file_sha256(root/f)) for f in r["paths"]]
              for r in plan["clips"]}
    atomic_json(out/"images.json", images)
    return images


def infer(images, root, cache, runner, version, out):
    """Clip ID is used for storage only. Predict from 60 chronological images, no labels."""
    arrays, timing, links = {}, [], []
    total = len(images)*54
    for clip, frames in images.items():
        for mode in d.MODES:
            windows = []
            for i in range(27):
                group = frames[2*i:2*i+8]
                inputs = [str(root/f["path"]) for f in group]
                sig = sha(json.dumps([version, mode, d.STEP, group], sort_keys=True).encode())
                path = cache/mode/sig[:2]/(sig+".npz")
                start = time.perf_counter()
                w, hit = d.cached(path, sig, lambda: d.capture(runner, inputs, mode))
                timing.append(dict(clip=clip, mode=mode, window=i, signature=sig, hit=int(hit),
                                   seconds=time.perf_counter()-start))
                windows.append(dict(frame_idxs=list(range(2*i, 2*i+8)), **w))
            track, rows = d.assemble(windows, tuple(range(60)))
            p.controls(track, rows)
            arrays.update({f"{clip}_{mode}_{k}": v for k,v in track.items()})
            links.extend(dict(clip=clip, mode=mode, **r) for r in rows)
            print(f"W23 {len(timing)}/{total} {clip} {mode}, {sum(r['hit'] for r in timing)} reused",
                  flush=True)
    check(len(timing) == total and len(links) == 52*len(images), "Incomplete inference")
    np.savez_compressed(out/"predictions.npz", **arrays)
    write_table(out/"timing.csv", timing)
    atomic_json(out/"links.json", links)
    return sum(r["hit"] for r in timing)


def gpu(args, images, out, meta):
    from infer.vggt_runner import VGGTRunner
    torch.cuda.set_device(args.gpu)
    check(torch.cuda.is_bf16_supported(), "VGGT needs bfloat16")
    torch.cuda.reset_peak_memory_stats()
    meta.update(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(args.gpu), cuda=torch.version.cuda)
    version = meta["cache_version"] = w16_server.cache_version(meta)
    atomic_json(out/"run.json", meta)
    runner = VGGTRunner(device=f"cuda:{args.gpu}")
    start = time.perf_counter()
    meta["reused"] = infer(images, args.boreas_root.resolve(), args.out_dir.resolve()/"cache"/version,
                           runner, version, out)
    torch.cuda.synchronize()
    meta.update(wall_sec=time.perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)


def verify(out, meta, plan):
    for name, digest in meta["frozen"].items():
        check(file_sha256(out/name) == digest, f"Changed {name}")
    keys = {(r["clip"], m) for r in plan["clips"] for m in d.MODES}
    for name, field, values in (("tracks","method",p.METHODS), ("timing","window",range(27)),
                                ("links","link",range(26)), ("intervals",None,("",))):
        if name == "links":
            data = read_json(out/"links.json")
        else:
            with (out/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
                data = list(csv.DictReader(f))
        ids = [(r["clip"], r["mode"], str(r[field]) if field else "") for r in data]
        check(len(set(ids)) == len(ids) and set(ids) == {(c,m,str(v)) for c,m in keys for v in values},
              f"Incomplete W23 {name}")
    check(read_json(out/"summary.json")["dates"] == meta["pairs"] and
          meta["commit"] in (out/"W23_RESULT.md").read_text(encoding="utf-8"), "Bad W23 report")


def run(args):
    out = args.out_dir.resolve()/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W23 output", out, flush=True)
    root = args.boreas_root.resolve()
    history = read_json(args.w22_dir/"run.json")
    check(history["protocol"] == "W22" and history["stage"] == "validate" and history["commit"] == SOURCE
          and history["frozen"]["predictions.npz"] == DIGEST, "Wrong W22 run")
    check(len(set(DATES)) == len(DATES) and not set(DATES).intersection(
          s for group in archive.PINS.values() for s in group[3]), "W22 date reuse")
    if args.stage == "preflight" and args.fetch:
        for seq in DATES:
            rel = f"{seq}/applanix/camera_poses.csv"
            if not (root/rel).is_file():
                fetch_missing(root, rel)
    meta = dict(protocol="W23", stage=args.stage, source=SOURCE, **provenance(root, DATES))
    check(all(meta[k] == history[k] for k in ("weights","vggt_source")), "Changed W22 model")
    if args.stage == "preflight":
        curate(root, out, meta)
        return out
    check(args.plan_dir is not None, "Pass --plan-dir")
    plan = read_plan(args.plan_dir.resolve(), root, out, meta)
    images = prepare(plan, root, out, args.fetch)
    meta["images_sha256"] = file_sha256(out/"images.json")
    gpu(args, images, out, meta)
    meta["frozen"] = {f: file_sha256(out/f) for f in ("manifest.json","images.json","links.json",
                                                       "timing.csv","predictions.npz")}
    check(meta["frozen"]["manifest.json"] == meta["manifest_sha256"] and
          meta["frozen"]["images.json"] == meta["images_sha256"], "Inputs changed")
    atomic_json(out/"run.json", meta)
    print("W23 predictions frozen", flush=True)
    truth = old.load_truth(root, {s:meta["gt"][s] for s,r in plan["audit"].items() if r["selected"]})
    report.generate(out, meta, plan, truth)
    verify(out, meta, plan)
    print("W23 verified pairs", meta["pairs"], flush=True)
    print("W23 complete. Return", out/"W23_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight","validate"), required=True)
    parser.add_argument("--w22-dir", type=Path, required=True)
    parser.add_argument("--boreas-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--plan-dir", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.stage == "validate":
        check(args.gpu is not None and 0 <= args.gpu < torch.cuda.device_count(), "Set the allocated --gpu")
    run(args)
