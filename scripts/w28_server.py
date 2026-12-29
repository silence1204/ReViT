"""W28 preflight and fixed-rule GPU evaluation on time-disjoint Boreas clips."""
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from infer.cache import file_sha256
from scripts import w18_server as old
from scripts import w23_pairs as p
from scripts import w25_bridge as bridge
from scripts import w26_server as gpu
from scripts import w26_transfer as t
from scripts import w27_calibration as cal
from scripts import w27_server as prev
from scripts import w28_projection as proj
from scripts import w28_report as report
from scripts.w9_action_manifest import atomic_json, image_timeline
from scripts.w13_server import check
from scripts.w14_server import provenance
from scripts.w17_report import table
from scripts.w23_server import DATES, prepare, read_json
from scripts.w24_server import MANIFEST as W23, read_csv
from scripts.w26_report import clip_table

W27 = ("592153989765323742f53f498e9e3d20c044b3ac",
       "666013b0d1bc4fdc3ec2304e8f5fa974d3814aab05bb7eb5af0a7975fe9ea1f8")
# W15/W16 ten original clips per day. W17/W18 each used one long interval.
SCHEDULE = {**{s: [(1000, 3920)] for s in DATES},
            **{s: [(nodes[0], nodes[-1])] for s, nodes in gpu.EXCLUDED.items()}}


def history(args, meta):
    h23, h26, h27 = args.w23_dir, args.w26_dir, args.w27_dir
    check(file_sha256(h23 / "manifest.json") == W23, "Wrong W23 manifest")
    clips26, records, source = prev.inputs(h26, h26, "W26")
    past = read_json(h27 / "run.json")
    check(past["protocol"] == "W27" and past["commit"] == W27[0]
          and file_sha256(h27 / "predictions.npz") == past["frozen"]["predictions.npz"] == W27[1]
          and past["W26"]["gt"] == source["gt"], "Wrong W27 run")
    check(all(source[k] == meta[k] for k in ("weights", "vggt_source")), "Model differs from W26")
    with np.load(h27 / "predictions.npz", allow_pickle=False) as data:
        for key, (track, e) in records.items():
            amounts = cal.offsets(e, e["forward"])
            for m in ("centered", "guarded"):
                x, edges = bridge.render(track, e["a"], e["b"], amounts[m])
                check(np.allclose(x, data[f"{key}_{m}_x"], rtol=0, atol=1e-9) and
                      np.allclose(edges, data[f"{key}_{m}_edges"], rtol=1e-7, atol=1e-8),
                      f"Wrong W27 replay {key} {m}")
    clips23 = read_json(h23 / "manifest.json")["clips"]
    check({c["seq"] for c in clips23} == set(past["W25"]["gt"]), "Wrong W25 dates")
    for s, digest in {**past["W25"]["gt"], **source["gt"]}.items():
        check(meta["gt"][s] == digest, f"GT differs from W27 {s}")
    meta.update(w23_manifest=W23, w26_files=source["files"], w27_commit=W27[0], w27_digest=W27[1])
    return clips23, clips26, records


def curate(root, prior):
    exclusions = {s: list(ranges) for s, ranges in SCHEDULE.items()}
    centers, used = [], set()
    for c in prior:
        seq, start = c["seq"], c["start"]
        exclusions[seq].append((start, p.nodes(start)[-1]))
        used.update(c["paths"])
        if c["kind"] == "stop":
            pos = gpu.positions(root, seq)[list(p.nodes(start))]
            centers.append(t.center(pos, c["left"], c["right"]))
    clips, audit = [], {}
    for seq, ranges in exclusions.items():
        times = image_timeline(root, seq)
        selected, audit[seq] = proj.select(times, gpu.positions(root, seq), ranges, centers)
        for c in selected:
            ids = p.nodes(c["start"])
            check(all(ids[-1] < a or ids[0] > b for a, b in ranges), "Reused historical span")
            paths = [f"{seq}/camera/{times[j]}.png" for j in ids]
            clips.append(dict(clip=f"c{len(clips):02d}", seq=seq, paths=paths, **c))
        print("W28 selection", seq, audit[seq], flush=True)
    keys = [f for c in clips for f in c["paths"]]
    check(len(set(keys)) == 60 * len(clips) and used.isdisjoint(keys), "Repeated W28 image")
    return dict(clips=clips, audit=audit, excluded=exclusions)


def receipt(out, meta, plan):
    n = meta["count"]
    lines = ["# ReViT W28 时间隔离和预算回执", "", f"- 提交 {meta['commit']}，输出 {out}",
             f"- 清单 SHA-256 {meta['manifest_sha256']}",
             f"- 共 {n} 条，{60*n} 张图片，缺图 {meta['missing']} 张。预计 {27*n} 至 {28*n} 窗。",
             "- 已核验 W23、W26 和 W27。优先选相对低速行驶，再选不重叠的停车段，允许只有一种场景。"
             "停车距离取最近的历史停车点。候选按起点计，彼此可能重叠。尚未进行新推理。"]
    lines += table("日期|历史排除|质量排除|低速候选|停车候选|入选", [
        [s, a["excluded"], a["bad"], a["slow"], a["stops"], "、".join(a["selected"]) or "—"]
        for s, a in plan["audit"].items()])
    lines += clip_table(plan)
    (out / "W28_READY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("W28 clips", n, flush=True)
    print("W28 preflight OK", out / "W28_READY.md", flush=True)


def read_new(out, ids):
    events = read_json(out / "measurements.json")
    links = read_json(out / "links.json")
    check(len(events) == len(ids) and {e["clip"] for e in events} == set(ids)
          and len(links) == 26 * len(ids), "Incomplete W28 measurements")
    expected = {(c, str(i)) for c in ids for i in range(27)}
    expected |= {(e["clip"], "forward") for e in events if e["a"] is not None}
    times = read_csv(out / "timing.csv")
    check(len(times) == len(expected) and {(r["clip"], r["role"]) for r in times} == expected,
          "Incorrect W28 query ledger")
    records = {}
    with np.load(out / "predictions.npz", allow_pickle=False) as data:
        keys = ["vectors"] + [m + k for m in proj.BASE for k in ("_x", "_edges")]
        for e in events:
            name = e["clip"]
            track = {k: data[name + "_" + k] for k in keys}
            obs = cal.validate([r for r in links if r["clip"] == name], track["hard_x"], e)
            obs.update(clip=name, forward=e["forward"])
            records[name] = (track, obs)
    return records


def freeze(out, batches):
    arrays, decisions = {}, []
    for batch, records in batches.items():
        for key, (track, e) in records.items():
            d = proj.decide(track["hard_x"], track["full_x"], e)
            decisions.append(dict(batch=batch, **e, **d))
            for m in proj.NEW:
                x, edges = bridge.render(track, e["a"], e["b"], d[m])
                prefix = f"{batch}_{key}_{m}"
                arrays[prefix + "_x"] = x
                arrays[prefix + "_edges"] = edges
    atomic_json(out / "decisions.json", decisions)
    np.savez_compressed(out / "adjusted.npz", **arrays)
    return {k: file_sha256(out / k) for k in ("manifest.json", "images.json", "predictions.npz",
            "links.json", "measurements.json", "timing.csv", "decisions.json", "adjusted.npz")}


def verify(out, meta, clips):
    for f, digest in meta["frozen"].items():
        check(file_sha256(out / f) == digest, f"Changed W28 {f}")
    ids = {(batch, c["clip"]) for batch, items in clips.items() for c in items}
    decisions = read_json(out / "decisions.json")
    check(len(ids) == len(decisions) and {(r["batch"], r["clip"]) for r in decisions} == ids,
          "Missing W28 decision")
    rows = read_csv(out / "tracks.csv")
    check(len(rows) == len(ids) * len(proj.METHODS) and {(r["batch"], r["clip"], r["method"]) for r in rows}
          == {(b, c, m) for b, c in ids for m in proj.METHODS}, "Incomplete W28 scores")
    summary = read_json(out / "summary.json")
    matrix = read_json(out / "exchange.json")
    active = sorted(r["seq"] for r in rows if r["batch"] == "new" and r["kind"] == "stop"
                    and r["method"] == "projected" and int(r["active"]))
    check(matrix["dates"] == active and matrix["match"] == summary["match"]
          and len(matrix["costs"]) == len(active) and all(len(r) == len(active) for r in matrix["costs"]),
          "Incomplete W28 exchange")
    check(sum(r["n"] for r in summary["new"].values()) == meta["count"]
          and meta["commit"] in (out / "W28_RESULT.md").read_text(encoding="utf-8"), "Invalid W28 report")


def run(args):
    root = args.boreas_root.resolve()
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W28 output", out, flush=True)
    if args.stage == "preflight" and args.fetch:
        for seq in SCHEDULE:
            rel = f"{seq}/applanix/camera_poses.csv"
            if not (root / rel).is_file():
                gpu.fetch_missing(root, rel)
    meta = dict(protocol="W28", stage=args.stage, **provenance(root, sorted(SCHEDULE)))
    early, prior, records = history(args, meta)
    plan = curate(root, early + prior)
    atomic_json(out / "manifest.json", plan)
    meta.update(count=len(plan["clips"]), manifest_sha256=file_sha256(out / "manifest.json"))
    if args.stage == "preflight":
        meta["missing"] = sum(not (root / f).is_file() for c in plan["clips"] for f in c["paths"])
        atomic_json(out / "run.json", meta)
        receipt(out, meta, plan)
        return out
    check(args.plan_dir is not None and meta["count"], "Need nonempty W28 preflight")
    past = read_json(args.plan_dir / "run.json")
    past.pop("missing", None)
    check(past == dict(meta, stage="preflight") and file_sha256(args.plan_dir / "manifest.json")
          == meta["manifest_sha256"], "W28 preflight mismatch")
    images = prepare(plan, root, out, args.fetch)
    image_digest = file_sha256(out / "images.json")
    runner = gpu.start_gpu(args, meta)
    version = meta["cache_version"] = gpu.cache_version(meta)
    atomic_json(out / "run.json", meta)
    tick = time.perf_counter()
    timing = gpu.infer(images, root, runner, args.out_dir.resolve() / "cache" / version, version, out,
                       bidirectional=False)
    gpu.finish_gpu(args, meta)
    batches = dict(replay=records, new=read_new(out, images))
    meta.update(windows=len(timing), reused=sum(r["hit"] for r in timing), frozen=freeze(out, batches),
                wall_sec=time.perf_counter() - tick)
    check(meta["frozen"]["images.json"] == image_digest and
          meta["frozen"]["manifest.json"] == meta["manifest_sha256"], "Changed W28 inputs")
    atomic_json(out / "run.json", meta)
    print("W28 predictions frozen", flush=True)
    clips = dict(replay=prior, new=plan["clips"])
    truth = old.load_truth(root, {c["seq"]: meta["gt"][c["seq"]] for v in clips.values() for c in v})
    report.generate(out, meta, clips, batches, truth)
    verify(out, meta, clips)
    print("W28 verified clips", meta["count"], flush=True)
    print("W28 complete. Return", out / "W28_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "validate"), required=True)
    for option in ("w23-dir", "w26-dir", "w27-dir", "boreas-root", "out-dir"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--plan-dir", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.stage == "validate":
        check(args.gpu is not None and args.gpu >= 0, "Set --gpu")
    run(args)
