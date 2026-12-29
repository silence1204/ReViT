"""W26 fixed calibration versus per-event motion on other Boreas clips. Server only."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from infer.cache import file_sha256
from scripts import w18_server as old
from scripts import w19_archive as archive
from scripts import w22_depth as d
from scripts import w23_pairs as p
from scripts import w25_bridge as bridge
from scripts import w26_transfer as t
from scripts import w26_report as report
from scripts.w9_action_manifest import atomic_json, image_timeline
from scripts.w12_policy import write_table
from scripts.w13_server import check, sha
from scripts.w14_server import provenance
from scripts.w15_server import fetch_missing
from scripts.w16_server import cache_version
from scripts.w17_report import table
from scripts.w23_server import prepare, read_json
from scripts.w24_server import MANIFEST, read_csv
from scripts.w25_server import start_gpu, finish_gpu

SOURCE = "3e189dab29ebc938565462c411d90de83bfa3b9b"
DIGEST = "37cd4be8a8c4fc54e30157a875853ed85c8b10f23d274c41324396fe73917f66"
EXCLUDED = {seq: archive.NODES[k] for k, pin in archive.PINS.items() for seq in pin[3]}


def positions(root, seq):
    return np.genfromtxt(root / seq / "applanix/camera_poses.csv", delimiter=",", skip_header=1,
                         usecols=(1, 2, 3), dtype=float)


def history(args):
    h25, h23 = args.w25_dir, args.w23_dir
    prior = read_json(h25 / "run.json")
    check(prior["commit"] == SOURCE and prior["protocol"] == "W25" and prior["stage"] == "validate"
          and prior["frozen"]["predictions.npz"] == DIGEST, "Wrong W25 run")
    check(set(EXCLUDED).isdisjoint(prior["gt"]), "Overlapping W25 date")
    for f in ("measurements.json", "predictions.npz"):
        check(file_sha256(h25 / f) == prior["frozen"][f], f"Changed W25 {f}")
    examples = [r["forward"] for r in read_json(h25 / "measurements.json")
                if r["mode"] == "s3" and r["forward"] is not None]
    check(len(examples) == 10 and abs(float(np.median(examples)) - t.FIXED) <= 5.1e-7,
          "Wrong W25 calibration")
    check(file_sha256(h23 / "manifest.json") == prior["w23_files"]["manifest.json"] == MANIFEST,
          "Wrong W23 manifest")
    centers = {}
    for clip in read_json(h23 / "manifest.json")["clips"]:
        if clip["kind"] == "stop":
            seq = clip["seq"]
            check(file_sha256(args.boreas_root / seq / "applanix/camera_poses.csv") == prior["gt"][seq],
                  f"Changed W25 ground truth {seq}")
            xyz = positions(args.boreas_root, seq)[list(p.nodes(clip["start"]))]
            centers[seq] = t.center(xyz, clip["left"], clip["right"])
    check(set(centers) == set(prior["gt"]), "Missing W25 sites")
    return prior, list(centers.values())


def curate(root, sites):
    clips, audit = [], {}
    for seq, excluded in EXCLUDED.items():
        times = image_timeline(root, seq)
        pair, audit[seq] = t.select(times, positions(root, seq), excluded, sites)
        for r in pair:
            paths = [f"{seq}/camera/{times[i]}.png" for i in p.nodes(r["start"])]
            clips.append(dict(clip=f"c{len(clips):02d}", seq=seq, paths=paths, **r))
        print("W26 selection", seq, audit[seq], flush=True)
    paths = [path for c in clips for path in c["paths"]]
    check(len(set(paths)) == len(paths) == 60 * len(clips), "Repeated W26 image")
    return dict(clips=clips, audit=audit)


def receipt(out, plan, meta):
    n = meta["pairs"]
    lines = ["# ReViT W26 选段与预算回执", "", f"- 提交 {meta['commit']}，输出 {out}",
             f"- 清单 SHA-256 {meta['manifest_sha256']}",
             f"- {n} 对，共 {120 * n} 张图片，缺图 {meta['missing']} 张。预计 {54 * n} 至 {58 * n} 窗。",
             "- 已排除 W17、W18 的历史时间范围。停车点距离为距最近 W25 停车点的水平距离。"
             "候选数按起点计，存在重叠。尚未执行推理。"]
    lines += table("日期|历史排除|质量排除|停车候选|距旧点超过 25 m|低速候选|入选", [
        [s, r["excluded"], r["bad"], r["stops"], r["fresh"], r["slow"], int(r["selected"])]
        for s, r in plan["audit"].items()])
    lines += report.clip_table(plan)
    (out / "W26_READY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("W26 pairs", n, flush=True)
    print("W26 preflight OK", out / "W26_READY.md", flush=True)


def infer(images, root, runner, cache, version, out, *, bidirectional=True):
    """No scene, GT interval, day labels or site coordinates as method inputs."""
    products, events, timing, evidence = {}, [], [], []
    for clip, frames in images.items():
        def capture(ids, role):
            group = [frames[j] for j in ids]
            paths = [str(root / f["path"]) for f in group]
            sig = sha(json.dumps([version, "s3", d.STEP, group], sort_keys=True).encode())
            path = cache / sig[:2] / (sig + ".npz")
            tick = time.perf_counter()
            w, hit = d.cached(path, sig, lambda: d.capture(runner, paths, "s3"))
            timing.append(dict(clip=clip, role=role, signature=sig, hit=int(hit),
                               seconds=time.perf_counter() - tick, sha256=file_sha256(path)))
            return w

        windows = []
        for i in range(27):
            ids = list(range(2 * i, 2 * i + 8))
            windows.append(dict(frame_idxs=ids, **capture(ids, str(i))))
        track, rows = d.assemble(windows, tuple(range(60)))
        p.controls(track, rows)
        evidence.extend(dict(clip=clip, **r) for r in rows)

        def query(ids):
            reverse = ids[0] > ids[-1]
            ordered = ids[::-1] if reverse else ids
            a, b = ordered[0] // 2, (ordered[-1] - 7) // 2
            check(ordered == bridge.indices(a, b), "Wrong physical frames")
            w = capture(ids, "reverse" if reverse else "forward")
            return bridge.measure(windows[a], windows[b], w, reverse)

        event = t.measure(rows, track["hard_x"], query, bidirectional=bidirectional)
        events.append(dict(clip=clip, mode="s3", **event))
        keys = ["vectors"] + [m + suffix for m in t.BASE for suffix in ("_x", "_edges")]
        products[clip] = {k: track[k] for k in keys}
        print(f"W26 inference {clip} {len(timing)} windows, span {event['a']} to {event['b']}", flush=True)

    # W25 offline peer-median comparison only. No deployed arm uses another clip.
    bridge.pool(events)
    for e in events:
        track = products[e["clip"]]
        for name in t.NEW:
            track[name + "_x"], track[name + "_edges"] = bridge.render(track, e["a"], e["b"], e[name])
    arrays = {f"{clip}_{key}": v for clip, track in products.items() for key, v in track.items()}
    np.savez_compressed(out / "predictions.npz", **arrays)
    atomic_json(out / "links.json", evidence)
    atomic_json(out / "measurements.json", events)
    write_table(out / "timing.csv", timing)
    return timing


def verify(out, meta, plan):
    for name, digest in meta["frozen"].items():
        check(file_sha256(out / name) == digest, f"Changed {name}")
    clips = {r["clip"] for r in plan["clips"]}
    events = read_json(out / "measurements.json")
    check({e["clip"] for e in events} == clips and len(events) == len(clips), "Incomplete W26 decisions")
    expected = {(c, str(i)) for c in clips for i in range(27)}
    expected |= {(e["clip"], role) for e in events if e["a"] is not None for role in ("forward", "reverse")}
    for rows, key, ids in ((read_csv(out / "timing.csv"), "role", expected),
                         (read_json(out / "links.json"), "link", {(c, str(i)) for c in clips for i in range(26)}),
                         (read_csv(out / "tracks.csv"), "method", {(c, m) for c in clips for m in t.METHODS})):
        check(len(rows) == len(ids) and {(r["clip"], str(r[key])) for r in rows} == ids, f"Incomplete W26 {key}")
    valid = {e["clip"] for e in events if e["forward"] is not None}
    donors = {c["seq"] for c in plan["clips"] if c["kind"] == "stop" and c["clip"] in valid}
    swaps = read_json(out / "exchange.json")
    check(len(swaps) == len(donors)**2 and {(r["recipient"], r["donor"]) for r in swaps}
          == {(a, b) for a in donors for b in donors}, "Incomplete W26 exchange")
    check(read_json(out / "summary.json")["dates"] == meta["pairs"] and meta["commit"] in
          (out / "W26_RESULT.md").read_text(encoding="utf-8"), "Incomplete W26 report")


def run(args):
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W26 output", out, flush=True)
    root = args.boreas_root.resolve()
    prior, sites = history(args)
    if args.stage == "preflight" and args.fetch:
        for seq in EXCLUDED:
            rel = f"{seq}/applanix/camera_poses.csv"
            if not (root / rel).is_file():
                fetch_missing(root, rel)
    meta = dict(protocol="W26", stage=args.stage, source=SOURCE, source_digest=DIGEST,
                fixed=t.FIXED, dev_gt=t.DEV_GT, **provenance(root, sorted(EXCLUDED)))
    check(all(meta[k] == prior[k] for k in ("weights", "vggt_source")), "Model differs from W25")
    plan = curate(root, sites)
    atomic_json(out / "manifest.json", plan)
    meta.update(manifest_sha256=file_sha256(out / "manifest.json"), pairs=len(plan["clips"]) // 2)
    if args.stage == "preflight":
        meta["missing"] = sum(not (root / f).is_file() for c in plan["clips"] for f in c["paths"])
        atomic_json(out / "run.json", meta)
        receipt(out, plan, meta)
        return out
    check(args.plan_dir is not None and meta["pairs"] > 0, "Need valid W26 preflight")
    past = read_json(args.plan_dir / "run.json")
    past.pop("missing", None)
    check(past == dict(meta, stage="preflight") and file_sha256(args.plan_dir / "manifest.json")
          == meta["manifest_sha256"], "W26 preflight mismatch")
    print("W26 using W23 image loader for selected W26 paths", flush=True)
    images = prepare(plan, root, out, args.fetch)
    image_digest = file_sha256(out / "images.json")
    runner = start_gpu(args, meta)
    version = meta["cache_version"] = cache_version(meta)
    atomic_json(out / "run.json", meta)
    start = time.perf_counter()
    timing = infer(images, root, runner, args.out_dir.resolve() / "cache" / version, version, out)
    finish_gpu(args, meta)
    meta.update(windows=len(timing), reused=sum(r["hit"] for r in timing), wall_sec=time.perf_counter() - start)
    meta["frozen"] = {f: file_sha256(out / f) for f in ("manifest.json", "images.json", "predictions.npz",
                                                      "links.json", "measurements.json", "timing.csv")}
    check(meta["frozen"]["manifest.json"] == meta["manifest_sha256"] and
          meta["frozen"]["images.json"] == image_digest, "W26 inputs changed")
    atomic_json(out / "run.json", meta)
    print("W26 predictions frozen", flush=True)
    truth = old.load_truth(root, {c["seq"]: meta["gt"][c["seq"]] for c in plan["clips"]})
    report.generate(out, meta, plan, truth, read_json(out / "measurements.json"))
    verify(out, meta, plan)
    print("W26 verified pairs", meta["pairs"], flush=True)
    print("W26 complete. Return", out / "W26_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "validate"), required=True)
    parser.add_argument("--w23-dir", type=Path, required=True)
    parser.add_argument("--w25-dir", type=Path, required=True)
    parser.add_argument("--boreas-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--plan-dir", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.stage == "validate":
        check(args.gpu is not None and args.gpu >= 0, "Set --gpu")
    run(args)
