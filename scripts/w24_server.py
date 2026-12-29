"""Read-only W23 cache replay on CPU. No image fetch, model, or cache regeneration."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from infer.cache import file_sha256
from scripts import w18_server as old
from scripts import w22_depth as d
from scripts import w23_pairs as pairs
from scripts import w24_report as report
from scripts import w24_support as s
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check, sha
from scripts.w16_server import cache_version
from scripts.w23_server import read_json

SOURCE = "26f05cdd8d33744f5254eea112832797bc81edd4"
DIGEST = "cfbc72cd7abac40d893353037dd292075c10a5a9d2152ca789ab82af8759a00b"
MANIFEST = "814709ef6179244268ba5d302d50f9950034481a8f19e1b7b63e6b43ee77038c"
PAIRS = 10


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def history(folder):
    meta = read_json(folder/"run.json")
    frozen = meta["frozen"]
    check(meta["protocol"] == "W23" and meta["stage"] == "validate" and meta["commit"] == SOURCE
          and meta["pairs"] == PAIRS and meta["cache_version"] == cache_version(meta), "Wrong W23 run")
    check(frozen["predictions.npz"] == DIGEST and frozen["manifest.json"] == MANIFEST
          == meta["manifest_sha256"], "Wrong W23 predictions or manifest")
    for name in ("manifest.json","images.json","predictions.npz","timing.csv","links.json"):
        check(file_sha256(folder/name) == frozen[name], f"Changed W23 {name}")
    plan = read_json(folder/"manifest.json")
    dates = [seq for seq,r in plan["audit"].items() if r["selected"]]
    check(len(dates) == PAIRS and {(r["seq"],r["kind"]) for r in plan["clips"]} ==
          {(seq,k) for seq in dates for k in pairs.KINDS}, "Incomplete W23 pairs")
    frames = read_json(folder/"images.json")
    check(len(frames) == len(plan["clips"]) == 2*PAIRS and
          all([f["path"] for f in frames[c["clip"]]] == c["paths"] for c in plan["clips"]),
          "Incorrect W23 frame mapping")
    timing = read_csv(folder/"timing.csv")
    sigs = {(r["clip"],r["mode"],int(r["window"])):r["signature"] for r in timing}
    check(len(sigs) == len(timing) == PAIRS*108, "Incomplete W23 timing")
    return plan, frames, sigs, meta


def load_windows(cache, version, clip, mode, frames, sigs, ledger):
    windows = []
    for i in range(27):
        group = frames[2*i:2*i+8]
        sig = sha(json.dumps([version, mode, d.STEP, group], sort_keys=True).encode())
        check(sig == sigs[clip,mode,i], f"W23 signature mismatch {clip}/{mode}/{i}")
        path = cache/version/mode/sig[:2]/(sig+".npz")
        check(path.is_file(), f"Missing W23 cache {path}")
        with np.load(path, allow_pickle=False) as z:
            check(str(z["signature"]) == sig, f"Changed cache signature {path}")
            w = {k:z[k] for k in d.FIELDS}
        check(d.valid(w), f"Invalid W23 cache {path}")
        ledger.append(dict(clip=clip, mode=mode, window=i, signature=sig, sha256=file_sha256(path)))
        windows.append(dict(frame_idxs=list(range(2*i,2*i+8)), **w))
    return windows


def freeze(folder, out, cache, version, frames, sigs):
    products, switches, ledger = {}, [], []
    archived = read_json(folder/"links.json")
    links = {(r["clip"],r["mode"],r["link"]):r for r in archived}
    check(len(links) == len(archived) == 104*PAIRS, "Wrong W23 evidence count")
    with np.load(folder/"predictions.npz", allow_pickle=False) as saved:
        for clip, images in frames.items():
            for mode in d.MODES:
                prefix = f"{clip}_{mode}_"
                windows = load_windows(cache, version, clip, mode, images, sigs, ledger)
                track, rows = d.assemble(windows, tuple(range(60)))
                pairs.controls(track, rows)
                for key, value in track.items():
                    check(np.allclose(value, saved[prefix+key], rtol=1e-7, atol=1e-8),
                          f"W23 prediction replay mismatch {prefix}{key}")
                steps = s.paired(np.stack([d.parallax(w) for w in windows]))
                masks = s.decide(rows, steps)
                s.extend(track, rows, masks)
                for i, row in enumerate(rows):
                    ref = links[clip,mode,i]
                    for k in ("depth","parallax","alpha","full","chain"):
                        v, target = row[k], ref[k]
                        check((v is None and target is None) or (v is not None and target is not None and
                              np.isclose(v, target, rtol=1e-7, atol=1e-8)), f"Changed W23 {prefix}{i}/{k}")
                    px = {f"p{j}":float(x) if np.isfinite(x) else None for j,x in enumerate(steps[i])}
                    switches.append(dict(clip=clip, mode=mode, link=i, **px, median=row["parallax"],
                                         alpha=row["alpha"], **{k:int(v[i]) for k,v in masks.items()}))
                products[prefix+"vectors"] = track["vectors"]
                for m in s.METHODS:
                    for suffix in ("_x","_edges"):
                        products[prefix+m+suffix] = track[m+suffix]
                print(f"W24 replay {clip} {mode} {len(ledger)} windows", flush=True)
    check(file_sha256(folder/"predictions.npz") == DIGEST, "W23 changed during replay")
    np.savez_compressed(out/"predictions.npz", **products)
    write_table(out/"switches.csv", switches)
    write_table(out/"cache.csv", ledger)
    return {k:file_sha256(out/k) for k in ("predictions.npz","switches.csv","cache.csv")}


def verify(out, meta, plan):
    for name, digest in meta["frozen"].items():
        check(file_sha256(out/name) == digest, f"Changed {name}")
    ids = {(c["clip"], mode) for c in plan["clips"] for mode in d.MODES}
    for name, field, values in (("switches","link",range(26)), ("cache","window",range(27)),
                                ("tracks","method",s.METHODS), ("allocations",None,s.SWAPS)):
        rows = read_csv(out/(name+".csv"))
        found = {(r["clip"],r["mode"],r[field] if field else (r["target"],r["base"])) for r in rows}
        check(len(rows) == len(found) and found == {(c,m,str(v) if field else v)
              for c,m in ids for v in values}, f"Incomplete W24 {name}")
    summary = read_json(out/"summary.json")
    check(summary["dates"] == PAIRS and meta["commit"] in (out/"W24_RESULT.md").read_text(encoding="utf-8"),
          "Incomplete W24 report")


def run(args):
    out = args.out_dir.resolve()/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W24 output", out, flush=True)
    folder = args.w23_dir.resolve()
    cache = args.cache_root.resolve() if args.cache_root else folder.parent/"cache"
    plan, frames, sigs, prev = history(folder)
    gt = {c["seq"]:prev["gt"][c["seq"]] for c in plan["clips"]}
    meta = dict(protocol="W24", commit=old.revision(), folder=str(folder), cache=str(cache), source=SOURCE,
                source_files=prev["frozen"], cache_version=prev["cache_version"], gt=gt)
    meta["frozen"] = freeze(folder, out, cache, meta["cache_version"], frames, sigs)
    atomic_json(out/"run.json", meta)
    print(f"W24 frozen {108*PAIRS} windows, {104*PAIRS} links", flush=True)
    truth = old.load_truth(args.boreas_root.resolve(), gt)
    report.generate(out, meta, plan, truth, read_csv(out/"switches.csv"))
    verify(out, meta, plan)
    print(f"W24 verified {PAIRS} pairs", flush=True)
    print("W24 complete. Return", out/"W24_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w23-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, help="W23 cache directory above the version subfolder")
    parser.add_argument("--boreas-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    run(parser.parse_args())
