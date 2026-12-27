"""W18. Check W17 frozen predictions separately from the new slot intervention."""
import argparse
import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from geometry.boreas_gt import load_camera_poses
from infer.cache import file_sha256
from scripts import w15_policy as w15
from scripts import w16_server as w16
from scripts import w17_server as old
from scripts import w18_reference as ref
from scripts import w18_report as report
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import ROOT, write_table
from scripts.w13_server import check
from scripts.w14_server import provenance

DATES = ("boreas-2021-04-15-18-55", "boreas-2021-06-03-16-00", "boreas-2021-07-20-17-33",
         "boreas-2021-10-15-12-35", "boreas-2021-11-02-11-16", "boreas-2021-11-14-09-47")
PATH_DIGEST = "f7c2589719888aa1f640581a9c4808b662de56b0a73463c2ddaf94c0e1260ae1"
SOURCE = "4b783f1f07366473ffbc076d553da36b03d1ae12"
PREDICTIONS = "6eabed2ce2198ff1798bb7fe5a0c46deb7af17d3e909326ce022373300c9413e"


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def new_plan(root, out, fetch):
    check(set(DATES).isdisjoint(set(old.DATES) | set(w16.DATES) | set(w15.DATES)), "Reused date")
    atomic_json(out/"schedules.json", dict(slots=ref.SCHEDULES, groups=ref.GROUPS))
    return old.build_plan(root, out, fetch, DATES, ref.NODES, ref.orders(), PATH_DIGEST, 216)


def infer(plan, root, cache, runner, version):
    return old.infer_windows(plan, root, cache, runner, version, ref.orders(), "W18", 1296)


def freeze(results, out, meta):
    arrays, info, links = {}, {}, []
    for seq in DATES:
        info[seq] = {}
        for name in ref.SCHEDULES:
            edges, diag, rows = ref.fuse(results, seq, name)
            arrays[f"{seq}_{name}"] = edges
            info[seq][name] = diag
            links.extend(dict(seq=seq, method=name, **r) for r in rows)
    np.savez_compressed(out/"predictions.npz", **arrays)
    write_table(out/"links.csv", links)
    atomic_json(out/"diagnostics.json", info)
    meta.update(predictions_sha256=file_sha256(out/"predictions.npz"),
                diagnostics_sha256=file_sha256(out/"diagnostics.json"))
    atomic_json(out/"run.json", meta)


def load_truth(root, digests):
    truth = {}
    for seq, digest in digests.items():
        path = root / seq / "applanix/camera_poses.csv"
        check(file_sha256(path) == digest, f"GT file mismatch {path}")
        truth[seq] = load_camera_poses(str(path))[1]
    return truth


def replay(history, root, out, meta):
    past = json.loads((history/"run.json").read_text(encoding="utf-8"))
    check(past["commit"] == SOURCE and past["protocol"] == "W17" and past["stage"] == "validate"
          and set(past["gt"]) == set(old.DATES)
          and file_sha256(history/"predictions.npz") == past["predictions_sha256"] == PREDICTIONS,
          "Wrong or damaged W17 archive")
    meta.update(source=SOURCE, folder=str(history), gt=past["gt"], predictions_sha256=PREDICTIONS)
    atomic_json(out/"run.json", meta)
    report.generate(out, history, load_truth(root, past["gt"]), meta)


def verify(out, commit):
    def read(name):
        return json.loads((out/name).read_text(encoding="utf-8"))

    def exact(name, fields, expected):
        with (out/name).open(encoding="utf-8-sig", newline="") as f:
            keys = [tuple(row[k] for k in fields) for row in csv.DictReader(f)]
        check(len(keys) == len(expected) and set(keys) == expected, f"Incomplete or duplicate {name}")

    meta = read("run.json")
    check(meta["commit"] == commit and meta["stage"] == "validate" and meta["protocol"] == "W18",
          "Wrong W18 version")
    check(meta["paths_sha256"] == PATH_DIGEST and set(meta["gt"]) == set(DATES), "Wrong W18 split")
    for name in ("predictions.npz", "diagnostics.json", "manifest.json", "images.json", "schedules.json"):
        check(meta[name.split(".")[0]+"_sha256"] == file_sha256(out/name), f"Changed {name}")
    exact("tracks.csv", ["seq", "method"], {(s, n) for s in DATES for n in ref.SCHEDULES})
    exact("timing.csv", ["seq", "base", "window"],
          {(s, str(b), str(k)) for s in DATES for b in ref.STARTS for k in range(8)})
    exact("links.csv", ["seq", "method", "i", "j"],
          {(s, n, str(i), str(i+1)) for s in DATES for n in ref.SCHEDULES for i in range(26)})
    exact("contrasts.csv", ["method", "control"], set(report.PAIRS))
    summary = read("summary.json")
    check(summary["primary"] == ref.PRIMARY and set(summary["dates"]) == set(DATES)
          and set(summary["metrics"]) == set(ref.SCHEDULES) | set(ref.GROUPS)
          and commit in (out/"W18_RESULT.md").read_text(encoding="utf-8"), "Invalid W18 summary")


def run(args):
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W18 output", out, flush=True)
    root = args.boreas_root.resolve()
    commit = revision()
    meta = dict(protocol="W18", stage=args.stage, commit=commit)
    if args.stage == "replay":
        check(args.w17_dir is not None, "Set --w17-dir")
        replay(args.w17_dir.resolve(), root, out, meta)
        print("W18 complete. Return", out/"W18_REPLAY.md", flush=True)
        return out
    plan, gt, missing = new_plan(root, out, args.fetch)
    model = provenance(root, DATES)
    check(model["gt"] == gt and model["commit"] == commit, "Changed timeline or revision")
    meta.update(**model, paths_sha256=PATH_DIGEST, manifest_sha256=file_sha256(out/"manifest.json"),
                schedules_sha256=file_sha256(out/"schedules.json"))
    atomic_json(out/"run.json", meta)
    print(f"W18 preflight OK: 6 tracks, 360 images, 1296 windows, {len(missing)} missing PNGs", flush=True)
    if args.stage == "preflight":
        return out
    results = old.gpu_stage(args, plan, missing, root, out, meta, predict=infer)
    freeze(results, out, meta)
    report.generate(out, out, load_truth(root, gt), meta)
    verify(out, commit)
    print("W18 verified validate", flush=True)
    print("W18 complete. Return", out/"W18_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("replay", "preflight", "validate"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--w17-dir", type=Path)
    parser.add_argument("--boreas-root", type=Path, default=Path("/var/tmp/ljq2/data/boreas"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--gpu", type=int)
    run(parser.parse_args())
