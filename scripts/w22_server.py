"""W22 server entry. Audit W20/W21, infer two orders, then score frozen predictions."""
import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from infer.cache import file_sha256
from scripts import w18_server as old
from scripts import w19_archive as archive
from scripts import w21_server as prior
from scripts import w22_depth as d
from scripts import w22_report as report
from scripts.w9_action_manifest import atomic_json, image_timeline
from scripts.w12_policy import write_table
from scripts.w13_server import check, sha
from scripts.w14_server import provenance
from scripts.w15_server import audit_timeline
from scripts.w16_server import cache_version

SOURCE = "71fc838a0502a426364badb6109f03c4f1248ae8"
DIGEST = "f3a0d6d1e489b3b9c4987cea330d6ca37dc2427435aae5a2d7fc08c8f788e48a"


def plan(root, h20, h21, model, out):
    a = json.loads((h20/"run.json").read_text(encoding="utf-8"))
    b = json.loads((h21/"run.json").read_text(encoding="utf-8"))
    check(prior.read_history(h20) == model["gt"] == b["gt"], "Changed W20/W21 timeline")
    check(b["protocol"] == "W21" and b["commit"] == SOURCE and b["source"] == prior.SOURCE
          and b["predictions_sha256"] == prior.DIGEST
          and file_sha256(h21/"predictions.npz") == b["frozen"]["predictions.npz"] == DIGEST,
          "Invalid W21 predictions")
    check(all(a[k] == model[k] for k in ("weights", "vggt_source")), "Different W20 model")
    check(file_sha256(h20/"manifest.json") == a["frozen"]["manifest.json"] == a["manifest_sha256"],
          "Changed W20 manifest")
    records = json.loads((h20/"manifest.json").read_text(encoding="utf-8"))["records"]
    check(set(records) == set(model["gt"]), "W20 date mismatch")
    for batch, pin in archive.PINS.items():
        paths = []
        nodes = archive.NODES[batch]
        for seq in pin[3]:
            frames = records[seq]["frames"]
            check(records[seq]["batch"] == batch and len(frames) == 60, "Incorrect W20 schedule")
            times = image_timeline(root, seq)
            audit_timeline(seq, times, nodes[0], nodes[-1])
            for i, frame in zip(nodes, frames):
                path = f"{seq}/camera/{times[i]}.png"
                check(frame["path"] == path and file_sha256(root/path) == frame["sha256"],
                      f"Different W20 image {path}")
                paths.append(path)
        check(len(set(paths)) == 360 and sha("\n".join(sorted(paths)).encode()) == pin[2],
              f"Wrong {batch} image paths")
    atomic_json(out/"manifest.json", dict(records=records, modes=d.MODES, grid=d.STEP,
                                        patch=d.PATCH, min_pixels=d.MIN_PIXELS))
    return records


def infer(records, root, cache, runner, version, out):
    arrays, timing, links = {}, [], []
    for seq, record in sorted(records.items()):
        batch = record["batch"]
        nodes = archive.NODES[batch]
        for mode in d.MODES:
            ident = dict(batch=batch, seq=seq, mode=mode)
            windows = []
            for i in range(27):
                frames = record["frames"][2*i:2*i+8]
                paths = [str(root/f["path"]) for f in frames]
                sig = sha(json.dumps([version, mode, d.STEP, frames], sort_keys=True).encode())
                path = cache/seq/mode/f"{i}.npz"
                start = time.perf_counter()
                w, hit = d.cached(path, sig, lambda: d.capture(runner, paths, mode))
                timing.append(dict(**ident, window=i, hit=int(hit), signature=sig,
                                   seconds=time.perf_counter()-start))
                windows.append(dict(frame_idxs=list(nodes[2*i:2*i+8]), **w))
            track, rows = d.assemble(windows, nodes)
            arrays.update({f"{seq}_{mode}_{k}": v for k, v in track.items()})
            links.extend(dict(**ident, **r) for r in rows)
            print(f"W22 {len(timing)}/648 {seq} {mode}, {sum(r['hit'] for r in timing)} reused",
                  flush=True)
    check(len(timing) == 648 and len(links) == 624, "Incomplete W22 inference")
    np.savez_compressed(out/"predictions.npz", **arrays)
    write_table(out/"timing.csv", timing)
    atomic_json(out/"links.json", links)
    return sum(r["hit"] for r in timing)


def gpu(args, records, root, out, meta):
    from infer.vggt_runner import VGGTRunner
    check(args.gpu is not None and 0 <= args.gpu < torch.cuda.device_count(), "Set the allocated --gpu")
    torch.cuda.set_device(args.gpu)
    check(torch.cuda.is_bf16_supported(), "VGGT needs bfloat16")
    torch.cuda.reset_peak_memory_stats()
    meta.update(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(args.gpu), cuda=torch.version.cuda)
    version = meta["cache_version"] = cache_version(meta)
    atomic_json(out/"run.json", meta)
    runner = VGGTRunner(device=f"cuda:{args.gpu}")
    start = time.perf_counter()
    meta["reused"] = infer(records, root, args.out_dir.resolve()/"cache"/version, runner, version, out)
    torch.cuda.synchronize()
    meta.update(wall_sec=time.perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)


def verify(out, meta):
    for name, digest in meta["frozen"].items():
        check(file_sha256(out/name) == digest, f"Changed {name}")
    keys = {(b, s, m) for b, pin in archive.PINS.items() for s in pin[3] for m in d.MODES}

    def rows(name):
        with (out/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def key(r):
        return r["batch"], r["seq"], r["mode"]

    tracks = rows("tracks")
    for data, field, expected in ((tracks, "method", d.METHODS), (rows("timing"), "window", range(27)),
            (json.loads((out/"links.json").read_text(encoding="utf-8")), "link", range(26))):
        actual = [(key(r), str(r[field])) for r in data]
        check(len(actual) == len(set(actual)) and set(actual) == {(k, str(i)) for k in keys for i in expected},
              f"Incomplete W22 {field}")
    intervals = rows("intervals")
    check({key(r) for r in intervals} == keys, "Incorrect interval dates")
    for track in tracks:
        if track["method"] == "gate":
            pairs = [(int(r["start"]), int(r["end"])) for r in intervals if key(r) == key(track)]
            check(len(pairs) == int(track["valid_windows"])-1 and all(0 <= i < j < 27 for i,j in pairs)
                  and all(a[1] == b[0] for a,b in zip(pairs, pairs[1:])), "Invalid interval coverage")
    summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
    check(set(summary) == set(archive.PINS) and meta["commit"] in (out/"W22_RESULT.md").read_text(
        encoding="utf-8"), "Incomplete W22 report")


def run(args):
    out = args.out_dir.resolve()/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W22 output", out, flush=True)
    root, h20, h21 = (p.resolve() for p in (args.boreas_root, args.w20_dir, args.w21_dir))
    dates = [s for pin in archive.PINS.values() for s in pin[3]]
    meta = dict(protocol="W22", stage=args.stage, source=SOURCE, w20_dir=str(h20), w21_dir=str(h21),
                w21_sha256=DIGEST, w20_sha256=prior.DIGEST, **provenance(root, dates))
    records = plan(root, h20, h21, meta, out)
    meta["manifest_sha256"] = file_sha256(out/"manifest.json")
    atomic_json(out/"run.json", meta)
    print("W22 preflight OK: 12 dates, 720 images, 648 windows", flush=True)
    if args.stage == "preflight":
        return out
    gpu(args, records, root, out, meta)
    meta["frozen"] = {f: file_sha256(out/f) for f in ("manifest.json", "timing.csv", "predictions.npz",
                                                       "links.json")}
    check(meta["frozen"]["manifest.json"] == meta["manifest_sha256"] and
          file_sha256(h21/"predictions.npz") == DIGEST, "Input changed during inference")
    atomic_json(out/"run.json", meta)
    print("W22 frozen 24 tracks, 624 links", flush=True)
    report.generate(out, h21, meta, old.load_truth(root, meta["gt"]))
    verify(out, meta)
    print("W22 verified W17+W18", flush=True)
    print("W22 complete. Return", out/"W22_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("preflight", "validate"))
    parser.add_argument("--w20-dir", required=True, type=Path)
    parser.add_argument("--w21-dir", required=True, type=Path)
    parser.add_argument("--boreas-root", type=Path, default=Path("/var/tmp/ljq2/data/boreas"))
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--gpu", type=int)
    run(parser.parse_args())
