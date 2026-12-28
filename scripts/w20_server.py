"""W20 archival checks and VGGT marker intervention. No training."""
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
from scripts import w20_effects as effects
from scripts import w20_probe as probe
from scripts import w20_report as report
from scripts.w9_action_manifest import atomic_json, image_timeline
from scripts.w12_policy import write_table
from scripts.w13_server import check, sha
from scripts.w14_server import provenance
from scripts.w15_server import audit_timeline
from scripts.w16_server import cache_version


def plan(root, folders, out, model):
    """Verify images and their order against W17/W18. No reference poses are loaded."""
    records = {}
    for batch, folder in folders.items():
        commit, digest, path_hash, dates = archive.PINS[batch]
        meta = json.loads((folder/"run.json").read_text(encoding="utf-8"))
        check(meta["stage"] == "validate" and meta["protocol"] == batch and meta["commit"] == commit
              and set(meta["gt"]) == set(dates) and meta["paths_sha256"] == path_hash,
              f"Wrong {batch} history")
        check(file_sha256(folder/"predictions.npz") == meta["predictions_sha256"] == digest
              and file_sha256(folder/"images.json") == meta["images_sha256"], f"Changed {batch} archive")
        for k in ("weights", "vggt_source"):
            check(meta[k] == model[k], f"{batch} {k} does not match")
        images = json.loads((folder/"images.json").read_text(encoding="utf-8"))
        nodes = archive.NODES[batch]
        paths = []
        for seq in dates:
            check(model["gt"][seq] == meta["gt"][seq], f"Different timeline {seq}")
            times = image_timeline(root, seq)
            audit_timeline(seq, times, nodes[0], nodes[-1])
            frames = []
            for i in nodes:
                rel = f"{seq}/camera/{times[i]}.png"
                row = images[seq][str(i)]
                check(row["path"] == rel and file_sha256(root/rel) == row["sha256"],
                      f"Unexpected image {rel}")
                paths.append(rel)
                frames.append(row)
            records[seq] = dict(batch=batch, frames=frames)
        check(len(set(paths)) == 360 and sha("\n".join(sorted(paths)).encode()) == path_hash,
              f"Different {batch} paths")
    check(len(records) == 12, "Missing or repeated dates")
    atomic_json(out/"manifest.json", dict(records=records, modes=probe.MODES, layers=probe.LAYERS))
    return records


def smoke(runner, root, records):
    """Ensure the passive readouts do not perturb predictions before a long run."""
    checks = []
    for batch in ("W17", "W18"):
        seq = next(s for s, v in records.items() if v["batch"] == batch)
        paths = [str(root/f["path"]) for f in records[seq]["frames"][:8]]
        for name in ("s0", "s3"):
            before = probe.plain(runner, paths, name)
            after = probe.capture(runner, paths, name)
            err = float(np.max(np.abs(before-after["T_wc"])))
            check(probe.valid(after) and err <= 1e-4, f"Passive readout changed {seq}/{name}: {err}")
            checks.append(dict(seq=seq, method=name, max_abs=err))
            print(f"W20 passive {seq} {name} max_abs={err:.8g}", flush=True)
    return checks


def infer(records, root, cache, runner, version, out):
    arrays, timing, risks, layers = {}, [], [], []
    for seq, data in records.items():
        batch = data["batch"]
        nodes = archive.NODES[batch]
        for name, spec in probe.MODES.items():
            windows = []
            identity = dict(batch=batch, seq=seq, method=name)
            for i in range(27):
                frames = data["frames"][2*i:2*i+8]
                paths = [str(root/row["path"]) for row in frames]
                sig = sha(json.dumps([version, name, spec, probe.LAYERS, frames], sort_keys=True).encode())
                path = cache/seq/name/f"{i}.npz"
                start = time.perf_counter()
                result, hit = probe.cached(path, sig, lambda: probe.capture(runner, paths, name))
                timing.append(dict(**identity, window=i, signature=sig, hit=int(hit),
                                   seconds=time.perf_counter()-start))
                windows.append(dict(frame_idxs=list(nodes[2*i:2*i+8]), **result))
            frozen, signals, profiles = effects.assemble(windows, nodes)
            for k, a in frozen.items():
                arrays[f"{seq}_{name}_{k}"] = a
            risks.extend(dict(**identity, **r) for r in signals)
            layers.extend(dict(**identity, **r) for r in profiles)
            print(f"W20 {len(timing)}/1944 windows, {sum(r['hit'] for r in timing)} reused", flush=True)
    check(len(timing) == 1944 and len(risks) == 1872 and len(layers) == 7776, "Incomplete capture")
    np.savez_compressed(out/"predictions.npz", **arrays)
    write_table(out/"timing.csv", timing)
    write_table(out/"layers.csv", layers)
    atomic_json(out/"signals.json", risks)
    return sum(r["hit"] for r in timing)


def gpu(args, records, root, out, meta):
    from infer.vggt_runner import VGGTRunner
    check(args.gpu is not None and 0 <= args.gpu < torch.cuda.device_count(), "Set the allocated --gpu")
    torch.cuda.set_device(args.gpu)
    check(torch.cuda.is_bf16_supported(), "VGGT needs bfloat16")
    torch.cuda.reset_peak_memory_stats()
    meta.update(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(args.gpu), cuda=torch.version.cuda)
    version = meta["cache_version"] = cache_version(meta)
    runner = VGGTRunner(device=f"cuda:{args.gpu}")
    meta["smoke"] = smoke(runner, root, records)
    atomic_json(out/"run.json", meta)
    print("W20 passive checks OK", flush=True)
    start = time.perf_counter()
    hits = infer(records, root, args.out_dir.resolve()/"cache"/version, runner, version, out)
    torch.cuda.synchronize()
    meta.update(reused=hits, peak_mib=torch.cuda.max_memory_allocated()/2**20, wall_sec=time.perf_counter()-start)


def verify(out, meta):
    for filename, digest in meta["frozen"].items():
        check(file_sha256(out/filename) == digest, f"Changed {filename}")
    expected = {(s, n) for s in meta["gt"] for n in probe.MODES}
    for name, indices in (("tracks", [()]), ("timing", [(str(i),) for i in range(27)]),
                          ("links", [(str(i),) for i in range(26)]),
                          ("layers", [(str(i), str(j)) for i in range(27) for j in probe.LAYERS])):
        with (out/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        keys = [(r["seq"], r["method"])+tuple(r[k] for k in ("window", "link", "layer") if k in r)
                for r in rows]
        check(len(set(keys)) == len(rows) and set(keys) == {pair+idx for pair in expected for idx in indices},
              f"Incomplete or duplicate {name}")
    summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
    check(set(summary) == {"W17", "W18"} and meta["commit"] in (out/"W20_RESULT.md").read_text(
        encoding="utf-8"), "Incorrect W20 report")


def run(args):
    out = args.out_dir.resolve()/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W20 output", out, flush=True)
    root = args.boreas_root.resolve()
    folders = dict(W17=args.w17_dir.resolve(), W18=args.w18_dir.resolve())
    dates = [s for batch in folders for s in archive.PINS[batch][3]]
    meta = dict(protocol="W20", stage=args.stage, **provenance(root, dates))
    records = plan(root, folders, out, meta)
    meta["manifest_sha256"] = file_sha256(out/"manifest.json")
    atomic_json(out/"run.json", meta)
    print("W20 preflight OK: 12 tracks, 720 images, 1944 windows", flush=True)
    if args.stage == "preflight":
        return out
    gpu(args, records, root, out, meta)
    meta["frozen"] = {f: file_sha256(out/f) for f in ("predictions.npz", "signals.json", "timing.csv",
                                                       "layers.csv", "manifest.json")}
    check(meta["manifest_sha256"] == meta["frozen"]["manifest.json"], "Changed input manifest")
    atomic_json(out/"run.json", meta)
    report.generate(out, folders, old.load_truth(root, meta["gt"]), meta)
    verify(out, meta)
    print("W20 verified validate", flush=True)
    print("W20 complete. Return", out/"W20_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("preflight", "validate"))
    parser.add_argument("--w17-dir", type=Path, required=True)
    parser.add_argument("--w18-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--boreas-root", type=Path, default=Path("/var/tmp/ljq2/data/boreas"))
    parser.add_argument("--gpu", type=int)
    run(parser.parse_args())
