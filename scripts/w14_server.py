"""Run W14 on the server. The preflight and unit tests require no GPU."""
import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from geometry.boreas_gt import load_camera_poses
from infer.cache import file_sha256, weights_summary
from scripts import w12_policy as w12
from scripts import w12_timeline as timeline
from scripts import w14_inference as inference
from scripts import w14_probe as probe
from scripts.w13_server import check, identity, measure, sha
from scripts.w9_action_manifest import ACTION_SPECS, atomic_json

ROOT = w12.ROOT


def make_inputs(root, out):
    sources, images, times = timeline.preflight(root, out, False)
    (out / "actions.json").rename(out / "w12_dense_actions.json")
    missing = [p for p in images if not (root / p).is_file()]
    check(not missing, f"Missing {len(missing)} W12 images, first paths: {missing[:3]}")
    hashes = {p: file_sha256(root / p) for p in images}
    plan, clips = {}, []
    for src in sources:
        seq, base = src["seq"], src["frame_idxs"][0]
        key = (seq, src["group"], src["stride"], base)
        b = next(i for i in w12.NEW_BATCHES if base in w12.BASES[i])
        clips.append(dict(key=key, batch_id=b, date=seq))
        windows = inference.window_ids(base)
        mapping = {}
        for idx in sorted({i for ids in windows.values() for i in ids}):
            path = f"{seq}/camera/{times[seq][idx]}.png"
            mapping[idx] = dict(path=path, sha256=hashes[path])
        check(len(mapping) == 16, "Expected 16 images per clip")
        plan[key] = mapping
    w12.validate_split(clips, w12.NEW_BATCHES)
    groups = w12.w10.group_clips_by_batch(clips)
    atomic_json(out / "windows.json", [
        dict(**identity(c["key"], c["batch_id"]), frames=plan[c["key"]],
             windows=inference.window_ids(c["key"][3])) for c in clips])
    return plan, groups


def provenance(root, sequences=w12.NEW_SEQS):
    code = ROOT / "vggt_repo" / "vggt"
    for name in ("models/vggt.py", "models/aggregator.py", "heads/camera_head.py"):
        check((code / name).is_file(), f"Missing VGGT source {name}")
    digest = hashlib.sha256()
    for p in sorted(code.rglob("*.py")):
        digest.update(str(p.relative_to(code)).encode())
        digest.update(p.read_bytes())
    return dict(commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                weights=weights_summary(), vggt_source=digest.hexdigest(),
                gt={s: file_sha256(root / s / "applanix/camera_poses.csv") for s in sequences})


def extract(results, out):
    features, baseline, arrays = {}, {}, {}
    for i, key in enumerate(sorted(results)):
        original = {n: results[key][n] for n in inference.ORIGINAL}
        baseline[key], features[key] = inference.describe(key, original)
        for s in w12.SIDES:
            for field, value in features[key][s].items():
                arrays[f"clip{i}_{s}_{field}"] = value
    atomic_json(out / "feature_keys.json", sorted(results))
    np.savez_compressed(out / "baseline_features.npz", **arrays)
    return baseline, features


def evaluate_actions(root, groups, results, baseline, out):
    gt = {s: load_camera_poses(str(root / s / "applanix/camera_poses.csv"))[1]
          for s in w12.NEW_SEQS}
    check(sum(map(len, groups.values())) == 30, "Expected 30 W14 clips")
    return score_actions(groups, results, baseline, out, gt)


def score_actions(groups, results, baseline, out, gt, full_window=None):
    """Evaluate local edits and optional, explicitly named whole-window controls."""
    full_window = full_window or {}
    labels, rows = {}, []
    for (seq, b), clips in groups.items():
        for c in clips:
            k = c["key"]
            nodes = k[3] + k[2] * np.arange(12)
            a = baseline[k]
            methods = inference.assemble(k, a, results[k])
            methods.update({n: fn(k, results[k]) for n, fn in full_window.items()})
            reference, scale = measure(a, gt[seq], nodes)
            for side, spec in ACTION_SPECS.items():
                error = []
                for i in spec["replace_edges"]:
                    t1, t2 = gt[seq][nodes[i:i+2]]
                    target = t1[:3, :3].T @ (t2[:3, 3] - t1[:3, 3])
                    error.append(np.linalg.norm(scale * a[i, :3, 3] - target))
                reference["risk_" + side] = float(np.mean(error))
            labels[k] = {}
            for name, edges in methods.items():
                check(np.isfinite(edges).all(), f"Invalid pose {k}: {name}")
                if name != "A" and name not in full_window:
                    keep = sorted(set(range(11)) - set(ACTION_SPECS[name[-1]]["replace_edges"]))
                    check(np.array_equal(a[keep], edges[keep]), "Modified non-target edges")
                metrics = reference if name == "A" else measure(edges, gt[seq], nodes, scale)[0]
                labels[k][name] = metrics
                rows.append(dict(**identity(k, b), action=name, gain=reference["rpe"]-metrics["rpe"],
                                 **{m: metrics[m] for m in ("rpe", "rot", "fixed", "ate")},
                                 risk_H=reference["risk_H"], risk_T=reference["risk_T"]))
    check(len(rows) == len(baseline) * (9 + len(full_window)), "Incomplete action table")
    w12.write_table(out / "labels.csv", rows)
    return labels


def run(args):
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print(f"W14 output {out}", flush=True)
    root = args.boreas_root.resolve()
    plan, groups = make_inputs(root, out)
    meta = provenance(root)
    meta.update(protocol="W14", windows_sha256=file_sha256(out / "windows.json"),
                preflight_only=args.preflight_only)
    atomic_json(out / "run.json", meta)
    print("W14 preflight OK: 30 clips, 480 images, 270 planned calls", flush=True)
    if args.preflight_only:
        return

    import torch
    from infer.vggt_runner import VGGTRunner
    from scripts.w14_report import report

    check(0 <= args.gpu < torch.cuda.device_count(), "Requested CUDA device unavailable")
    torch.cuda.set_device(args.gpu)
    check(torch.cuda.is_bf16_supported(), "VGGT requires bfloat16 support for this protocol")
    meta.update(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(args.gpu),
                cuda=torch.version.cuda)
    version = sha(json.dumps({k: meta[k] for k in ("commit", "weights", "vggt_source",
                                                    "torch", "gpu", "cuda")}, sort_keys=True).encode())
    cache = args.out_dir.resolve() / "cache" / version
    atomic_json(out / "run.json", meta)
    torch.cuda.reset_peak_memory_stats()
    runner = VGGTRunner(device=f"cuda:{args.gpu}")
    start = time.perf_counter()
    results, stats = inference.infer(plan, root, cache, runner, version, out)
    torch.cuda.synchronize()
    meta.update(wall_sec=time.perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                reused=sum(r["hit"] for r in stats), cache_version=version)
    del runner
    baseline, features = extract(results, out)
    meta["features_sha256"] = file_sha256(out / "baseline_features.npz")
    atomic_json(out / "run.json", meta)
    for seq, digest in meta["gt"].items():
        check(file_sha256(root / seq / "applanix/camera_poses.csv") == digest, "GT changed")
    labels = evaluate_actions(root, groups, results, baseline, out)
    decisions, scores = probe.cross_fit(features, labels)
    w12.write_table(out / "heldout_scores.csv", scores)
    report(out, groups, labels, decisions, meta)
    print("W14 complete. Return", out / "W14_RESULT.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boreas-root", type=Path, default=Path("/var/tmp/ljq2/data/boreas"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--preflight-only", action="store_true")
    run(parser.parse_args())
