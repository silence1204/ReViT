"""Boreas date transfer. Preflight needs W14 files and six timelines, no GPU."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np

from geometry.boreas_gt import load_camera_poses
from infer.cache import file_sha256
from scripts import w14_inference as inf
from scripts import w14_server as old
from scripts import w15_policy as policy
from scripts.w9_action_manifest import atomic_json, image_timeline
from scripts.w12_policy import write_table
from scripts.w13_server import check, identity, sha
from scripts.w15_report import report


def fetch_missing(root, rel):
    from ReViT_prepare_holdout import download
    for attempt in range(3):
        try:
            download(rel, root=root)
            return
        except (OSError, EOFError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not retrieve {rel}") from exc
            time.sleep(2 ** attempt)


def audit_timeline(seq, times, start, end):
    """Check every transition in the closed input span, preserving absolute CSV indices."""
    check(len(times) > end, f"{seq}: short timeline, need {end+1} rows, got {len(times)}")
    ties = [i for i in range(start - 1) if times[i] == times[i+1]]
    for i in range(start, end):
        a, b = times[i], times[i+1]
        if b <= a:
            kind = "duplicate" if a == b else "reversed"
            raise ValueError(f"{seq}: {kind} timeline at frames {i}/{i+1}, GPSTime {a}/{b}")
    print(f"W15 timeline {seq}: {len(times)} rows, required frames {start}..{end}, "
          f"unused prefix duplicate pairs={len(ties)}", flush=True)
    return dict(rows=len(times), start=start, end=end, prefix_duplicate_left=ties)


def preflight(root, groups, fetch, out):
    times, digests, audit = {}, {}, {}
    for seq in policy.DATES:
        rel = f"{seq}/applanix/camera_poses.csv"
        if fetch and not (root / rel).is_file():
            fetch_missing(root, rel)
        digests[seq] = file_sha256(root / rel)
        times[seq] = image_timeline(root, seq)
        clips = [c["key"] for (s, _), batch in groups.items() if s == seq for c in batch]
        start = min(k[3] for k in clips)
        end = max(k[3] + 11 * k[2] for k in clips)
        audit[seq] = audit_timeline(seq, times[seq], start, end)
    atomic_json(out / "timeline.json", audit)
    paths, manifest = set(), []
    for (seq, b), clips in groups.items():
        for c in clips:
            key = c["key"]
            windows = inf.window_ids(key[3])
            ids = sorted({i for f in windows.values() for i in f})
            frames = {i: f"{seq}/camera/{times[seq][i]}.png" for i in ids}
            paths.update(frames.values())
            manifest.append(dict(**identity(key, b), windows=windows, frames=frames))
    check(len(groups) == 12 and len(manifest) == 60 and len(paths) == 960, "W15 plan mismatch")
    atomic_json(out / "manifest.json", manifest)
    missing = sorted(p for p in paths if not (root / p).is_file())
    print(f"W15 missing images: {len(missing)} / 960", flush=True)
    return manifest, missing, digests


def prepare(root, manifest, missing, fetch, out):
    if missing:
        check(fetch, "Missing validation PNGs, pass --fetch to download")
        with ThreadPoolExecutor(max_workers=4) as pool:
            for n, _ in enumerate(pool.map(partial(fetch_missing, root), missing), 1):
                if n % 30 == 0 or n == len(missing):
                    print(f"W15 downloaded {n}/{len(missing)}", flush=True)
    plan, entries = {}, []
    for row in manifest:
        key = (row["seq"], row["group"], row["stride"], row["base"])
        frames = {i: dict(path=p, sha256=file_sha256(root / p)) for i, p in row["frames"].items()}
        plan[key] = frames
        entries.append({**row, "frames": frames})
    atomic_json(out / "windows.json", entries)
    return plan


def freeze(out, train, labels, target, groups):
    choices, rows, scores = policy.plan_actions(train, labels, target, groups)
    write_table(out / "scores.csv", scores)
    write_table(out / "frozen.csv", rows)
    digest = file_sha256(out / "frozen.csv")
    print("W15 choices frozen before candidate inference:", digest, flush=True)
    return choices, digest


def pipeline(plan, groups, root, cache, runner, version, out, train, labels, meta):
    start = time.perf_counter()
    results, stats = inf.infer_windows(plan, root, cache, runner, version, inf.ORIGINAL, "W15 original")
    baseline, target = old.extract(results, out)
    choices, digest = freeze(out, train, labels, target, groups)
    meta.update(frozen_sha256=digest, features_sha256=file_sha256(out / "baseline_features.npz"))
    atomic_json(out / "run.json", meta)
    paid, more = inf.infer_windows(plan, root, cache, runner, version, inf.PAID, "W15 candidate")
    for key in results:
        results[key].update(paid[key])
    stats.extend(more)
    check(len(stats) == 540, "Incomplete W15 inference")
    write_table(out / "timing.csv", stats)
    meta.update(reused=sum(r["hit"] for r in stats), wall_sec=time.perf_counter() - start)
    return results, baseline, choices


def locations(keys, gt):
    return {k: gt[k[0]][k[3] + k[2] * np.arange(12), :2, 3] for k in keys}


def overlap(train_xy, test_xy):
    """Post-freeze only. Distances between sampled target nodes in the ENU plane."""
    points = np.vstack(list(train_xy.values()))
    rows = {}
    for key, xy in test_xy.items():
        d = np.linalg.norm(xy[:, None, :] - points[None, :, :], axis=-1).min(axis=1)
        check(np.isfinite(d).all(), "Bad position data")
        rows[key] = dict(median_nearest_m=float(np.median(d)), nodes_within_25m=int(sum(d <= 25)),
                         path_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()))
    return rows


def evaluate(root, out, train, groups, results, baseline, choices, meta):
    check(file_sha256(out / "frozen.csv") == meta["frozen_sha256"], "Policy file changed")
    gt = {}
    for s, digest in {**meta["gt"], **meta["validation_gt"]}.items():
        path = root / s / "applanix/camera_poses.csv"
        check(file_sha256(path) == digest, f"Timeline changed: {s}")
        gt[s] = load_camera_poses(str(path))[1]
    spatial = overlap(locations(train, gt), locations(results, gt))
    full = {n: partial(policy.reassemble, name=n) for n in policy.REORDER}
    labels = old.score_actions(groups, results, baseline, out, gt, full)
    report(out, groups, labels, choices, spatial, meta)


def run(args):
    work = args.out_dir.resolve()
    out = work / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W15 output", out, flush=True)
    root = args.boreas_root.resolve()
    train, labels, history = policy.training_data(args.w14_dir.resolve())
    print("W14 replay OK", history["replay"], flush=True)
    meta = old.provenance(root)
    for field in ("vggt_source", "weights", "gt"):
        check(meta[field] == history["source"][field], f"W14 {field} mismatch")
    groups = policy.batches()
    manifest, missing, digests = preflight(root, groups, args.fetch, out)
    meta.update(protocol="W15", history=history, validation_gt=digests,
                manifest_sha256=file_sha256(out / "manifest.json"), preflight_only=args.preflight_only)
    atomic_json(out / "run.json", meta)
    print("W15 preflight OK: 6 dates, 60 clips, 960 images, 540 planned calls", flush=True)
    if args.preflight_only:
        return

    import torch
    from infer.vggt_runner import VGGTRunner
    check(0 <= args.gpu < torch.cuda.device_count(), "Requested CUDA device unavailable")
    torch.cuda.set_device(args.gpu)
    check(torch.cuda.is_bf16_supported(), "VGGT needs bfloat16 for this protocol")
    plan = prepare(root, manifest, missing, args.fetch, out)
    meta.update(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(args.gpu),
                cuda=torch.version.cuda, windows_sha256=file_sha256(out / "windows.json"))
    version = sha(json.dumps({k: meta[k] for k in ("commit", "weights", "vggt_source",
                                                    "torch", "gpu", "cuda")}, sort_keys=True).encode())
    meta["cache_version"] = version
    atomic_json(out / "run.json", meta)
    torch.cuda.reset_peak_memory_stats()
    runner = VGGTRunner(device=f"cuda:{args.gpu}")
    results, baseline, choices = pipeline(plan, groups, root, work / "cache" / version, runner,
                                          version, out, train, labels, meta)
    torch.cuda.synchronize()
    meta["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    del runner
    atomic_json(out / "run.json", meta)
    evaluate(root, out, train, groups, results, baseline, choices, meta)
    print("W15 complete. Return", out / "W15_RESULT.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boreas-root", type=Path, default=Path("/var/tmp/ljq2/data/boreas"))
    parser.add_argument("--w14-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing timelines and, in full runs, PNGs")
    parser.add_argument("--preflight-only", action="store_true")
    run(parser.parse_args())
