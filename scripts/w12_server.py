"""Run W12 from the repository root with python -m scripts.w12_server."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from scripts import w12_policy as policy
from scripts.w9_action_manifest import (
    ACTION_SPECS, DEV_SEQS, GROUPS, STRIDE, atomic_json, build_records, image_timeline,
)

ROOT = policy.ROOT
NEW_BATCHES = (3, 4)


def run_script(name, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)],
                   check=True, cwd=ROOT)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources_and_images(root):
    sources, images = [], set()
    for seq in DEV_SEQS:
        times = image_timeline(root, seq)
        last = policy.BASES[4][-1] + STRIDE * 11
        if last >= len(times) or any(a >= b for a, b in zip(times[:last], times[1:last + 1])):
            raise ValueError(f"{seq}: need increasing GPSTime through frame {last}")
        for b in NEW_BATCHES:
            for g, base in zip(GROUPS, policy.BASES[b]):
                idx = [base + i * STRIDE for i in range(12)]
                sources.append(dict(seq=seq, group=g, stride=STRIDE, frame_idxs=idx[:8]))
                required = set(idx)
                for spec in ACTION_SPECS.values():
                    required.update(base + i for i in spec["rel_idxs"])
                images.update(f"{seq}/camera/{times[i]}.png" for i in required)
    return sources, sorted(images)


def prepare(root, out, fetch):
    from scripts.w2_bgroup_manifest import expand_bgroup
    from ReViT_prepare_holdout import download

    if fetch:
        for seq in DEV_SEQS:
            download(f"{seq}/applanix/camera_poses.csv", root=root)
    sources, images = sources_and_images(root)
    missing = [key for key in images if not (root / key).is_file()]
    print(f"W12: {len(missing)} missing / {len(images)} images", flush=True)
    if missing and not fetch:
        raise FileNotFoundError("Pass --fetch to retrieve missing Boreas images")
    if missing:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, _ in enumerate(pool.map(lambda key: download(key, root=root), missing), 1):
                if i % 30 == 0:
                    print(f"Downloaded {i}/{len(missing)}", flush=True)
    manifest, clips = expand_bgroup(sources, str(root), offsets=(0, 2, 4), protocol="triple")
    if len(manifest) != 90 or len(clips) != 30 or not all(c["complete"] for c in clips):
        raise ValueError("Incomplete baseline manifest. Check image decoding and timestamps.")
    actions = []
    for b in NEW_BATCHES:
        windows = [w for w in manifest if w["base_idx"] in policy.BASES[b]]
        for row in build_records(windows, root):
            actions.append(dict(row, batch_id=b, stage="expand"))
    atomic_json(out / "manifest.json", manifest)
    atomic_json(out / "actions.json", actions)
    return manifest


def baseline_features(manifest, cache):
    """Read only the original three windows of each clip, before candidate inference."""
    from scripts import w9_local_actions as w9
    from scripts.w4_edge_scoring import load_clip_windows

    windows = load_clip_windows(manifest, cache)
    batch_for = {base: b for b in NEW_BATCHES for base in policy.BASES[b]}
    target = []
    for key, original in sorted(windows.items()):
        seq, _, stride, base = key
        _, scale = w9.build_b2_edges(original, base, stride)
        clip = dict(key=key, date=seq, batch_id=batch_for[base])
        for side in policy.SIDES:
            conf = w9.original_confidence(manifest, cache, key, side)
            features = w9.side_features(original, scale, base, stride, side, conf)
            for field in policy.SIGNALS:
                source = field + "_mean" if field.endswith("_conf") else field
                clip[f"{field}_{side}"] = float(features[source])
        target.append(clip)
    policy.validate_split(target, NEW_BATCHES)
    return target


def fresh(train, root, out, cache, gpu, fetch):
    import torch
    from infer.cache import weights_summary

    if not torch.cuda.is_available() or not 0 <= gpu < torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {gpu} unavailable")
    if not (ROOT / "vggt_repo/vggt/models/vggt.py").is_file():
        raise FileNotFoundError("Link the server VGGT checkout at vggt_repo/")
    weights = weights_summary()
    manifest = prepare(root, out, fetch)
    atomic_json(out / "gpu.json", dict(device=torch.cuda.get_device_name(gpu),
                                       torch=str(torch.__version__), weights_sha256=weights,
                                       gt_sha256={s: sha(root / s / "applanix/camera_poses.csv")
                                                  for s in DEV_SEQS}))
    run_script("w1_multi_seq_eval.py", "--manifest", out / "manifest.json",
               "--seq-dir", root, "--output-dir", cache, "--gpu", gpu)
    target = baseline_features(manifest, cache)
    rows = policy.plan(train, target, out)
    digest = sha(out / "choices.csv")
    print(f"Frozen W12 choices SHA256 {digest}", flush=True)
    run_script("w9_local_actions.py", "--manifest", out / "manifest.json",
               "--actions", out / "actions.json", "--cache-dir", cache,
               "--action-cache-dir", cache / "actions", "--boreas-root", root,
               "--out-dir", cache / "predictions", "--stage", "all", "--device", f"cuda:{gpu}")
    stats = json.loads((cache / "predictions/run_summary.json").read_text())
    if stats["status_counts"] != {"ok": 150} or stats["n_action_windows"] != 60:
        raise RuntimeError(f"Candidate generation incomplete: {stats}")
    report = out / "evaluation"
    run_script("w9_evaluate.py", "--predictions-dir", cache / "predictions",
               "--boreas-root", root, "--paired", "", "--out-dir", report)
    scored = policy.load_report(report, NEW_BATCHES)
    if [policy.visible(c) for c in scored] != target or sha(out / "choices.csv") != digest:
        raise ValueError("Baseline features or frozen choices changed during evaluation")
    policy.evaluate(scored, rows, out)
    # Keep exact random means and both P90 conventions from W10.
    budget, _ = policy.w10.evaluate_policy(scored, "random", policy.K)
    atomic_json(out / "random.json", budget)
    atomic_json(out / "inference.json", stats)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--boreas-root", type=Path, default=Path("/var/tmp/ljq2/data/boreas"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--fetch", action="store_true", help="Download missing Boreas files")
    parser.add_argument("--history-only", action="store_true", help="W9/W11 replay, no GPU")
    args = parser.parse_args()
    work = args.out_dir.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = work / stamp
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out}", flush=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    metadata = dict(commit=commit, started_utc=stamp, history_only=args.history_only,
                    policy_sha256=sha(Path(policy.__file__)), inputs_sha256={
                        f"{name}/{table}.csv": sha(ROOT / "report" / name / f"{table}.csv")
                        for name in policy.HISTORY for table in ("actions", "gains", "features", "edges")})
    atomic_json(out / "run.json", metadata)
    train = policy.historical(out / "lodo")
    if not args.history_only:
        metadata["choices_sha256"] = fresh(train, args.boreas_root.resolve(), out / "future",
                                           work / "cache", args.gpu, args.fetch)
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(out / "run.json", metadata)
    archive = shutil.make_archive(str(out), "zip", root_dir=out)
    print(f"W12 complete. Return {archive}", flush=True)


if __name__ == "__main__":
    main()
