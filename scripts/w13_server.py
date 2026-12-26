"""W13 CPU replay of W12-R1. The planning stage has no access to GT or losses."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from geometry.boreas_gt import load_camera_poses
from scripts import w12_policy as w12
from scripts import w13_motion as motion
from scripts import w9_evaluate as evaluation
from scripts import w9_local_actions as w9
from scripts.w9_action_manifest import atomic_json, ACTION_SPECS

SOURCE = "8da83e33a3f85c619c0d07c334387c41a58e0b6b"
SELECTORS = ("gain_rank", "fixed_T", "motion")
MAIN = "motion_adaptive"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))


def identity(key, batch):
    seq, group, stride, base = key
    return dict(seq=seq, group=group, stride=stride, base=base, batch_id=batch)


def read_edges(cache, key, side):
    path = cache / "predictions" / "predictions" / w9.clip_name(key) / (side + ".npz")
    with np.load(path, allow_pickle=False) as record:
        check(str(record["action"]) == side and str(record["status"]) == "ok", str(path))
        nodes = key[3] + key[2] * np.arange(12)
        check(np.array_equal(nodes, record["nodes"]), f"Incorrect frame ids in {path}")
        edges = record["edges"].astype(float)
        check(edges.shape == (11, 4, 4) and np.isfinite(edges).all(), str(path))
    return edges


def inputs(z):
    meta = json.loads(z.read("run.json"))
    check(meta["commit"] == SOURCE and meta["protocol"] == "W12-R1"
          and meta.get("finished_utc") and not meta["history_only"], "Expected completed W12-R1")
    check(sha(z.read("future/choices.csv")) == meta["choices_sha256"], "W12 choices hash mismatch")
    choices = csv_rows(z, "future/choices.csv")
    keys = {w12.w10.clip_key(r): r for r in choices}
    check(len(keys) == len(choices) == 30, "Expected 30 unique W12 clips")
    clips = [dict(key=k, date=k[0], batch_id=int(row["batch_id"])) for k, row in keys.items()]
    w12.validate_split(clips, w12.NEW_BATCHES)
    frames = {k: {} for k in keys}
    offsets = set()
    for w in json.loads(z.read("future/manifest.json")):
        key, offset = w9.clip_key(w), int(w["offset"])
        expected = [key[3] + (i + offset) * key[2] for i in range(8)]
        check(offset in (0, 2, 4) and (key, offset) not in offsets and w["frame_idxs"] == expected
              and len(w["timestamps"]) == 8 and w["ready"], "Invalid baseline window")
        offsets.add((key, offset))
        for idx, ts in zip(expected, w["timestamps"]):
            check(type(ts) is int and frames[key].setdefault(idx, ts) == ts, "Timestamp mismatch")
    check(len(offsets) == 90, "Missing baseline windows")
    stamps = {k: [t[i] for i in sorted(t)] for k, t in frames.items()}
    return keys, stamps, w12.w10.group_clips_by_batch(clips)


def plan(keys, times, groups, cache, out):
    # Do not open any candidate .npz until all three allocations have been written.
    base = {k: read_edges(cache, k, "A") for k in keys}
    selections, rows = {}, []
    for (_, b), items in groups.items():
        batch = sorted(c["key"] for c in items)
        chosen, risk = motion.allocate({k: base[k] for k in batch}, {k: times[k] for k in batch})
        fixed = w12.w10.select_actions(items, "fixed_T", 3)
        for k in batch:
            row = keys[k]
            check(row["fixed_T"] == fixed.get(k, "A"), "Unexpected fixed_T allocation")
            selections[k] = dict(fixed_T=row["fixed_T"], gain_rank=row["gain_rank"],
                                 motion=chosen.get(k, "A"))
            rows.append(dict(**identity(k, b), **selections[k], risk_H=risk[k]["H"], risk_T=risk[k]["T"]))
        for selector in SELECTORS:
            sides = [selections[k][selector] for k in batch]
            check(set(sides) <= {"H", "T", "A"} and sides.count("A") == 2, "Invalid K=3")
    w12.write_table(out / "selections.csv", rows)
    return base, selections


def assemble(base, times, selections, keys, cache, out):
    predictions, weights = {}, []
    for k, a in base.items():
        methods = {"A": a}
        for policy, side in selections[k].items():
            if side == "A":
                for label in ("hard", "trans", "half", "adaptive", "smooth", "scale"):
                    methods[policy + "_" + label] = a
                continue
            ctx = motion.context(a, times[k], side)
            methods[policy + "_smooth"] = motion.smooth(a, ctx)
            methods[policy + "_scale"] = read_edges(cache, k, "S-" + side)
            candidate = read_edges(cache, k, side)
            variants, alpha = motion.fuse(a, candidate, ctx)
            methods.update({policy + "_" + name: edges for name, edges in variants.items()})
            weights.append(dict(**identity(k, int(keys[k]["batch_id"])), selector=policy,
                                side=side, alpha=alpha))
        predictions[k] = methods
    w12.write_table(out / "weights.csv", weights)
    return predictions, weights


def measure(edges, gt, nodes, scale=None):
    result = evaluation.w5.clip_metrics(w9.build_chain(edges), gt, nodes)
    scale = result["sim3_scale"] if scale is None else scale
    diag = evaluation.edge_diagnostics(edges, gt, nodes, result["sim3_scale"], scale)
    metrics = dict(rpe=result["rpe_trans"], ate=result["ate"], rot=result["rpe_rot"],
                   fixed=float(np.mean([e["fixed_scale_trans_err"] for e in diag])))
    check(all(np.isfinite(x) for x in metrics.values()), "Non-finite pose error")
    return metrics, scale


def score(z, predictions, keys, times, root, cache):
    # GT and the full H/T table are first read after freezing selections and weights.
    info = json.loads(z.read("future/gpu.json"))
    gt = {}
    for seq in w12.NEW_SEQS:
        path = root / seq / "applanix/camera_poses.csv"
        check(sha(path.read_bytes()) == info["gt_sha256"][seq], f"GT changed: {seq}")
        gt[seq] = load_camera_poses(str(path))
    rows = csv_rows(z, "future/evaluation/actions.csv")
    archive = {(w12.w10.clip_key(r), r["action"]): r for r in rows}
    check(len(archive) == len(rows) == 150, "Incomplete W12 action table")
    scores, losses = {}, {}
    for k, methods in predictions.items():
        stamps, poses = gt[k[0]]
        nodes = k[3] + k[2] * np.arange(12)
        check(stamps[nodes].tolist() == times[k], f"GT timeline mismatch: {k}")
        a = methods["A"]
        baseline, scale = measure(a, poses, nodes)
        losses[k] = {}
        for side in w9.ACTIONS:
            edges = a if side == "A" else read_edges(cache, k, side)
            if side != "A":
                keep = sorted(set(range(11)) - set(ACTION_SPECS[side[-1]]["replace_edges"]))
                check(np.array_equal(a[keep], edges[keep]), f"Unrelated edges modified: {k} {side}")
            ref = archive[k, side]
            metrics, _ = measure(edges, poses, nodes, scale)
            check(ref["status"] == "ok" and int(ref["batch_id"]) == int(keys[k]["batch_id"])
                  and all(abs(metrics[m] - float(ref[col])) < 1e-6 for m, col in
                          (("rpe", "rpe_trans"), ("ate", "ate"), ("rot", "rpe_rot"))),
                  f"W12 cache/metric mismatch: {k} {side}")
            losses[k][side] = metrics["rpe"]
        scores[k] = {m: measure(edges, poses, nodes, scale)[0] if edges is not a else baseline
                     for m, edges in methods.items()}
    return scores, losses


def decomposition(losses, choices, groups, policy):
    """Three exact-budget losses plus a separate post-call veto diagnostic."""
    actual, best_side, oracle, veto, best_t = [], [], [], [], []
    for items in groups.values():
        keys = [c["key"] for c in items]
        gain = {k: losses[k]["A"] - min(losses[k]["H"], losses[k]["T"]) for k in keys}
        t_gain = {k: losses[k]["A"] - losses[k]["T"] for k in keys}
        optimal = sorted(keys, key=lambda k: (-gain[k], k))[:3]
        tails = sorted(keys, key=lambda k: (-t_gain[k], k))[:3]
        for k in keys:
            action = choices[k][policy]
            a = losses[k]["A"]
            actual.append(losses[k][action])
            veto.append(min(actual[-1], a))
            best_side.append(a - gain[k] if action != "A" else a)
            oracle.append(a - gain[k] if k in optimal else a)
            best_t.append(a - t_gain[k] if k in tails else a)
    raw, side, full, reject, tail = map(lambda x: float(np.mean(x)),
                                       (actual, best_side, oracle, veto, best_t))
    return dict(raw=raw, best_side=side, oracle=full, side_gap=raw - side,
                selection_gap=side - full, oracle_keep=reject, best_tail=tail)


def summarize(scores, keys, selections, out):
    methods = list(next(iter(scores.values())))
    detail, totals = [], []
    for k, variants in scores.items():
        for name, values in variants.items():
            selector, mode = name.rsplit("_", 1) if name != "A" else ("", "")
            side = selections[k][selector] if selector else "A"
            paid = int(side != "A" and mode not in ("smooth", "scale"))
            detail.append(dict(**identity(k, int(keys[k]["batch_id"])), method=name,
                               side=side, calls=paid, **values, gain=scores[k]["A"]["rpe"] - values["rpe"]))
    for name in methods:
        rows = [d for d in detail if d["method"] == name]
        loss = np.array([r["rpe"] for r in rows])
        gains = np.array([r["gain"] for r in rows])
        calls = sum(r["calls"] for r in rows)
        check(calls == (0 if name == "A" or name.endswith(("_smooth", "_scale")) else 18),
              f"Call mismatch {name}")
        totals.append(dict(method=name, calls=calls, mean=float(loss.mean()),
                           p90=float(np.percentile(loss, 90)), helped=int(sum(gains > 0)),
                           harmed=int(sum(gains < 0)), worst=float(min(gains)),
                           **{m: float(np.mean([r[m] for r in rows])) for m in ("ate", "fixed", "rot")}))
    w12.write_table(out / "per_clip.csv", detail)
    w12.write_table(out / "metrics.csv", totals)
    return {r["method"]: r for r in totals}


def main():
    from scripts.w13_report import write_report

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cache", "boreas-root", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("Output", out, flush=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=w12.ROOT, text=True).strip()
    provenance = dict(commit=commit, w12_commit=SOURCE, archive_sha256=sha(args.archive.read_bytes()))
    with zipfile.ZipFile(args.archive) as z:
        keys, times, groups = inputs(z)
        base, choices = plan(keys, times, groups, args.cache, out)
        predictions, weights = assemble(base, times, choices, keys, args.cache, out)
        provenance.update({name: sha((out / name).read_bytes()) for name in ("selections.csv", "weights.csv")})
        atomic_json(out / "frozen.json", provenance)
        print("Frozen choices and fusion weights. Checking all 150 cached actions.", flush=True)
        scores, losses = score(z, predictions, keys, times, args.boreas_root, args.cache)
        reference = {r["policy"]: r["mean_m"] for r in json.loads(z.read("future/summary.json"))["overall"]}
    totals = summarize(scores, keys, choices, out)
    gaps = {s: decomposition(losses, choices, groups, s) for s in SELECTORS}
    for old, new in (("A", "A"), ("fixed_T", "fixed_T_hard"), ("gain_rank", "gain_rank_hard"),
                     ("matched_scale", "gain_rank_scale")):
        check(abs(totals[new]["mean"] - reference[old]) < 1e-6, f"Replay mismatch: {old}")
    check(abs(gaps["gain_rank"]["oracle"] - reference["oracle_gain"]) < 1e-6, "Oracle mismatch")
    atomic_json(out / "summary.json", dict(metrics=totals, diagnostic=gaps, **provenance))
    write_report(out, commit, MAIN, scores, losses, groups, weights, totals, gaps)
    print("W13 complete. Return", out / "W13_RESULT.md", flush=True)


if __name__ == "__main__":
    main()
