"""W12: learn within-batch action preferences from W9/W11 development dates."""
import csv
from pathlib import Path

import numpy as np

from scripts import w10_budget_replay as w10
from scripts.w9_action_manifest import DEV_SEQS, GROUPS, STRIDE, atomic_json

ROOT = Path(__file__).resolve().parents[1]
SIDES = ("H", "T")
K = 3
SIGNALS = ("depth_conf", "world_conf", "geometry_risk_deg", "rotation_risk_deg")
COLUMNS = ("tail", *SIGNALS)
VARIANTS = {"gain_rank": COLUMNS, "no_side": SIGNALS, "conf_only": COLUMNS[:3]}
ALPHA = 10.0
GAIN_UNIT = 0.01  # metres
HISTORY = ("w9_local_actions_review", "w11_frozen30_results")
BASES = {
    0: tuple(1000 + 300 * g for g in GROUPS),
    **{b: tuple(6500 + 1500 * (b - 1) + 300 * i for i in range(5))
       for b in (1, 2, 3, 4, 5)},
}


# W12-R1 is fixed before new inference. No data-dependent fallback.
NEW_SEQS = ("boreas-2020-11-26-13-58", "boreas-2020-12-01-13-26")
NEW_BATCHES = (3, 4, 5)


def validate_split(clips, batches):
    expected = {((seq, g, STRIDE, base), b) for b in batches
                for seq in (NEW_SEQS if b in NEW_BATCHES else DEV_SEQS)
                for g, base in zip(GROUPS, BASES[b])}
    if (len(clips) != len(expected) or
            {(c["key"], c["batch_id"]) for c in clips} != expected or
            any(c["date"] != c["key"][0] for c in clips)):
        raise ValueError(f"Unexpected clip/date/batch identities for {batches}")
    w10.group_clips_by_batch(clips)


def load_report(folder, batches):
    paths = [folder / f"{name}.csv" for name in ("actions", "features", "gains")]
    metrics = {}
    with paths[0].open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] != "ok":
                raise ValueError(f"Failed action in {folder}: {row}")
            metrics[w10.clip_key(row), row["action"]] = dict(
                ate_m=float(row["ate"]), rot_deg=float(row["rpe_rot"]))
    edges = {}
    with (folder / "edges.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = w10.clip_key(row), row["action"]
            idx = int(row["edge"])
            if key not in metrics or idx in edges.setdefault(key, {}):
                raise ValueError(f"Unexpected or duplicate edge: {key}, {idx}")
            edges[key][idx] = float(row["fixed_scale_trans_err"])
    clips = w10.load_inputs(*paths)
    for c in clips:
        c["secondary"] = {}
        for action in ("A", "H", "T", "S-H", "S-T"):
            key = c["key"], action
            if set(edges.get(key, {})) != set(range(11)):
                raise ValueError(f"Expected eleven edges: {key}")
            values = dict(metrics[key], fixed_scale_m=sum(edges[key].values()) / 11)
            if not all(np.isfinite(v) for v in values.values()):
                raise ValueError(f"Invalid secondary metric: {key}")
            c["secondary"][action] = values
    validate_split(clips, batches)
    return clips


def visible(clip):
    """Whitelist inputs, including for held-out dates in offline replay."""
    fields = [f"{name}_{side}" for name in SIGNALS for side in SIDES]
    return {k: clip[k] for k in ("key", "date", "batch_id", *fields)}


def design(batch, columns):
    rows = []
    for clip in batch:
        for side in SIDES:
            values = {"tail": float(side == "T")}
            for name in SIGNALS:
                value = float(clip[f"{name}_{side}"])
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"Bad baseline feature {name} for {clip['key']}")
                values[name] = np.log1p(value)
            rows.append([values[name] for name in columns])
    x = np.asarray(rows)
    return x - x.mean(axis=0)


def fit(train, columns=COLUMNS):
    """Center the ten actions together. No intercept or between-batch comparisons."""
    xs, ys = [], []
    for batch in w10.group_clips_by_batch(train).values():
        xs.append(design(batch, columns))
        y = np.arcsinh(np.array([c[f"gain_{s}"] for c in batch for s in SIDES]) / GAIN_UNIT)
        ys.append(y - y.mean())
    x, y = np.vstack(xs), np.concatenate(ys)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    z = x / scale
    coef = np.linalg.solve(z.T @ z + ALPHA * np.eye(len(columns)), z.T @ y)
    if not np.isfinite(coef).all():
        raise ValueError("Non-finite gain model")
    return dict(columns=list(columns), scale=scale.tolist(), coef=coef.tolist(),
                train_dates=sorted({c["date"] for c in train}), n_train=len(train),
                alpha=ALPHA, gain_unit_m=GAIN_UNIT)


def choose(batch, model, k=K):
    if len(batch) != 5 or not 0 <= k <= 5:
        raise ValueError("Expected five clips and 0..5 calls")
    x = design(batch, model["columns"])
    scores = ((x / model["scale"]) @ model["coef"]).reshape(5, 2)
    order = sorted(range(5), key=lambda i: (-max(scores[i]), batch[i]["key"]))
    selected = {batch[i]["key"]: SIDES[int(np.argmax(scores[i]))] for i in order[:k]}
    return selected, scores


def plan(train, target, out):
    """No target labels are needed. Save the exact choices used later by evaluate()."""
    if {c["key"] for c in train} & {c["key"] for c in target}:
        raise ValueError("Overlapping train and evaluation clips")
    w10.group_clips_by_batch(train + target)
    models = {name: fit(train, columns) for name, columns in VARIANTS.items()}
    atomic_json(out / "models.json", models)
    rows = []
    for items in w10.group_clips_by_batch(target).values():
        batch = [visible(c) for c in sorted(items, key=w10.clip_key)]
        choices = {name: w10.select_actions(batch, name, K)
                   for name in ("fixed_T", "fixed_H", "low_confidence", "geometry_risk")}
        scores = {}
        for name, model in models.items():
            choices[name], scores[name] = choose(batch, model)
        choices["rank_segments_T"] = dict.fromkeys(choices["gain_rank"], "T")
        choices["matched_scale"] = {key: "S-" + side
                                    for key, side in choices["gain_rank"].items()}
        for i, c in enumerate(batch):
            rows.append(dict(seq=c["date"], batch_id=c["batch_id"], group=c["key"][1],
                             stride=c["key"][2], base=c["key"][3],
                             score_H=float(scores["gain_rank"][i, 0]),
                             score_T=float(scores["gain_rank"][i, 1]),
                             **{p: actions.get(c["key"], "A") for p, actions in choices.items()}))
    write_table(out / "choices.csv", rows)
    return rows


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    w10._write_csv(str(path), list(rows[0]), rows)


def evaluate(clips, rows, out):
    """Keep original decisions fixed when dropping the largest oracle gain."""
    lookup = {w10.clip_key(row): row for row in rows}
    if len(lookup) != len(rows) or set(lookup) != {c["key"] for c in clips}:
        raise ValueError("Decision keys differ from evaluation keys")
    policies = ["A", "fixed_T", "fixed_H", "low_confidence", "geometry_risk",
                *VARIANTS, "rank_segments_T", "matched_scale", "oracle_gain"]
    details, totals = [], []
    for (seq, b), items in w10.group_clips_by_batch(clips).items():
        oracle = w10.select_actions(items, "oracle_gain", K)
        for c in items:
            key = c["key"]
            row = lookup[key]
            if row["batch_id"] != b:
                raise ValueError("Decision batch mismatch")
            for p in policies:
                side = {"A": "A", "oracle_gain": oracle.get(key, "A")}.get(p)
                if side is None:
                    side = row[p]
                details.append(dict(seq=seq, batch_id=b, group=key[1], stride=key[2],
                                    base=key[3], policy=p, action=side, rpe_m=c[side],
                                    gain_m=c["A"] - c[side], calls=int(side in SIDES),
                                    **c["secondary"][side]))
    removed = w10.global_max_gain_clip(clips)
    groups = w10.group_clips_by_batch(clips)
    scopes = [("batch", seq, b) for seq, b in groups]
    scopes += [("date", seq, None) for seq in sorted({s for s, _ in groups})]
    scopes += [("all", None, None), ("drop_max", None, None)]
    for scope, seq, b in scopes:
        subset = [r for r in details if (seq is None or seq == r["seq"])
                  and (b is None or b == r["batch_id"])
                  and (scope != "drop_max" or w10.clip_key(r) != removed["key"])]
        for p in policies:
            records = [r for r in subset if r["policy"] == p]
            loss = np.array([r["rpe_m"] for r in records])
            gains = np.array([r["gain_m"] for r in records])
            calls = sum(r["calls"] for r in records)
            if scope == "batch" and calls != (0 if p in ("A", "matched_scale") else K):
                raise ValueError(f"Budget violation for {p}")
            totals.append(dict(scope=scope, seq=seq or "", batch_id=b if b is not None else "",
                               policy=p, n=len(records), calls=calls,
                               mean_m=float(loss.mean()), p90_m=float(np.percentile(loss, 90)),
                               mean_gain_m=float(gains.mean()), helped=int(sum(gains > 0)),
                               harmed=int(sum(gains < 0)),
                               **{field: float(np.mean([r[field] for r in records]))
                                  for field in ("ate_m", "rot_deg", "fixed_scale_m")}))
    write_table(out / "per_clip.csv", details)
    write_table(out / "metrics.csv", totals)
    comparisons = {}
    for p in ("A", "fixed_T", "low_confidence", "geometry_risk", "matched_scale", "oracle_gain"):
        differences = {}
        for scope in ("batch", "date", "all", "drop_max"):
            means = {name: np.array([r["mean_m"] for r in totals
                                     if r["scope"] == scope and r["policy"] == name])
                     for name in ("gain_rank", p)}
            delta = means["gain_rank"] - means[p]
            differences[scope] = (float(delta[0]) if scope in ("all", "drop_max") else
                                  dict(wins=int(sum(delta < 0)), ties=int(sum(delta == 0)),
                                       losses=int(sum(delta > 0))))
        comparisons[p] = differences
    summary = dict(removed=removed, gain_rank_minus_control_m=comparisons,
                   overall=[r for r in totals if r["scope"] == "all"])
    atomic_json(out / "summary.json", summary)
    print(out, {r["policy"]: round(r["mean_m"], 6) for r in summary["overall"]}, flush=True)
    return summary


def historical(out):
    clips = load_report(ROOT / "report" / HISTORY[0], [0])
    clips += load_report(ROOT / "report" / HISTORY[1], [1, 2])
    validate_split(clips, [0, 1, 2])
    rows = []
    for seq in DEV_SEQS:
        train = [c for c in clips if c["date"] != seq]
        target = [visible(c) for c in clips if c["date"] == seq]
        rows.extend(plan(train, target, out / seq))
    for name, batches in (("w9", (0,)), ("w11", (1, 2))):
        evaluate([c for c in clips if c["batch_id"] in batches],
                 [r for r in rows if r["batch_id"] in batches], out / name)
    return clips
