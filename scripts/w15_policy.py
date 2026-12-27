"""W15: transfer a W14 predictor without adapting to the new dates."""
import csv
import json
from collections import Counter

import numpy as np

from infer.cache import file_sha256
from scripts import w9_local_actions as w9
from scripts import w12_policy as w12
from scripts import w14_inference as inf
from scripts import w14_probe as probe
from scripts.w13_server import check, identity

SOURCE = "860bba7eb076349f8fd4f34106559f81d8157c65"
DATES = ("boreas-2021-01-19-15-08", "boreas-2021-03-23-12-43",
         "boreas-2021-05-13-16-11", "boreas-2021-07-27-14-43",
         "boreas-2021-09-07-09-35", "boreas-2021-11-16-14-10")
PRIMARY = "gain_token"
K = 3
REPLAY = {"A": .326606, "gain_joint": .325832, PRIMARY: .317967}
REORDER = {"reorder_H": ("R-H", "C", "O-T"), "reorder_T": ("O-H", "C", "R-T"),
           "reorder_both": ("R-H", "C", "R-T")}
CONTROLS = ("gain_joint", "gain_external", "uniform_T", "low_conf", "prior")
POLICIES = (PRIMARY, *CONTROLS, "token_risk_order", "uniform_RT", "uniform_token",
            "selected_RT", *REORDER)


def training_data(folder):
    """Check both the inputs and the original out-of-fold results against the returned report."""
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    check(meta["commit"] == SOURCE and meta["protocol"] == "W14" and not meta["preflight_only"],
          "Expected the completed W14 experiment")
    files = ("baseline_features.npz", "feature_keys.json", "labels.csv", "run.json")
    hashes = {name: file_sha256(folder / name) for name in files}
    check(hashes[files[0]] == meta["features_sha256"], "W14 feature digest mismatch")
    keys = [tuple(k) for k in json.loads((folder / files[1]).read_text(encoding="utf-8"))]
    expected = {(seq, g, 20, base): b for seq in w12.NEW_SEQS for b in w12.NEW_BATCHES
                for g, base in zip(w12.GROUPS, w12.BASES[b])}
    check(keys == sorted(expected), "Incorrect W14 key order or missing training clip")
    features, labels = {}, {key: {} for key in keys}
    with np.load(folder / files[0], allow_pickle=False) as z:
        for i, key in enumerate(keys):
            features[key] = {}
            for s in w12.SIDES:
                fields = {f: z[f"clip{i}_{s}_{f}"] for f in ("external", "token")}
                check(fields["external"].shape == (4,) and fields["token"].ndim == 1 and
                      all(a.size and np.isfinite(a).all() for a in fields.values()), "Bad W14 feature")
                features[key][s] = fields
    with (folder / files[2]).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key, act = w12.w10.clip_key(row), row["action"]
            check(key in expected and int(row["batch_id"]) == expected[key] and act not in labels[key],
                  "Unexpected or duplicate W14 label")
            values = {f: float(row[f]) for f in ("rpe", "risk_H", "risk_T")}
            check(all(np.isfinite(v) and v >= 0 for v in values.values()), "Bad W14 label")
            labels[key][act] = values
    check(all(set(t) == {"A", *inf.PAID, *inf.FREE} for t in labels.values()), "Incomplete W14 labels")
    decisions, _ = probe.cross_fit(features, labels)
    replay = {}
    for name, ref in REPLAY.items():
        plan = dict.fromkeys(keys, "A") if name == "A" else decisions[name, K]
        replay[name] = float(np.mean([labels[k][plan[k]]["rpe"] for k in keys]))
        check(abs(replay[name] - ref) <= 5.1e-7, f"W14 replay mismatch: {name}={replay[name]}")
    audit = audit_token(decisions[PRIMARY, K], labels, expected)
    return features, labels, dict(hashes=hashes, replay=replay, source=meta, token_audit=audit)


def audit_token(plan, labels, ids):
    """Retrospective W14 only. Reconstruct the exploratory method's missing date breakdown."""
    rows = []
    for date in (*w12.NEW_SEQS, "all"):
        keys = [k for k in labels if k[0] == date or date == "all"]
        diff = [labels[k][plan[k]]["rpe"] - labels[k]["A"]["rpe"] for k in keys]
        shuffled = []
        for seq, b in sorted({(k[0], ids[k]) for k in keys}):
            batch = [k for k in keys if k[0] == seq and ids[k] == b]
            shuffled.extend(assignment_means(batch, plan, labels).values())
        rows.append(dict(date=date, delta=float(np.mean(diff)),
                         drop_best=float(np.mean(np.delete(diff, np.argmin(diff)))),
                         uniform_RT=float(np.mean([labels[k]["R-T" if k[1] in (0, 8, 16)
                                                            else "A"]["rpe"] for k in keys])),
                         shuffle=float(np.mean(shuffled)),
                         token=float(np.mean([labels[k][plan[k]]["rpe"] for k in keys]))))
    return rows


def batches():
    clips = [dict(key=(seq, g, 20, 1000 + 1500*b + 300*i), date=seq, batch_id=b)
             for seq in DATES for b in (0, 1) for i, g in enumerate(w12.GROUPS)]
    return w12.w10.group_clips_by_batch(clips)


def plan_actions(train, labels, target, groups):
    """Inputs exclude new action outputs and all new evaluation labels."""
    ids = {c["key"]: b for (_, b), batch in groups.items() for c in batch}
    check(set(train) == set(labels) and set(ids) == set(target), "Training or target keys differ")
    features = {**train, **target}
    predictions, prior = probe.fit_transfer(features, labels, target)
    scores, choices, rows = [], {}, []
    for key in sorted(target):
        for side in w12.SIDES:
            for mode, pred in predictions.items():
                d, r, dr, risk = pred[key, side]
                scores.append(dict(**identity(key, ids[key]), side=side, mode=mode, prior=prior,
                                   D=d, R=r, DR=dr, risk=risk))
    for clips in groups.values():
        batch = sorted(c["key"] for c in clips)
        every = probe.rank_batch(batch, features, predictions, prior, PRIMARY, 5)
        for k in probe.K_VALUES:
            picks = {p: probe.rank_batch(batch, features, predictions, prior, p, k)
                     for p in (PRIMARY, *CONTROLS)}
            # Keep the token policy's per-clip action fixed and change only its ranking.
            picks["token_risk_order"] = probe.rank_batch(
                batch, features, {"joint": predictions["token"]}, prior, "risk_order", k)
            picks["uniform_RT"] = dict.fromkeys(picks["uniform_T"], "R-T")
            picks["uniform_token"] = {i: every[i] for i in picks["uniform_T"]}
            picks["selected_RT"] = dict.fromkeys(picks[PRIMARY], "R-T")
            picks.update({n: dict.fromkeys(batch, n) for n in REORDER})
            check(set(picks) == set(POLICIES), "Missing control")
            for policy, selected in picks.items():
                if policy not in REORDER:
                    check(len(selected) == k and set(selected.values()) <= set(inf.PAID),
                          "Wrong batch budget or invalid action")
                for key in batch:
                    action = selected.get(key, "A")
                    choices.setdefault((policy, k), {})[key] = action
                    rows.append(dict(**identity(key, ids[key]), budget=k, policy=policy, action=action))
    return choices, rows, scores


def assignment_means(batch, selected, labels):
    """Expected RPE per clip under a uniform shuffle, including the no-call slots."""
    counts = Counter(selected[key] for key in batch)
    return {key: sum(n * labels[key][act]["rpe"] for act, n in counts.items()) / len(batch)
            for key in batch}


def reassemble(key, windows, name):
    """Three calls only. Recompute B2 using each chosen ordering for the entire outer window."""
    selected = {i: windows[n] for i, n in zip((0, 2, 4), REORDER[name])}
    return np.asarray(w9.build_b2_edges(selected, key[3], key[2])[0])
