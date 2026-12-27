"""Date-held-out linear probes for error versus signed action value."""
import numpy as np

from scripts.w12_policy import SIDES, NEW_SEQS, NEW_BATCHES, BASES
from scripts.w13_server import check, identity
from scripts.w14_inference import FAMILIES, PAID

K_VALUES = (0, 1, 2, 3, 5)
PRIMARY = "gain_joint"
POLICIES = ("uniform_T", "prior", "low_conf", "risk_D", "gain_D", "risk_joint", "risk_order",
            "gain_external", "gain_token", PRIMARY, "joint_skip")
GAIN_UNIT = .01


def design(features, train, test, mode):
    """Scale each feature block to unit training RMS norm. No test statistics."""
    blocks = [np.array([[float(s == "T")] for _, s in train + test])]
    if mode in ("external", "joint"):
        raw = np.stack([features[k][s]["external"] for k, s in train + test])
        std = raw[:len(train)].std(0)
        blocks.append(np.divide(raw, std, out=np.zeros_like(raw), where=std > 1e-8))
    if mode in ("token", "joint"):
        blocks.append(np.stack([features[k][s]["token"] for k, s in train + test]))
    scaled = []
    for block in blocks:
        block = block - block[:len(train)].mean(0)
        scale = np.sqrt(np.mean(np.sum(block[:len(train)]**2, axis=1)))
        scaled.append(block / scale if scale > 1e-10 else np.zeros_like(block))
    x = np.hstack(scaled) / np.sqrt(len(scaled))
    return x[:len(train)], x[len(train):]


def predict(features, train_labels, test_keys):
    """The API takes labels for one training date only. Each side shares model parameters."""
    train_keys = sorted(train_labels)
    test_keys = sorted(test_keys)
    train_dates, test_dates = ({k[0] for k in keys} for keys in (train_keys, test_keys))
    check(len(train_dates) == len(test_dates) == 1 and train_dates.isdisjoint(test_dates),
          "Overlapping or mixed train/test dates")
    return fit_transfer(features, train_labels, test_keys)


def fit_transfer(features, train_labels, test_keys):
    """Pooled training dates, no feature statistics or supervision from evaluation dates."""
    train_keys, test_keys = sorted(train_labels), sorted(test_keys)
    check(train_keys and test_keys and {k[0] for k in train_keys}.isdisjoint(k[0] for k in test_keys),
          "Overlapping or empty transfer split")
    train = [(k, s) for k in train_keys for s in SIDES]
    test = [(k, s) for k in test_keys for s in SIDES]
    y = []
    for k, s in train:
        r = train_labels[k]
        gains = [(r["A"]["rpe"] - r[f + "-" + s]["rpe"]) for f in FAMILIES]
        y.append([*np.arcsinh(np.array(gains) / GAIN_UNIT), np.log1p(r["A"]["risk_" + s])])
    y = np.asarray(y)
    mean = y.mean(0)
    predictions = {}
    for mode in ("external", "token", "joint"):
        x, xt = design(features, train, test, mode)
        dual = np.linalg.solve(x @ x.T + np.eye(len(train)), y - mean)
        pred = (xt @ x.T) @ dual + mean
        check(np.isfinite(pred).all(), "Non-finite probe output")
        predictions[mode] = dict(zip(test, pred))
    # Same training data as the probe. Constant prior independent of test clips.
    prior = min(PAID, key=lambda a: np.mean([r[a]["rpe"] for r in train_labels.values()]))
    return predictions, prior


def rank_batch(batch, features, predictions, prior, policy, k):
    check(len(batch) == 5 and k in K_VALUES and policy in POLICIES, "Bad budget or batch")
    if k == 0:
        return {}
    if policy in ("uniform_T", "prior"):
        order = sorted(batch, key=lambda key: key[3])
        return {order[int((i + .5) * 5 / k)]: "D-T" if policy == "uniform_T" else prior
                for i in range(k)}
    ranked = []
    for key in batch:
        if policy == "low_conf":
            side = min(SIDES, key=lambda s: features[key][s]["external"][0])
            action, score = "D-" + side, -features[key][side]["external"][0]
        else:
            mode = {"gain_external": "external", "gain_token": "token"}.get(policy, "joint")
            pred = predictions[mode]
            if policy in ("risk_joint", "risk_D"):
                # Predict the riskiest side. Keep the same family head for a fair comparison.
                side = max(SIDES, key=lambda s: pred[key, s][-1])
            elif policy == "gain_D":
                side = max(SIDES, key=lambda s: pred[key, s][0])
            else:
                side = max(SIDES, key=lambda s: max(pred[key, s][:-1]))
            row = pred[key, side]
            action = FAMILIES[int(np.argmax(row[:-1]))] + "-" + side
            score = row[-1] if policy.startswith("risk_") else max(row[:-1])
            if policy in ("risk_D", "gain_D"):
                action = "D-" + side
                score = row[-1] if policy == "risk_D" else row[0]
        if policy != "joint_skip" or score > 0:
            ranked.append((-float(score), key, action))
    return {key: a for _, key, a in sorted(ranked)[:k]}


def cross_fit(features, labels):
    check(set(features) == set(labels), "Label and input keys differ")
    decisions, scores = {}, []
    for date in NEW_SEQS:
        train = {k: labels[k] for k in labels if k[0] != date}
        test = sorted(k for k in features if k[0] == date)
        check(len(train) == len(test) == 15, "Each date must have 15 clips")
        pred, prior = predict(features, train, test)
        for b in NEW_BATCHES:
            batch = [k for k in test if k[3] in BASES[b]]
            for key in batch:
                for side in SIDES:
                    for mode, table in pred.items():
                        values = table[key, side]
                        scores.append(dict(**identity(key, b), train_date=next(iter(train))[0],
                                           mode=mode, side=side, prior=prior,
                                           D=values[0], R=values[1], DR=values[2], risk=values[-1]))
            for policy in POLICIES:
                for k in K_VALUES:
                    chosen = rank_batch(batch, features, pred, prior, policy, k)
                    check(len(chosen) <= k and (policy == "joint_skip" or len(chosen) == k),
                          "Probe budget mismatch")
                    decisions.setdefault((policy, k), {}).update({i: chosen.get(i, "A") for i in batch})
    return decisions, scores
