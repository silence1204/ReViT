"""Frozen W20 readouts and retrospective, date-paired mechanism analysis."""
import numpy as np

from scripts import w17_graph as graph
from scripts import w19_bias as bias
from scripts import w20_probe as probe
from scripts.w13_server import check
from scripts.w17_report import long_metrics

SIGNALS = ("mad", "token18", "attention18")
CHANGES = (("cam", "s0"), ("reg", "s0"), ("both", "s0"), ("s3", "s0"),
           ("both", "s3"), ("perm", "s0"), ("cam", "s3"), ("reg", "s3"))


def layers(w):
    """Use physical cameras 1,2,4,5,6,7 as queries, keeping 0 and 3 out."""
    m = w["mass"][:, [1, 2, 4, 5, 6, 7]].mean(1)
    return [dict(layer=layer, **{f"frame{j}_{k}": float(m[i, j, t])
                 for j in (0, 3) for t, k in enumerate(("camera", "register", "patch"))})
            for i, layer in enumerate(probe.LAYERS)]


def risk(left, right, mad):
    """Compare the same six physical frames in adjacent windows. Never use labels."""
    check(left["frame_idxs"][2:] == right["frame_idxs"][:6], "Incorrect physical overlap")
    grams, attention = [], []
    for w, sl in ((left, slice(2, 8)), (right, slice(0, 6))):
        x = w["tokens"][:, sl].astype(float)
        x /= np.maximum(np.linalg.norm(x, axis=2, keepdims=True), 1e-12)
        grams.append(x @ x.transpose(0, 2, 1))
        probs = w["mass"][:, sl, sl, :].astype(float).reshape(len(probe.LAYERS), 6, -1)
        outside = 1.-probs.sum(-1, keepdims=True)
        attention.append(np.concatenate([probs, outside], axis=-1))
    diff = np.abs(grams[0]-grams[1])
    upper = np.triu_indices(6, k=1)
    token = diff[:, upper[0], upper[1]].mean(1)
    tv = .5*np.abs(attention[0]-attention[1]).sum(-1).mean(-1)
    result = dict(mad=mad)
    for i, layer in enumerate(probe.LAYERS):
        result[f"token{layer}"] = float(token[i])
        result[f"attention{layer}"] = float(tv[i])
    return result


def assemble(windows, nodes):
    edges, info, links = graph.fuse(windows, "chain", nodes)
    x = np.array([links[0]["log_scale_i"]]+[r["log_scale_j"] for r in links[:26]])
    signals = [dict(link=i, **risk(windows[i], windows[i+1], links[i]["mad"])) for i in range(26)]
    readout = [dict(window=i, **r) for i, w in enumerate(windows) for r in layers(w)]
    return dict(edges=edges, x=x, vectors=bias.local_vectors(windows),
                extra=np.array(info["extra_components"])), signals, readout


def ranks(values):
    x = np.asarray(values)
    unique, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts)-.5*counts)[inv]


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def score(arrays, gt, nodes, signals):
    """Combine the pre-frozen risk table and the path-based W19 label."""
    m = long_metrics(arrays["edges"], gt, nodes)
    state = bias.factor_vectors(arrays["vectors"], arrays["x"], gt, nodes, "path")
    stats = bias.propagation(state)
    valid = state["valid"]
    jumps = np.abs(np.diff(state["residual"]))
    rows = []
    for i, row in enumerate(signals):
        check(row["link"] == i, "Incorrect link order")
        ok = valid[i] and valid[i+1] and row["mad"] is not None
        rows.append(dict(**row, jump=float(jumps[i]) if ok else None))
    eligible = [r for r in rows if r["jump"] is not None]
    scores = dict(**m, **stats, extra=int(arrays["extra"]), eligible=len(eligible))
    for k in SIGNALS:
        scores["rho_"+k] = spearman([r[k] for r in eligible], [r["jump"] for r in eligible])
    return scores, rows


def factorial(d):
    """Positive main effects indicate a reduction. Positive interaction means synergy."""
    camera = .5*((d["s0"]-d["cam"])+(d["reg"]-d["both"]))
    register = .5*((d["s0"]-d["reg"])+(d["cam"]-d["both"]))
    total = d["s0"]-d["both"]
    check(abs(camera+register-total) < 1e-8, "Factorial allocation failed")
    return dict(camera=float(camera), register=float(register), total=float(total),
                synergy=float(d["cam"]+d["reg"]-d["s0"]-d["both"]))
