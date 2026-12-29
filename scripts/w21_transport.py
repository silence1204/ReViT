"""Prediction-only W21 scale transport on W20 chronological camera-relative vectors."""
import numpy as np

from scripts.w13_server import check

# Each variant selects one scale rule and one exponent for translation fusion.
METHODS = dict(chain=("chain", 0), path=("path", 0), near=("near", 1),
               agree=("agree", 0), scale=("full", 0), fuse=("chain", 1),
               reverse=("reverse", -1), full=("full", 1))
PAIRS = (("s0", "perm"), ("s3", "both"))
SLOTS = dict(s0=0, perm=0, s3=3, both=3)


def variants(mode):
    return tuple(METHODS) if mode == "s3" else ("chain", "full")


def variance(slot):
    """Squared distance of a step midpoint from the reference in units of window stride."""
    return 1.+((np.arange(7)+.5-slot)/2.)**2


def link(left, right, slot, original):
    """Five shared physical steps, each in its own source camera in both predictions."""
    a, b = (np.linalg.norm(t, axis=1) for t in (left, right))
    proximity = 2./(variance(slot)[2:]+variance(slot)[:5])
    dot = np.sum(left*right, axis=1)
    valid = (dot > 0) & (a > 0) & (b > 0)
    aligned = int(valid.sum())
    w = np.zeros(5)
    if aligned >= 3:
        # Compare e to each other aligned f via (a_e b_f)/(b_e a_f).
        # sech(log ratio) is symmetric, bounded, and independent of both gauges.
        y = np.log(a[valid])-np.log(b[valid])
        rel = np.exp(-np.abs(y[:, None]-y[None, :]))
        similarity = 2.*rel/(1.+rel**2)
        others = similarity[~np.eye(aligned, dtype=bool)].reshape(aligned, -1)
        cos = np.minimum(1., dot[valid]/(a[valid]*b[valid]))
        w[valid] = (cos*np.median(others, axis=1))**2

    def ratio(weights):
        l, r = weights @ a, weights @ b
        return float(np.log(l)-np.log(r)) if min(l, r) > 0 else float(original)

    return dict(chain=float(original), path=ratio(np.ones(5)), near=ratio(proximity),
                agree=ratio(w), full=ratio(w*proximity), reverse=ratio(w/proximity),
                aligned=aligned, fallback=int(not np.any(w)), support=float(w.sum()))


def fuse(v, x, edges, slot, power):
    """Keep W20 rotations. Average only translations referring to the same physical edge."""
    n = len(x)
    check(v.shape == (n, 7, 3) and edges.shape == (2*n+5, 4, 4), "Wrong fusion topology")
    steps = np.arange(n)[:, None]*2+np.arange(7)
    weights = variance(slot)**(-power)
    total = np.zeros((len(edges), 3))
    mass = np.zeros(len(edges))
    np.add.at(total, steps, v*np.exp(x[:, None, None])*weights[None, :, None])
    np.add.at(mass, steps, np.broadcast_to(weights, steps.shape))
    out = edges.copy()
    out[:, :3, 3] = total/mass[:, None]
    check(np.isfinite(out).all(), "Invalid W21 fusion")
    return out


def predict(rec, slot):
    """Run all ablations on exactly the same predictions, without consulting GT or other modes."""
    v, x, edges = (rec[k] for k in ("vectors", "x", "edges"))
    check(slot in (0, 3) and int(rec["extra"]) == 0 and v.shape == (len(x), 7, 3)
          and x.ndim == 1 and edges.shape == (2*len(x)+5, 4, 4)
          and all(np.isfinite(t).all() for t in (v, x, edges)), "Invalid W20 track")
    check(np.allclose(fuse(v, x, edges, slot, 0), edges, atol=1e-7, rtol=1e-7),
          "W20 translation replay mismatch")
    rows = [dict(link=i, **link(v[i, 2:], v[i+1, :5], slot, inc))
            for i, inc in enumerate(np.diff(x))]
    result = {}
    for name, (key, power) in METHODS.items():
        logs = x if key == "chain" else x[0]+np.cumsum([0.]+[r[key] for r in rows])
        result[name] = logs, edges if name == "chain" else fuse(v, logs, edges, slot, power)
    return result, rows


def log_path(v):
    lengths = np.linalg.norm(v, axis=2).sum(1)
    check(np.all(lengths > 0), "Zero length window in order analysis")
    return np.log(lengths)


def exchange(v, edges, donor_v, donor_x, slot, power):
    """Diagnostic only. Take the donor's scaled path while retaining local shapes and rotations."""
    return fuse(v, donor_x+log_path(donor_v)-log_path(v), edges, slot, power)
