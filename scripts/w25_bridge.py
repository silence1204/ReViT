"""One two-sided scale measurement across a predicted run of weak motion."""
import numpy as np

from scripts import w21_transport as motion
from scripts import w22_depth as depth
from scripts.w13_server import check

HISTORY = ("chain", "full", "gate", "hard_chain", "hard", "peak")
NEW = ("forward", "reverse", "paired_depth", "shared", "bridge")
METHODS = HISTORY + NEW


def select(mask, *, size=26):
    """Up to one event per track. Both sides must have a motion link."""
    mask = np.asarray(mask)
    check(mask.shape == (size,) and np.isin(mask, [0, 1]).all(), "Invalid hard switches")
    changes = np.diff(np.r_[0, mask, 0].astype(int))
    runs = [(int(a), int(b)) for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
            if a > 0 and b < size and b - a >= 2]
    return min(runs, key=lambda ab: (ab[0] - ab[1], ab[0]), default=None)


def indices(a, b):
    """First four of window a and last four of b, all in the 60-frame local timeline."""
    check(0 < a < b < 26 and b - a >= 2, "Invalid bridge interval")
    return list(range(2 * a, 2 * a + 4)) + list(range(2 * b + 4, 2 * b + 8))


def depth_ratio(anchor, query, part):
    """Anchor minus query log-depth on identical images and pixels, W22 reliability rule."""
    valid = depth.reliable(anchor)[part] & depth.reliable(query)[part]
    values = [np.median(np.log(x[m].astype(float)) - np.log(y[m].astype(float)))
              for x, y, m in zip(anchor["depth"][part], query["depth"][part], valid)
              if m.sum() >= depth.MIN_PIXELS]
    return float(np.median(values)) if len(values) >= 3 else None


def measure(left, right, query, reverse):
    """Estimate x_b - x_a twice. Neither estimator uses the step over the skipped frames."""
    if reverse:
        query = {k: v[::-1] for k, v in query.items()}

    def length(w, part):
        centers = w["T_wc"][part, :3, 3].astype(float)
        return float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum())

    first, last = slice(0, 4), slice(4, 8)
    l, ql = length(left, first), length(query, first)
    r, qr = length(right, last), length(query, last)
    y = None
    if min(l, ql, r, qr) > 1e-9:
        y = float(np.log(l) - np.log(ql) - np.log(r) + np.log(qr))
    dl, dr = depth_ratio(left, query, first), depth_ratio(right, query, last)
    return y, None if dl is None or dr is None else dl - dr


def offsets(original, forward, reverse):
    """Keep a missing measurement distinct from a measured zero correction."""
    def delta(*values):
        if None in values:
            return None
        check(np.isfinite(values).all(), "Nonfinite bridge estimate")
        return float(np.mean(values) - original)

    return dict(forward=delta(forward[0]), reverse=delta(reverse[0]),
                paired_depth=delta(forward[1], reverse[1]), bridge=delta(forward[0], reverse[0]))


def pool(rows):
    """Offline control only. Can the typical correction from other clips explain the gain?"""
    for row in rows:
        peers = [r["bridge"] for r in rows if r is not row and r["mode"] == row["mode"]
                 and r["bridge"] is not None]
        row["shared"] = float(np.median(peers)) if peers and row["bridge"] is not None else None


def render(track, a, b, correction):
    """Minimum squared change of the link increments subject to one relative scale constraint."""
    x, edges = track["hard_x"], track["hard_edges"]
    if correction is None or correction == 0.:
        return x, edges
    indices(a, b)
    check(b < len(x) and np.isfinite(correction), "Invalid log-scale adjustment")
    adjusted = x + correction * np.clip((np.arange(len(x)) - a) / (b - a), 0., 1.)
    return adjusted, motion.fuse(track["vectors"], adjusted, edges, 3, 1)
