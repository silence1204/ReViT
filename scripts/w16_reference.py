"""Three-window, training-free reference order and scale controls. No GT inputs."""
from itertools import combinations

import numpy as np

from geometry.window_scale import sync_window_scale
from scripts import w9_local_actions as w9
from scripts.w13_server import check

ORDERS = {
    "A": ("O-H", "C", "O-T"),
    "H": ("R-H", "C", "O-T"),
    "T": ("O-H", "C", "R-T"),
    "both": ("R-H", "C", "R-T"),
    "center": ("M-H", "C", "M-T"),
    "mirror": ("I-H", "C", "I-T"),
    "placebo": ("P-H", "C", "P-T"),
}
OLD_NAMES = ("O-H", "C", "O-T", "R-H", "R-T")
PRIMARY = "both_pair"


def orders(base):
    """Move the designated reference into slot 0. P reverses slots 1..7 only."""
    out = {n: [base + 20*(o+i) for i in range(8)] for n, o in zip(ORDERS["A"], (0, 2, 4))}
    for side, positions in (("H", (1, 3, 6)), ("T", (6, 4, 1))):
        f = out["O-" + side]
        for family, pos in zip(("R", "M", "I"), positions):
            out[family + "-" + side] = [f[pos]] + f[:pos] + f[pos+1:]
        out["P-" + side] = [f[0]] + f[:0:-1]
    return out


def overlap_ratio(src, center, kind):
    """Pairwise distance ratios in six common frames. Cap leverage from long chords."""
    ratio, n, _ = overlap_evidence(src, center, kind, 6)
    return ratio, n


def overlap_evidence(src, center, kind, expected):
    """Return ratio, valid support and median absolute log deviation for pair fusion."""
    check(kind in ("adj", "pair"), "Unknown scale estimator")
    ia, ib = (w9.frame_map(w["frame_idxs"]) for w in (src, center))
    shared = sorted(set(ia) & set(ib))
    check(len(shared) == expected, f"Expected {expected} common frames")
    pairs = (list(combinations(shared, 2)) if kind == "pair" else list(zip(shared, shared[1:])))
    lengths = []
    for w, local in ((src, ia), (center, ib)):
        p = w["T_wc"][:, :3, 3]
        lengths.append(np.linalg.norm([p[local[i]] - p[local[j]] for i, j in pairs], axis=1))
    a, b = lengths
    valid = (a > 1e-6) & (b > 1e-6)
    n = int(valid.sum())
    if n < 2:
        return None, n, None
    a, b = a[valid], b[valid]
    if kind == "adj":
        return float(np.median(b/a)), n, None
    weights = np.sqrt(np.minimum(a/np.median(a), 1.) * np.minimum(b/np.median(b), 1.))
    log_ratio = np.log(b) - np.log(a)
    order = np.argsort(log_ratio)
    cdf = np.cumsum(weights[order])
    # Average the two middle log ratios at an exact half-weight tie.
    lo, hi = (np.searchsorted(cdf, .5 * cdf[-1], side=s) for s in ("left", "right"))
    estimate = .5*(log_ratio[order[lo]] + log_ratio[order[hi]])
    return float(np.exp(estimate)), n, float(np.median(np.abs(log_ratio - estimate)))


def fuse(windows, name, kind, base):
    """All branches use only their three designated predictions, even on fallback."""
    check(kind in ("legacy", "adj", "pair"), "Unknown scale mode")
    selected = {o: windows[n] for o, n in zip((0, 2, 4), ORDERS[name])}
    legacy = sync_window_scale([dict(offset=o, **w) for o, w in selected.items()], ref_offset=2)
    synced = dict(legacy["T_wc_scaled"])
    info = {}
    for side, o in (("H", 0), ("T", 4)):
        s, count = legacy["scale"][o], legacy["n_valid_ratios"][o]
        fallback = not legacy["scale_valid"][o]
        if kind != "legacy":
            ratio, count = overlap_ratio(selected[o], selected[2], kind)
            fallback = ratio is None
            if not fallback:
                s = ratio
                synced[o] = selected[o]["T_wc"].copy()
                synced[o][:, :3, 3] *= s
        info["scale_" + side] = float(s)
        info["support_" + side] = count
        info["fallback_" + side] = bool(fallback)
    edges = np.asarray(w9.fuse_synced(selected, base, 20, synced))
    check(np.isfinite(edges).all(), f"Invalid edges for {name}/{kind}")
    return edges, info


def methods(replay):
    for name in ORDERS:
        if replay and not set(ORDERS[name]).issubset(OLD_NAMES):
            continue
        yield name, name, "legacy"
        yield name + "_pair", name, "pair"
        if name in ("A", "both"):
            yield name + "_adj", name, "adj"
