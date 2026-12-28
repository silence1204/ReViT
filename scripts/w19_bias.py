"""W19 offline diagnostics. GT-assisted interventions never serve as deployment metrics."""
import numpy as np

from geometry.pose import relative_pose
from scripts import w17_graph as graph
from scripts.w13_server import check
from scripts.w17_report import long_metrics, translation_targets


def local_vectors(windows):
    """Reorder by physical time first, then express each edge in its source camera."""
    tracks = np.stack([w["T_wc"][np.argsort(w["frame_idxs"])] for w in windows])
    return relative_pose(tracks[:, :-1], tracks[:, 1:])[:, :, :3, 3]


def factor(windows, x, gt, nodes, norm):
    """Split fitted log scales into local GT calibration and centered residuals."""
    return dict(windows=windows, **factor_vectors(local_vectors(windows), x, gt, nodes, norm))


def factor_vectors(v, x, gt, nodes, norm):
    """Equivalent scoring path for pre-frozen local translations."""
    check(norm in ("path", "rms"), "Unknown normalization")
    check(v.shape == (27, 7, 3), "Expected 27 windows of seven camera-relative edges")
    t = translation_targets(gt, nodes)
    target = np.stack([t[i:i+7] for i in range(0, 54, 2)])
    p, g = (np.linalg.norm(z, axis=2) for z in (v, target))
    valid = g.sum(1) >= 1.
    check(np.any(valid) and np.all(p[valid].sum(1) > 1e-9), "Degenerate local calibration")
    order = 1 if norm == "path" else 2
    q = np.log(np.linalg.norm(g[valid], ord=order, axis=1) /
               np.linalg.norm(p[valid], ord=order, axis=1))
    x = np.asarray(x, dtype=float)
    offset = float(np.median(x[valid]-q))
    base = x-offset
    base[valid] = q
    # Low-motion windows keep their original factor (up to the common gauge).
    residual = x-offset-base
    check(np.isfinite(residual).all(), "Invalid scale residual")
    return dict(nodes=nodes, base=base, residual=residual,
                valid=valid, v=v*np.exp(base[:, None, None]), target=target)


def render(local, donor):
    x = local["base"]
    if donor is not None:
        check(np.array_equal(local["valid"], donor["valid"]) and
              np.array_equal(local["nodes"], donor["nodes"]), "Mismatched swap")
        x = x+donor["residual"]
    return graph.fuse_at_scales(local["windows"], local["nodes"], x)


def swap(a, b, gt):
    """Two-factor symmetric allocation. Positive numbers denote an improvement."""
    def error(local, donor):
        return long_metrics(render(local, donor), gt, nodes=local["nodes"])["rpe"]

    aa, ab = error(a, a), error(a, b)
    ba, bb = error(b, a), error(b, b)
    geometry = .5*((aa-ba)+(ab-bb))
    scale = .5*((aa-ab)+(ba-bb))
    check(abs(aa-bb-geometry-scale) < 1e-8, "Factor allocation did not close")
    return dict(e00=aa, e03=ab, e30=ba, e33=bb, neutral0=error(a, None), neutral3=error(b, None),
                total=aa-bb, geometry=geometry, scale=scale, interaction=(aa-ba)-(ab-bb))


def propagation(state):
    """Valid endpoints only. Larger lags can span an intervening low-motion region."""
    r, valid = state["residual"], state["valid"]
    delta = np.diff(r)[valid[1:] & valid[:-1]]
    check(len(delta) > 0, "No eligible neighboring windows")
    local = np.linalg.norm(state["v"]-state["target"], axis=2)
    stats = dict(valid_windows=int(valid.sum()), valid_links=len(delta),
                 local=float(local[valid].mean()), signed=float(np.median(delta)),
                 log_span=float(np.ptp(r[valid])), max_jump=float(np.abs(delta).max()))
    for h in (1, 4, 12, 26):
        d = (r[h:]-r[:-h])[valid[h:] & valid[:-h]]
        stats[f"count{h}"] = len(d)
        stats[f"lag{h}"] = float(np.mean(np.abs(d))) if len(d) else None
    return stats


def distance_profile(states):
    """Pair estimates from different reference slots on the very same window/edge."""
    check(len(states) == 8, "Need all eight positions")
    for k, state in enumerate(states):
        check(all(w["frame_idxs"][0] == sorted(w["frame_idxs"])[k] for w in state["windows"]),
              "Wrong reference position")
    T = states[0]["target"]
    g = np.linalg.norm(T, axis=2)
    V = np.stack([s["v"] for s in states])
    p = np.linalg.norm(V, axis=3)
    dot = np.sum(V*T[None], axis=3)
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(V, T[None]), axis=3), dot))
    angle[p <= 1e-9] = 180.
    rows = []
    for i, e in zip(*np.where((g >= .5) & states[0]["valid"][:, None])):
        distance = np.abs(np.arange(8)-(e+.5))
        row = dict(window=int(i), edge=int(e), physical_edge=int(2*i+e), meters=float(g[i, e]))
        for name, mask in (("near", distance <= 1.5), ("far", distance >= 3.5)):
            row[name+"_count"] = int(sum(mask))
            row[name+"_angle"] = float(angle[mask, i, e].mean())
            row[name+"_length"] = float(np.abs(p[mask, i, e]-g[i, e]).mean())
        rows.append(row)
    check(rows, "No moving edges for W18 matching")
    return rows


def calibrate(tracks):
    """Fit signed per-link offsets from W17, with each date contributing once."""
    model = {}
    for name in ("s0", "s3"):
        sub = [r for r in tracks if r["method"] == name]
        check(len(sub) == len({r["seq"] for r in sub}) == 6, "Incomplete calibration dates")
        model[name] = float(np.median([r["signed"] for r in sub]))
    return model


def adjust(windows, x, nodes, drift):
    """Use one frozen source coefficient without target labels."""
    return graph.fuse_at_scales(windows, nodes, x-drift*np.arange(len(x)))
