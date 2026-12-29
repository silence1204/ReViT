"""W17 reference controls and prediction-only log-scale synchronization."""
import numpy as np

from geometry.pose import relative_pose
from scripts import w9_local_actions as w9
from scripts import w16_reference as ref
from scripts.w13_server import check

NODES = tuple(range(1000, 2181, 20))
BASES = NODES[:-11:6]
ORDERS = {k: ref.ORDERS[k] for k in ("A", "both", "center")}
ORDERS["mid"] = ("M-H", "M-C", "M3-T")
LONG = ("A_chain", "A_graph", "both_chain", "both_graph", "center_chain",
        "center_ls", "center_graph", "mid_chain", "mid_graph")
PRIMARY = "center_graph"
SHORT = ("A", "A_pair", "both", "both_pair", "center", "center_pair")
DELTA = .10


def orders(base):
    src = ref.orders(base)
    for key, original in (("M-C", "C"), ("M3-T", "O-T")):
        f = src[original]
        src[key] = [f[3]] + f[:3] + f[4:]
    return {k: src[k] for names in ORDERS.values() for k in names}


def links(windows):
    """For i<j, s_i*d_i = s_j*d_j implies x_j - x_i = log(d_i/d_j)."""
    rows = []
    for step in (1, 2):
        for i in range(len(windows)-step):
            j = i+step
            r, count, mad = ref.overlap_evidence(windows[j], windows[i], "pair", 8-2*step)
            y = None if r is None else float(np.log(r))
            rows.append(dict(i=i, j=j, log_ratio=y, count=count, mad=mad))
    return rows


def solve(n, rows, mode):
    """Fix the earliest log-scale to zero in each connected component."""
    check(mode in ("chain", "ls", "graph", "spread", "huber"), "Unknown synchronization method")
    active = [r for r in rows if r["log_ratio"] is not None and
              (mode != "chain" or r["j"]-r["i"] == 1)]
    labels = np.arange(n)
    A = np.zeros((len(active), n))
    for k, r in enumerate(active):
        i, j = r["i"], r["j"]
        A[k, i], A[k, j] = -1., 1.
        labels[labels == labels[j]] = labels[i]
    anchors = np.unique(labels, return_index=True)[1]
    unknown = np.delete(np.arange(n), anchors)
    x = np.zeros(n)
    if not len(unknown):
        return x, n-1
    M = A[:, unknown]
    y = np.array([r["log_ratio"] for r in active])
    w = np.ones(len(y))
    if mode in ("graph", "spread"):
        # Discount ambiguous overlap geometry. Pair samples are correlated.
        w = np.array([1./(1.+(r["mad"]/DELTA)**2) for r in active])
    weights = w
    for _ in range(7 if mode in ("graph", "huber") else 1):
        root = np.sqrt(weights)
        fit, _, rank, _ = np.linalg.lstsq(root[:, None]*M, root*y, rcond=None)
        check(rank == len(unknown) and np.isfinite(fit).all(), "Ill-conditioned scale constraints")
        weights = w*DELTA/np.maximum(np.abs(M@fit-y), DELTA)
    x[unknown] = fit
    return x, len(anchors)-1


def fuse(windows, mode, nodes=NODES):
    """Scale translations in each local gauge and fuse by physical edge, across block boundaries."""
    check(len(windows) >= 2 and len(nodes) == 2*len(windows)+6, "Invalid eight-frame window schedule")
    for t, w in enumerate(windows):
        check(sorted(w["frame_idxs"]) == list(nodes[2*t:2*t+8]), "Invalid physical frame mapping")
    rows = links(windows)
    x, extra = solve(len(windows), rows, mode)
    ratios = {(r["i"], r["j"]): r["log_ratio"] for r in rows if r["log_ratio"] is not None}
    cycles = [abs(ratios[i, i+1]+ratios[i+1, i+2]-ratios[i, i+2])
              for i in range(len(windows)-2)
              if all(k in ratios for k in ((i, i+1), (i+1, i+2), (i, i+2)))]
    edges = fuse_at_scales(windows, nodes, x)
    for r in rows:
        r.update(log_scale_i=x[r["i"]], log_scale_j=x[r["j"]],
                 used=int(r["log_ratio"] is not None and (mode != "chain" or r["j"] == r["i"]+1)))
    info = dict(extra_components=int(extra), log_span=float(np.ptp(x)), cycles=len(cycles),
                cycle_mae=float(np.mean(cycles)) if cycles else None)
    return edges, info, rows


def fuse_at_scales(windows, nodes, x):
    """Fuse the same physical edges with prescribed window log scales."""
    check(len(windows) == len(x) and len(nodes) == 2*len(x)+6 and np.isfinite(x).all(),
          "Bad scale vector or topology")
    candidates = [[] for _ in nodes[1:]]
    for t, w in enumerate(windows):
        local = w9.frame_map(w["frame_idxs"])
        T = np.array(w["T_wc"], dtype=float, copy=True)
        T[:, :3, 3] *= np.exp(x[t])
        for k in range(2*t, 2*t+7):
            z = relative_pose(T[local[nodes[k]]], T[local[nodes[k+1]]])
            candidates[k].append(dict(offset=2*t, _Z=z))
    edges = np.stack([w9.w5.select_pose(c, "B2_equal") for c in candidates])
    check(np.isfinite(edges).all(), "Invalid fused edges")
    return edges
