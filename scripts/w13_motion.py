"""W13: baseline-only allocation and one-candidate translation updates, without GT."""
import numpy as np

from scripts.w9_action_manifest import ACTION_SPECS

SIDES = ("H", "T")


def context(edges, timestamps, side):
    """Express four displacements in a common frame using frozen baseline rotations."""
    if side not in SIDES:
        raise ValueError(side)
    times = np.asarray(timestamps, dtype=np.int64)
    if times.shape != (12,) or np.any(np.diff(times) <= 0):
        raise ValueError("Expected 12 strictly increasing microsecond timestamps")
    # Normalize duration by the segment median. D measures changes in acceleration.
    dt = np.diff(times).astype(float)
    dt /= np.median(dt)
    speed = np.linalg.norm(edges[:, :3, 3], axis=1) / dt
    start = 0 if side == "H" else 7
    local = edges[start:start + 4]
    duration = dt[start:start + 4]
    step = (duration[:-1] + duration[1:]) / 2
    D = np.diff(np.diff(np.eye(4), axis=0) / step[:, None], axis=0)
    basis = [np.eye(3)]
    for R in local[:-1, :3, :3]:
        basis.append(basis[-1] @ R)
    basis = np.array(basis)
    velocity = (basis @ local[:, :3, 3:4])[:, :, 0] / duration[:, None]
    ids = np.array(ACTION_SPECS[side]["replace_edges"])
    idx = ids - start
    B = D[:, idx]
    residual = D @ velocity
    # Unrestricted two-edge correction: the zero-inference control.
    free = -np.linalg.solve(B.T @ B + np.eye(2), B.T @ residual)
    reduction = -float(np.sum(residual * (B @ free)))
    scale = float(np.median(speed))
    risk = max(0., reduction) / scale**2 if scale > 1e-10 else 0.
    return dict(ids=ids, basis=basis[idx], dt=duration[idx], B=B, residual=residual,
                free=free, risk=risk)


def allocate(baselines, times):
    """Select exactly three clips, one side each, before reading any candidates."""
    if len(baselines) != 5 or baselines.keys() != times.keys():
        raise ValueError("A matching five-clip batch is required")
    ranks, risks = [], {}
    for key, edges in baselines.items():
        risks[key] = {s: context(edges, times[key], s)["risk"] for s in SIDES}
        side = max(SIDES, key=risks[key].get)
        ranks.append((-risks[key][side], key, side))
    return {k: s for _, k, s in sorted(ranks)[:3]}, risks


def smooth(edges, ctx):
    result = edges.copy()
    local = (ctx["basis"].transpose(0, 2, 1) @ ctx["free"][:, :, None])[:, :, 0]
    result[ctx["ids"], :3, 3] += local * ctx["dt"][:, None]
    return result


def fuse(edges, candidate, ctx):
    """Minimize ||residual + alpha B delta||² + ||alpha delta||² on [0,1]."""
    ids = ctx["ids"]
    delta = candidate[ids, :3, 3] - edges[ids, :3, 3]
    shift = (ctx["basis"] @ delta[:, :, None])[:, :, 0] / ctx["dt"][:, None]
    response = ctx["B"] @ shift
    denom = float(np.sum(response**2) + np.sum(shift**2))
    alpha = (float(np.clip(-np.sum(ctx["residual"] * response) / denom, 0., 1.))
             if denom > 0 else 0.)
    if not np.isfinite(alpha):
        raise ValueError("Non-finite fusion weight")
    outputs = {"hard": candidate}
    for name, weight in (("trans", 1.), ("half", .5), ("adaptive", alpha)):
        result = edges.copy()
        result[ids, :3, 3] += weight * delta
        outputs[name] = result
    return outputs, alpha
