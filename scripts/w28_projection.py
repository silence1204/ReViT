"""W28 signed scale bounds and offline, time-disjoint challenge construction."""
import numpy as np

from scripts import w23_pairs as p
from scripts import w25_bridge as bridge
from scripts import w26_transfer as t
from scripts import w27_calibration as cal
from scripts.w13_server import check

BASE = ("full", "gate", "hard_chain", "hard", "forward", "one_depth", "dev_gt")
NEW = ("centered", "guarded", "project_gt", "unsigned", "always", "projected")
METHODS = BASE + NEW


def decide(hard_x, full_x, event):
    """Use only increments inside the predicted run. Both x arrays are in arbitrary log gauges."""
    a, b = event["a"], event["b"]
    q = event["forward"]
    if a is None:
        check(b is None and q is None, "Missing W28 span")
        return dict(shared_frames=None, delta=None, **{m: None for m in NEW})
    bridge.indices(a, b)
    shared = max(0, 8 - 2 * (b - a))
    delta = float((full_x[b] - full_x[a]) - (hard_x[b] - hard_x[a]))
    check(np.isfinite(delta) and (q is None or np.isfinite(q)), "Invalid W28 observation")
    amounts = cal.offsets(event, q)
    centered = amounts["centered"]

    def bound(value, always=False, unsigned=False):
        if value is None or (not shared and not always):
            return value
        lo, hi = (-abs(delta), abs(delta)) if unsigned else sorted((0., delta))
        return float(np.clip(value, lo, hi))

    return dict(shared_frames=shared, delta=delta, centered=centered, guarded=amounts["guarded"],
                project_gt=bound(t.DEV_GT), unsigned=bound(centered, unsigned=True),
                always=bound(centered, always=True), projected=bound(centered))


def select(times, xyz, excluded, centers):
    """W26 motion criteria. Prioritize slow controls, and retain unpaired dates."""
    times = np.asarray(times, dtype=np.int64)
    check(xyz.shape == (len(times), 3), "Invalid W28 timeline")
    dt = np.diff(times)
    limit = 3. * np.median(dt[dt > 0]) if np.any(dt > 0) else 0.
    bad = np.r_[0, np.cumsum((dt <= 0) | (dt > limit))]
    stops, slow = [], []
    audit = dict(excluded=0, bad=0)
    for start in range(0, len(times) - (p.SIZE - 1) * p.STRIDE, p.STRIDE):
        ids = p.nodes(start)
        if any(start <= end and ids[-1] >= begin for begin, end in excluded):
            audit["excluded"] += 1
            continue
        pos = xyz[list(ids)]
        if bad[ids[-1]] != bad[start] or not np.isfinite(pos).all():
            audit["bad"] += 1
            continue
        steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        dist = np.convolve(steps, np.ones(7), "valid")[::2]
        low = np.flatnonzero(dist < 1.)
        row = dict(start=start, meters=float(steps.sum()), min7=float(dist.min()))
        if len(low):
            i, j = int(low[0]), int(low[-1])
            if (len(low) != j - i + 1 or i < 5 or j > 21
                    or min(steps[:2*i].sum(), steps[2*j+7:].sum()) < 20.):
                continue
            xy = t.center(pos, i - 1, j + 1)
            distance = min((float(np.linalg.norm(xy - c)) for c in centers), default=None)
            stops.append(dict(**row, kind="stop", left=i - 1, right=j + 1, distance=distance,
                              fresh=distance is not None and distance > 25.))
        else:
            interior = [i for i in range(5, 22) if min(steps[:2*i].sum(), steps[2*i+7:].sum()) >= 20.]
            if interior:
                i = min(interior, key=lambda j: (dist[j], abs(j - 13), j))
                slow.append(dict(**row, kind="slow", left=i - 1, right=i + 1, inner=float(dist[i])))
    audit.update(slow=len(slow), stops=len(stops))
    chosen = []
    if slow:
        # When motion ties, avoid consuming the only disjoint stop on that date.
        edges = (min(s["start"] for s in stops), max(s["start"] for s in stops)) if stops else ()

        def priority(r):
            paired = any(abs(r["start"] - x) >= p.SIZE * p.STRIDE for x in edges)
            return r["inner"], not paired, abs(r["left"] + 1 - 13), r["start"]

        first = min(slow, key=priority)
        chosen.append(first)
        stops = [s for s in stops if abs(s["start"] - first["start"]) >= p.SIZE * p.STRIDE]
    if stops:
        chosen.append(min(stops, key=lambda r: (not r["fresh"], abs(r["left"] + r["right"] - 26), r["start"])))
    audit["selected"] = [c["kind"] for c in chosen]
    return chosen, audit
