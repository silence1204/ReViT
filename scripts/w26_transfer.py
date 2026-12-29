"""W26 offline curation and separate prediction-only, single-query scale transfer."""
import numpy as np

from scripts import w22_depth as depth
from scripts import w23_pairs as p
from scripts import w25_bridge as bridge
from scripts.w13_server import check

# Fixed before W26 inference from the six-decimal W25 s3 development table.
FIXED, DEV_GT = .087757, .1477955
KINDS = ("stop", "slow")
BASE = ("chain", "full", "gate", "hard_chain", "hard")
NEW = ("fixed", "dev_gt", "one_depth", "bridge", "shared", "forward")
METHODS = BASE + NEW


def center(positions, left, right):
    """W23 site definition. The input consists of 60 sampled positions."""
    return np.median(positions[2 * (left + 1):2 * (right - 1) + 8, :2], axis=0)


def select(times, xyz, excluded, old_centers):
    """GT curation only. Never use the historical interval or an overlapping control."""
    times = np.asarray(times, dtype=np.int64)
    old = np.asarray(old_centers, dtype=float)
    check(xyz.shape == (len(times), 3) and old.ndim == 2 and old.shape[1] == 2 and len(old)
          and np.isfinite(old).all(), "Invalid W26 sampling inputs")
    dt = np.diff(times)
    limit = 3. * np.median(dt[dt > 0]) if np.any(dt > 0) else 0.
    bad = np.r_[0, np.cumsum((dt <= 0) | (dt > limit))]
    stops, slow = [], []
    audit = dict(excluded=0, bad=0, selected=False)
    for start in range(0, len(times) - (p.SIZE - 1) * p.STRIDE, p.STRIDE):
        ids = p.nodes(start)
        if not (ids[-1] < excluded[0] or start > excluded[-1]):
            audit["excluded"] += 1
            continue
        pos = xyz[list(ids)]
        if bad[ids[-1]] != bad[start] or not np.isfinite(pos).all():
            audit["bad"] += 1
            continue
        steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        distances = np.convolve(steps, np.ones(7), "valid")[::2]
        low = np.flatnonzero(distances < 1.)
        row = dict(start=start, meters=float(steps.sum()), min7=float(distances.min()))
        if len(low):
            i, j = int(low[0]), int(low[-1])
            if (len(low) != j - i + 1 or i < 5 or j > 21 or
                    min(steps[:2 * i].sum(), steps[2 * j + 7:].sum()) < 20.):
                continue
            site = center(pos, i - 1, j + 1)
            distance = float(np.linalg.norm(old - site, axis=1).min())
            stops.append(dict(**row, kind="stop", left=i - 1, right=j + 1,
                              distance=distance, fresh=distance > 25.))
        else:
            # Evaluate the slowest internal window, keeping the same margins as for a stop.
            candidates = [i for i in range(5, 22)
                          if min(steps[:2 * i].sum(), steps[2 * i + 7:].sum()) >= 20.]
            if candidates:
                i = min(candidates, key=lambda j: (distances[j], abs(j - 13), j))
                slow.append(dict(**row, kind="slow", left=i - 1, right=i + 1, inner=float(distances[i])))
    audit.update(stops=len(stops), slow=len(slow), fresh=sum(r["fresh"] for r in stops))
    for stop in sorted(stops, key=lambda r: (not r["fresh"], abs(r["left"] + r["right"] - 26), r["start"])):
        choices = [r for r in slow if abs(r["start"] - stop["start"]) >= p.STRIDE * p.SIZE]
        if choices:
            control = min(choices, key=lambda r: (r["inner"], abs(r["left"] + 1 - 13), r["start"]))
            audit["selected"] = True
            return [stop, control], audit
    return [], audit


def measure(rows, x, query, *, bidirectional=True):
    """Only predictions and local image indices enter the decision and the queries."""
    check([r["link"] for r in rows] == list(range(26)) and x.shape == (27,) and np.isfinite(x).all(),
          "Invalid W26 link order or scale")
    mask = [r["depth"] is not None and r["parallax"] is not None and
            r["parallax"] <= depth.PATCH for r in rows]
    span = bridge.select(mask)
    obs = dict(a=None, b=None, original=None, **{k: None for k in NEW})
    if span:
        a, b = span
        ids = bridge.indices(a, b)
        original = float(x[b] - x[a])
        fwd = query(ids)
        rev = query(ids[::-1]) if bidirectional else (None, None)
        offsets = bridge.offsets(original, fwd, rev)
        obs.update(a=a, b=b, original=original, fixed=FIXED, dev_gt=DEV_GT, forward=offsets["forward"],
                   bridge=offsets["bridge"], one_depth=None if fwd[1] is None else float(fwd[1] - original))
    return obs
