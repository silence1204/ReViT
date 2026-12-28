"""W23 paired stress set. GT positions are used for clip curation only, never for switches."""
import numpy as np

from scripts import w21_transport as motion
from scripts import w22_depth as depth
from scripts.w13_server import check

START, STRIDE, SIZE = 4500, 20, 60
METHODS = depth.METHODS+("hard", "hard_chain")
KINDS = ("stop", "moving")


def nodes(start):
    return tuple(int(start)+j*STRIDE for j in range(SIZE))


def select(times, xyz):
    """Choose at most one disjoint stop/control pair per date, before seeing any predictions."""
    times = np.asarray(times, dtype=np.int64)
    check(xyz.shape == (len(times), 3), "Invalid W23 timeline")
    dt = np.diff(times)
    positive = dt[dt > 0]
    limit = 3.*np.median(positive) if len(positive) else 0.
    bad = np.r_[0, np.cumsum((dt <= 0) | (dt > limit))]
    stops, controls, rejected = [], [], 0
    for start in range(START, len(times)-(SIZE-1)*STRIDE, STRIDE):
        ids = nodes(start)
        pos = xyz[list(ids)]
        if bad[ids[-1]] != bad[start] or not np.isfinite(pos).all():
            rejected += 1
            continue
        lengths = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        row = dict(start=start, meters=float(lengths.sum()))
        low = np.flatnonzero(np.convolve(lengths, np.ones(7), "valid")[::2] < 1.)
        if not len(low):
            if np.min(np.convolve(lengths, np.ones(5), "valid")) >= 5.:
                controls.append(row)
            continue
        i, j = int(low[0]), int(low[-1])
        if (len(low) == j-i+1 and i >= 5 and j <= 21
                and min(lengths[:2*i].sum(), lengths[2*j+7:].sum()) >= 20.):
            stops.append(dict(**row, left=i-1, right=j+1))
    audit = dict(stops=len(stops), controls=len(controls), bad=rejected, selected=False)
    # Prefer a centered low-motion run, then the earlier clip. Both spans are 60 samples.
    for stop in sorted(stops, key=lambda r: (abs(r["left"]+r["right"]-26), r["start"])):
        disjoint = [r for r in controls if abs(stop["start"]-r["start"]) >= SIZE*STRIDE]
        if disjoint:
            best = min(disjoint, key=lambda r: (abs(stop["meters"]-r["meters"]), r["start"]))
            audit["selected"] = True
            return [dict(kind="stop", **stop), dict(kind="moving", **best, left=stop["left"],
                    right=stop["right"])], audit
    return [], audit


def switch(rows, base):
    """Use the W22 crossover as a hard switch, with no continuous weights or scene labels."""
    return np.array([r["depth"] if r["depth"] is not None and r["parallax"] is not None
                     and r["parallax"] <= depth.PATCH else r[base] for r in rows])


def controls(arrays, rows):
    """Match full's translation weights for hard and chain's equal fusion for hard_chain."""
    check(len(rows) == 26, "Wrong W23 link count")
    for name, base, power in (("hard", "full", 1), ("hard_chain", "chain", 0)):
        x = np.r_[0., np.cumsum(switch(rows, base))]
        arrays[name+"_x"] = x
        arrays[name+"_edges"] = motion.fuse(arrays["vectors"], x, arrays["chain_edges"], 3, power)
