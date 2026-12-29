"""W24 shared-step parallax tests and separate scoring-only scale interventions."""
import numpy as np

from scripts import w21_transport as motion
from scripts import w22_depth as depth
from scripts.w13_server import check

NEW = ("peak", "budget")
METHODS = ("chain", "full", "gate", "hard_chain", "hard")+NEW
SWAPS = (("gate","full"), ("hard","full"), ("gate","hard"), ("peak","hard"))
REGIONS = ("inside", "rim", "far")


def paired(pixels):
    """A large value requires two observations of the *same* physical step."""
    check(pixels.shape == (27,7), "Invalid parallax grid")
    return np.minimum(pixels[:-1,2:], pixels[1:,:5])


def decide(rows, steps):
    """Peak changes only complete overlaps. Budget is a noncausal, count-matched control."""
    check(steps.shape == (len(rows),5) and [r["link"] for r in rows] == list(range(len(rows))),
          "Invalid link mapping")
    hard, peak = np.zeros((2,len(rows)), dtype=bool)
    for i, (row, values) in enumerate(zip(rows, steps)):
        good = values[np.isfinite(values)]
        p = row["parallax"]
        check(np.all(good >= 0) and ((len(good) < 3 and p is None) or
              (len(good) >= 3 and p is not None and np.isclose(p, np.median(good), rtol=1e-8, atol=1e-9))),
              "W23 parallax mismatch")
        hard[i] = row["depth"] is not None and p is not None and p <= depth.PATCH
        peak[i] = hard[i] and (len(good) < 5 or good.max() <= depth.PATCH)
    # Keep incompletely observed links identical across all switches.
    complete = np.isfinite(steps).all(1)
    budget = hard & ~complete
    eligible = sorted(np.flatnonzero(hard & complete), key=lambda i: (rows[i]["parallax"], i))
    budget[eligible[:int((peak & complete).sum())]] = True
    check(peak.sum() == budget.sum(), "Depth budget mismatch")
    return dict(hard=hard, peak=peak, budget=budget)


def extend(track, rows, masks):
    """Both new arms reuse W23 full motion estimates and reference-weighted translations."""
    for name in NEW:
        inc = [r["depth"] if use else r["full"] for use,r in zip(masks[name], rows)]
        x = np.r_[0., np.cumsum(inc)]
        track[name+"_x"] = x
        track[name+"_edges"] = motion.fuse(track["vectors"], x, track["chain_edges"], 3, 1)


# Only the offline scoring stage below sees the GT-curated interval.
def zones(left, right):
    """Partition the 26 links by shared physical steps with the interval."""
    check(0 <= left < right <= 26, "Invalid W23 interval")
    z = np.full(26, 2)
    z[max(left-2,0):right+2] = 1
    z[left:right] = 0
    return z


def hybrids(base, target, z):
    """Exchange increments. An intervention also changes all subsequent absolute scales."""
    take = (np.arange(8)[:,None] & (1 << z)) != 0
    changes = np.where(take, np.diff(target), np.diff(base))
    return base[0]+np.column_stack([np.zeros(8), np.cumsum(changes, axis=1)])


def allocate(costs):
    """Three-player Shapley allocation. Positive contributions increase the error."""
    c = np.asarray(costs, dtype=float)
    check(c.shape == (8,) and np.isfinite(c).all(), "Invalid region costs")
    values = []
    for bit in (1,2,4):
        values.append(sum((c[k+bit]-c[k])*(1./3 if k in (0,7-bit) else 1./6)
                          for k in range(8) if not k & bit))
    check(abs(sum(values)-(c[7]-c[0])) < 1e-8, "Region allocation did not close")
    return values
