"""Single-event scale adjustments. Only the offline fold fit consumes labeled examples."""
import numpy as np

from scripts import w22_depth as depth
from scripts import w23_pairs as pairs
from scripts import w25_bridge as bridge
from scripts import w26_transfer as t
from scripts.w13_server import check

BASE = ("full", "gate", "hard_chain", "hard", "one_depth", "forward", "dev_gt")
NEW = ("centered", "guard_raw", "guard_gt", "guarded")
METHODS = BASE + NEW
CORE_PX = 1.


def detect(links):
    """W25 interval first. Require two consecutive near-static overlaps in this interval."""
    check([r["link"] for r in links] == list(range(26)), "Invalid link order")
    px = [r["parallax"] for r in links]
    check(all(p is None or (np.isfinite(p) and p >= 0.) for p in px), "Invalid parallax")
    span = bridge.select([p is not None and p <= depth.PATCH and r["depth"] is not None
                          for p, r in zip(px, links)])
    if span is None:
        return dict(a=None, b=None, px=None, keep=False)
    a, b = span
    value = float(min(max(px[i], px[i + 1]) for i in range(a, b - 1)))
    return dict(a=a, b=b, px=value, keep=value <= CORE_PX)


def validate(links, x, event):
    evidence = detect(links)
    a, b = evidence["a"], evidence["b"]
    check((a, b) == (event["a"], event["b"]), "Trigger mismatch")
    check(x.shape == (27,) and np.allclose(np.diff(x), pairs.switch(links, "full"), rtol=1e-7, atol=1e-8),
          "Wrong hard scale path")
    if a is None:
        check(event["original"] is None and event["forward"] is None, "Unexpected measurement")
    else:
        check(abs(event["original"] - (x[b] - x[a])) < 1e-8, "Wrong source scale")
        check(event["forward"] is None or np.isfinite(event["forward"]), "Invalid correction")
    return evidence


def offsets(evidence, forward, constant=t.DEV_GT, typical=t.FIXED):
    """Hold the calibration origin fixed when switching on the event-specific residual."""
    active = evidence["a"] is not None
    keep = active and evidence["keep"]
    centered = None if not active or forward is None else constant + (forward - typical)
    return dict(centered=centered, guard_raw=forward if keep else None,
                guard_gt=constant if keep else None, guarded=centered if keep else None)


def fit_outside(observations, held_out):
    """Fit both medians on the same remaining dates. Keep the training list for audit."""
    train = sorted(set(observations).difference(held_out))
    check(train and set(held_out) <= set(observations), "Invalid site split")
    values = np.array([observations[s] for s in train], dtype=float)
    check(values.shape == (len(train), 2) and np.isfinite(values).all(), "Incomplete calibration data")
    signed, typical = np.median(values, axis=0)
    return dict(train=train, constant=float(-signed), typical=float(typical))
