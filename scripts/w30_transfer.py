"""W30 transfer of a fixed offset and a centered, event-specific observation."""
import numpy as np

from scripts import w22_depth as depth
from scripts import w25_bridge as bridge
from scripts import w29_keyframes as keyframes
from scripts.w13_server import check
from scripts.w26_transfer import DEV_GT, FIXED

# Arithmetic mean of all 16 nonmissing motion q's in the six-decimal W29/W26 table.
MEAN = .0631878125
DONORS = ("raw", "recenter")
ARCHIVE = {
    "dense.full": ("dense", "full"), "dense.hard": ("dense", "hard"),
    "dense.native": ("dense", "native"), "dense.dev_gt": ("dense", "dev_gt"),
    "even.dev_gt": ("even", "dev_gt"), "native": ("motion", "native")
}
REPLAY = ("hard", "full", "typical", "dev_gt", "raw", "centered")
METHODS = tuple(ARCHIVE) + REPLAY + ("fixed", "recenter")


def amounts(q):
    """Keep the trigger for constants even when the measurement failed."""
    check(q is None or np.isfinite(q), "Invalid W29 observation")
    return dict(typical=FIXED, dev_gt=DEV_GT, fixed=MEAN, raw=q,
                centered=None if q is None else DEV_GT + (q - FIXED),
                recenter=None if q is None else DEV_GT + (q - MEAN))


def predict(windows, plan, event, donors):
    """No target labels or date information. Only the swap arms use other clips."""
    ids, times = plan["ids"]["motion"], plan["times"]
    span, q = event["target"], event["amounts"]["target"]
    check((tuple(span) if span is not None else None) == keyframes.placement(ids, plan["runs"])
          and (span is not None or q is None), "Inconsistent image trigger")
    track, links = depth.assemble(windows, ids)
    _, hard = keyframes.hard(track, links)

    def apply(value):
        edges = hard if span is None or value is None else bridge.render(track, *span, value)[1]
        return keyframes.restore(edges, ids, times)

    result = dict(hard=apply(None), full=keyframes.restore(track["full_edges"], ids, times))
    result.update({name: apply(value) for name, value in amounts(q).items()})
    if q is not None:
        for donor, other in donors.items():
            for method in DONORS:
                result[f"swap_{method}_{donor}"] = apply(amounts(other)[method])
    return result
