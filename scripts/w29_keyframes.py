"""Image-only thinning, controlled query placement and full-timeline pose reconstruction."""
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from geometry.pose import relative_pose
from scripts import w21_transport as motion
from scripts import w22_depth as depth
from scripts import w23_pairs as pairs
from scripts import w25_bridge as bridge
from scripts import w26_transfer as t
from scripts import w28_projection as proj
from scripts.w13_server import check

STREAMS = ("dense", "motion", "even")
GRID = ("grid1", "grid2", "grid3")
METHODS = ("full", "hard", "native", "typical", "dev_gt", "raw", "centered") + GRID
THRESHOLD = .95


def describe(image):
    """Normalize each 16x16 tile independently to remove affine exposure changes."""
    x = np.asarray(image, dtype=np.float32)
    check(x.shape == (192, 320), "Unexpected thumbnail size")
    tiles = x.reshape(12, 16, 20, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    z = tiles - tiles.mean(1, keepdims=True)
    norms = np.linalg.norm(z, axis=1)
    return z / np.maximum(norms[:, None], 1e-8), norms >= 5. * 16


def thumbnail(path):
    with Image.open(path) as image:
        return describe(image.convert("L").resize((320, 192), Image.Resampling.BILINEAR
                        if hasattr(Image, "Resampling") else Image.BILINEAR))


def similarity(x, y):
    good = x[1] & y[1]
    if good.sum() < 32:
        return None
    return float(np.median(np.sum(x[0][good] * y[0][good], axis=1)))


def static_runs(frames, score=similarity):
    """Require agreement with both the previous image and the start of the run."""
    runs, start = [], 0
    for i in range(1, len(frames)):
        adjacent = score(frames[i-1], frames[i])
        if adjacent is not None and adjacent >= THRESHOLD:
            anchor = adjacent if start == i-1 else score(frames[start], frames[i])
            if anchor is not None and anchor >= THRESHOLD:
                continue
        if i - start >= 3:
            runs.append((start, i-1))
        start = i
    if len(frames) - start >= 3:
        runs.append((start, len(frames)-1))
    return runs


def schedule(runs):
    dense = list(range(60))
    keep = sorted(set(dense) - {j for a, b in runs for j in range(a+1, b)})
    # A stride-two sweep needs an even number of nodes. Restore, never delete extra frames.
    target = max(16, len(keep) + len(keep) % 2)
    while len(keep) < target:
        a, b = max(zip(keep, keep[1:]), key=lambda ab: ab[1] - ab[0])
        keep.append((a+b)//2)
        keep.sort()
    even = np.rint(np.linspace(0, 59, target)).astype(int).tolist()
    return dict(dense=dense, motion=keep, even=even)


def placement(ids, runs):
    """Bracket the longest usable image run with moving-context anchor halves."""
    n = (len(ids)-6)//2
    for left, right in sorted(runs, key=lambda ab: (ab[0]-ab[1], ab[0])):
        pairs = [(a, b) for a in range(1, n-1) for b in range(a+2, n-1)
                 if ids[2*a+3] <= left and ids[2*b+4] >= right]
        if pairs:
            return min(pairs, key=lambda ab: (ab[1]-ab[0],
                       abs(ids[2*ab[0]+3] + ids[2*ab[1]+4] - left - right), ab[0]))
    return None


def controls(count, span):
    """Equal-width queries in three equal strata. An identical location is a valid tie."""
    width = span[1] - span[0]
    starts = (count-6)//2 - 2 - width
    check(starts >= 1, "No legal W29 control placement")
    return [(a, a + width) for a in (1 + (2*j+1)*starts//6 for j in range(3))]


def restore(edges, ids, times):
    """Linear position and shortest-path rotation in each retained edge's source frame."""
    times = np.asarray(times, dtype=np.int64)
    check(len(ids) == len(edges)+1 and ids[0] == 0 and ids[-1] == len(times)-1
          and np.all(np.diff(ids) > 0) and np.all(np.diff(times) > 0), "Invalid evaluation timeline")
    if len(ids) == len(times):
        return edges.copy()
    out = np.empty((len(times)-1, 4, 4))
    for edge, i, j in zip(edges, ids, ids[1:]):
        if j == i+1:
            out[i] = edge
            continue
        u = (times[i:j+1] - times[i]) / float(times[j] - times[i])
        path = np.tile(np.eye(4), (len(u), 1, 1))
        path[:, :3, 3] = u[:, None] * edge[:3, 3]
        omega = Rotation.from_matrix(edge[:3, :3]).as_rotvec()
        path[:, :3, :3] = Rotation.from_rotvec(u[:, None] * omega).as_matrix()
        out[i:j] = relative_pose(path[:-1], path[1:])
    check(np.isfinite(out).all(), "Invalid W29 interpolated edges")
    return out


def hard(track, links):
    x = np.r_[0., np.cumsum(pairs.switch(links, "full"))]
    z = motion.fuse(track["vectors"], x, track["chain_edges"], 3, 1)
    track.update(hard_x=x, hard_edges=z)
    return x, z


def predict(ids, runs, windows, query):
    """No date, trajectory labels, scoring boundaries or reference poses enter this function."""
    inputs = [dict(w, frame_idxs=ids[2*i:2*i+8]) for i, w in enumerate(windows)]
    track, links = depth.assemble(inputs, ids)
    x, edges = hard(track, links)
    native = bridge.select([r["depth"] is not None and r["parallax"] is not None
                            and r["parallax"] <= depth.PATCH for r in links], size=len(links))
    target = placement(ids, runs)
    positions = dict(native=native, target=target)
    positions.update(zip(GRID, controls(len(ids), target) if target else [None]*3))
    amounts = {}
    for name, span in positions.items():
        value = None
        if span:
            a, b = span
            obs = query([ids[j] for j in bridge.indices(a, b)], name)
            y, _ = bridge.measure(windows[a], windows[b], obs, False)
            if y is not None:
                value = float(y - (x[b] - x[a]))
                check(np.isfinite(value), "Nonfinite W29 query")
        amounts[name] = value

    def apply(span, value):
        if not span or value is None:
            return edges
        return bridge.render(track, *span, value)[1]

    q = amounts["target"]
    native_amount = None
    if native:
        e = dict(a=native[0], b=native[1], forward=amounts["native"], keep=False)
        native_amount = proj.decide(x, track["full_x"], e)["projected"]
    poses = dict(full=track["full_edges"], hard=edges, native=apply(native, native_amount),
                 typical=apply(target, t.FIXED), dev_gt=apply(target, t.DEV_GT), raw=apply(target, q),
                 centered=apply(target, None if q is None else t.DEV_GT + (q - t.FIXED)))
    poses.update({m: apply(positions[m], amounts[m]) for m in GRID})
    return dict(base_windows=len(windows), amounts=amounts, native_amount=native_amount, **positions), poses
