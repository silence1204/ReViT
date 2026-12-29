"""Prediction-only scale transfer with a continuous parallax gate, W22."""
import os
import zipfile

import numpy as np
import torch

from geometry.pose import inv_se3, relative_pose
from scripts import w17_graph as graph
from scripts import w19_bias as bias
from scripts import w20_probe as probe
from scripts import w21_transport as motion
from scripts.w13_server import check

MODES = ("s3", "both")
METHODS = ("chain", "near", "full", "depth_eq", "depth", "mean", "shift", "gate")
STEP, PATCH, MIN_PIXELS = 8, 14., 32
FIELDS = ("T_wc", "K", "depth", "conf")


@torch.no_grad()
def capture(runner, paths, mode):
    """Use W20 special-token assignment, with no global attention instrumentation."""
    check(mode in MODES and len(paths) == 8, "Invalid W22 mode or window")
    obs = probe.Observe(runner.model.aggregator, mode)
    hook = obs.agg.frame_blocks[0].register_forward_pre_hook(obs.start)
    try:
        raw = runner.predict([paths[i] for i in obs.order])
        check(obs.seen == 1, "Missing VGGT first frame block")
    finally:
        hook.remove()
    idx = np.argsort(obs.order)
    z, c = raw["depth"], raw["depth_conf"]
    if z.ndim == 4 and z.shape[-1] == 1:
        z = z[..., 0]
    check(c.ndim == 3 and z.shape == c.shape and len(c) == 8, "Unexpected dense VGGT layout")
    grid = slice(STEP//2, None, STEP)
    return dict(T_wc=inv_se3(raw["T_cw"])[idx], K=raw["K"][idx],
                depth=z[idx, grid, grid], conf=c[idx, grid, grid])


def valid(w):
    z, c, k = w["depth"], w["conf"], w["K"]
    return (w["T_wc"].shape == (8, 4, 4) and k.shape == (8, 3, 3)
            and np.all(k[:, (0, 1), (0, 1)] > 0)
            and z.ndim == 3 and len(z) == 8 and z.shape == c.shape and z[0].size >= MIN_PIXELS
            and all(np.isfinite(w[key]).all() for key in FIELDS))


def cached(path, signature, compute):
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as saved:
                if str(saved["signature"]) == signature:
                    w = {k: saved[k] for k in FIELDS}
                    if valid(w):
                        return w, True
        except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile):
            pass
    w = compute()
    check(valid(w), f"Invalid W22 readout {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, signature=signature, **w)
    os.replace(tmp, path)
    return w, False


def reliable(w):
    return (w["depth"] > 0) & (w["conf"] >= np.median(w["conf"], axis=(1, 2), keepdims=True))


def parallax(w):
    """Median angle subtended at a scene point by each step, in focal-length-scaled radians."""
    z = w["depth"]
    y, x = np.indices(z.shape[1:])*STEP+STEP//2
    good = reliable(w)
    T = w["T_wc"]
    translations = relative_pose(T[:-1], T[1:])[:, :3, 3]
    pixels = np.full(7, np.nan)
    for i, t in enumerate(translations):
        mask = good[i]
        if mask.sum() < MIN_PIXELS:
            continue
        K = w["K"][i].astype(float)
        fx, fy = K[0, 0], K[1, 1]
        rays = np.stack([(x[mask]-K[0, 2])/fx, (y[mask]-K[1, 2])/fy, np.ones(mask.sum())], axis=1)
        p = rays*z[i][mask, None]
        angle = np.arctan2(np.linalg.norm(np.cross(p, t), axis=1), np.sum(p*(p-t), axis=1))
        pixels[i] = np.sqrt(fx*fy)*np.median(angle)
    return pixels


def evidence(a, b):
    """Use the same physical images and pixels for depth, the same five steps for parallax."""
    check(list(a["frame_idxs"][2:]) == list(b["frame_idxs"][:6])
          and a["depth"].shape == b["depth"].shape, "Incorrect W22 overlap")
    masks = reliable(a)[2:] & reliable(b)[:6]
    estimates = []
    for i, mask in enumerate(masks):
        if mask.sum() >= MIN_PIXELS:
            left, right = a["depth"][i+2][mask], b["depth"][i][mask]
            estimates.append(np.median(np.log(left.astype(float))-np.log(right.astype(float))))
    depth = float(np.median(estimates)) if len(estimates) >= 3 else None
    steps = np.minimum(parallax(a)[2:], parallax(b)[:5])
    good = steps[np.isfinite(steps)]
    p = float(np.median(good)) if len(good) >= 3 else None
    alpha = 1./(1.+(p/PATCH)**2) if p is not None and depth is not None else 0.
    return dict(depth=depth, frames=len(estimates), parallax=p, alpha=alpha)


def increments(rows):
    """The mean and shifted controls preserve total depth weight over eligible links."""
    motion_y = np.array([r["full"] for r in rows])
    eligible = np.array([r["depth"] is not None for r in rows])
    depth_y = np.array([r["depth"] if ok else r["full"] for r, ok in zip(rows, eligible)])
    weight = np.array([r["alpha"] for r in rows])
    mean, shift = np.zeros_like(weight), np.zeros_like(weight)
    if eligible.any():
        w = weight[eligible]
        mean[eligible] = w.mean()
        shift[eligible] = np.roll(w, len(w)//2)

    def mix(alpha):
        return motion_y+alpha*(depth_y-motion_y)

    return dict(depth=depth_y, mean=mix(mean), shift=mix(shift), gate=mix(weight))


def assemble(windows, nodes):
    """A single mode is sufficient for all scale estimates. Restore the W21 controls."""
    edges, info, links = graph.fuse(windows, "chain", nodes)
    check(all(w["frame_idxs"] == list(nodes[2*i:2*i+8]) for i, w in enumerate(windows)),
          "Expected chronological W22 windows")
    x = np.array([0.]+[r["log_scale_j"] for r in links[:len(windows)-1]])
    v = bias.local_vectors(windows)
    rec = dict(vectors=v, edges=edges, extra=info["extra_components"], x=x)
    previous, rows = motion.predict(rec, 3)
    for i, r in enumerate(rows):
        r.update(evidence(windows[i], windows[i+1]))
    out = dict(vectors=v)
    for name in ("chain", "near", "full"):
        out[name+"_x"], out[name+"_edges"] = previous[name]
    for name, y in increments(rows).items():
        logs = np.cumsum(np.r_[0., y])
        out[name+"_x"] = logs
        out[name+"_edges"] = motion.fuse(v, logs, edges, 3, 1)
    out["depth_eq_x"] = out["depth_x"]
    out["depth_eq_edges"] = motion.fuse(v, out["depth_x"], edges, 3, 0)
    return out, rows
