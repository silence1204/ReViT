"""W14 paired window interventions. No GT poses or evaluation tables in this module."""
import hashlib
import json
import os
import time
import zipfile

import numpy as np

from geometry.pose import inv_se3
from scripts import w9_local_actions as w9
from scripts.w9_action_manifest import ACTION_SPECS
from scripts.w13_server import check
from scripts.w12_policy import SIDES

FAMILIES = ("D", "R", "DR")
PAID = tuple(f + "-" + s for f in FAMILIES for s in SIDES)
FREE = ("S-H", "S-T")
ORIGINAL = ("O-H", "C", "O-T")


def window_ids(base):
    """Ordered physical indices. The target midpoint moves to slot zero for R and DR."""
    windows = {name: [base + 20 * (offset + j) for j in range(8)]
               for name, offset in zip(ORIGINAL, (0, 2, 4))}
    for s, spec in ACTION_SPECS.items():
        windows["D-" + s] = [base + i for i in spec["rel_idxs"]]
        mid = base + 20 * spec["target_nodes"][1]
        for old, new in (("O", "R"), ("D", "DR")):
            original = windows[old + "-" + s]
            windows[new + "-" + s] = [mid] + [i for i in original if i != mid]
    check(len(set(map(tuple, windows.values()))) == 9, "Duplicated window")
    return windows


def capture(runner, paths, baseline):
    """Read only the final aggregator camera tokens passed into the frozen camera head."""
    tokens = []

    def before_camera(module, args):
        x = args[0][-1]
        check(x.ndim == 4 and tuple(x.shape[:2]) == (1, 8), "Expected [1,8,P,C] VGGT tokens")
        tokens.append(x[0, :, 0, :].detach().float().cpu().numpy().copy())

    handle = runner.model.camera_head.register_forward_pre_hook(before_camera) if baseline else None
    try:
        pred = runner.predict(paths)
    finally:
        if handle is not None:
            handle.remove()
    data = dict(T_wc=inv_se3(pred["T_cw"]))
    if baseline:
        check(len(tokens) == 1, "Expected exactly one VGGT camera-head call")
        data["tokens"] = tokens[0]
        for name in ("depth_conf", "world_conf"):
            x = np.asarray(pred[name], dtype=np.float64)
            check(x.shape[0] == 8, "Expected eight confidence maps")
            data[name] = x.reshape(8, -1).mean(axis=1)
    return data


def valid(data, baseline):
    if data["T_wc"].shape != (8, 4, 4):
        return False
    if baseline and (data["tokens"].ndim != 2 or data["tokens"].shape[0] != 8
                     or not data["tokens"].shape[1] or data["depth_conf"].shape != (8,)
                     or data["world_conf"].shape != (8,)):
        return False
    return all(np.isfinite(v).all() for v in data.values())


def cached_call(path, signature, baseline, predict):
    fields = ("T_wc", "tokens", "depth_conf", "world_conf") if baseline else ("T_wc",)
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as saved:
                if str(saved["signature"]) == signature:
                    data = {k: saved[k] for k in fields}
                    if valid(data, baseline):
                        return data, True, 0.
        except (KeyError, ValueError, EOFError, OSError, zipfile.BadZipFile):
            pass
    start = time.perf_counter()
    data = predict()
    seconds = time.perf_counter() - start
    check(valid(data, baseline), f"Invalid VGGT output for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, signature=signature, **data)
    os.replace(tmp, path)
    return data, False, seconds


def infer(plan, root, cache, runner, version, out):
    """Finish all 90 baseline windows before any intervention. Never cache dense maps."""
    results, stats = infer_windows(plan, root, cache, runner, version, ORIGINAL + PAID, "W14")
    w9.atomic_csv(out / "timing.csv", stats)
    return results, stats


def infer_windows(plan, root, cache, runner, version, names, stage):
    """One ordered set of windows, so a policy can be frozen between stages."""
    results, stats = {}, []
    for name in names:
        for key, mapping in plan.items():
            frames = window_ids(key[3])[name]
            paths = [str(root / mapping[i]["path"]) for i in frames]
            signature = hashlib.sha256(json.dumps(
                [version, name, frames, [mapping[i] for i in frames]], sort_keys=True).encode()).hexdigest()
            path = cache / w9.clip_name(key) / (name + ".npz")
            data, hit, seconds = cached_call(path, signature, name in ORIGINAL,
                                             lambda: capture(runner, paths, name in ORIGINAL))
            results.setdefault(key, {})[name] = dict(frame_idxs=frames, **data)
            stats.append(dict(clip=w9.clip_name(key), window=name, signature=signature,
                              hit=int(hit), seconds=seconds))
            if len(stats) % 10 == 0:
                print(f"{stage} {len(stats)}/{len(plan)*len(names)} windows, "
                      f"{sum(r['hit'] for r in stats)} reused", flush=True)
    return results, stats


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def describe(key, originals):
    """Only the three initial windows are accepted. Pool target and overlap descriptors."""
    check(set(originals) == set(ORIGINAL), "Candidate window in baseline features")
    _, _, stride, base = key
    windows = dict(zip((0, 2, 4), (originals[n] for n in ORIGINAL)))
    edges, scale = w9.build_b2_edges(windows, base, stride)
    features = {}
    for side, spec in ACTION_SPECS.items():
        src, ref = windows[spec["source_offset"]], windows[2]
        targets = [src["frame_idxs"].index(base + stride * j) for j in spec["target_nodes"]]
        shared = sorted(set(src["frame_idxs"]) & set(ref["frame_idxs"]))
        ia = [src["frame_idxs"].index(i) for i in shared]
        ib = [ref["frame_idxs"].index(i) for i in shared]
        conf = {n: float(src[n + "_conf"][targets].mean()) for n in ("depth", "world")}
        info = w9.side_features(windows, scale, base, stride, side, conf)
        fields = ("depth_conf_mean", "world_conf_mean", "geometry_risk_deg", "rotation_risk_deg")
        external = np.log1p(np.asarray([info[f] for f in fields], dtype=float))
        a, b = unit(src["tokens"].astype(float)), unit(ref["tokens"].astype(float))
        token = np.concatenate([(a[targets].mean(0) - a[ia].mean(0)), (a[ia] - b[ib]).mean(0)])
        check(np.isfinite(external).all() and np.isfinite(token).all(), "Invalid original features")
        features[side] = dict(external=external, token=token)
    return np.asarray(edges), features


def assemble(key, a, windows):
    """Recover chronological edges using physical IDs even for reordered model inputs."""
    _, _, stride, base = key
    ref = windows["C"]
    result = {"A": a}
    for name in FREE + PAID:
        family, side = name.split("-")
        spec = ACTION_SPECS[side]
        src = windows["O-" + side] if family == "S" else windows[name]
        scale, _ = w9.anchor_scale(src["T_wc"], src["frame_idxs"], ref["T_wc"],
                                   ref["frame_idxs"], base, stride, spec["anchor_edges"])
        edges = w9.replace_action_edges(a, src["T_wc"], src["frame_idxs"], base, stride,
                                        side, scale, rescale_only=family == "S")
        result[name] = np.asarray(edges)
    return result
