"""W9 首尾局部动作推理与组装；本脚本不读取真值位姿。

A 为原 B2，H/T 分别替换首末两条边的完整相对位姿，S-H/S-T 只重定标平移。
新增窗口与预测结果均按 seq/group/base/action 独立缓存，原缓存不写回。
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.pose_metrics import rot_deg
from geometry.pose import inv_se3, relative_pose, to_4x4
from geometry.window_scale import sync_window_scale
from infer.cache import load_window_cache, make_clip_id, make_window_id, weights_summary
import scripts.w4_edge_scoring as w4
import scripts.w5_trajectory_fusion as w5
from scripts.w9_action_manifest import ACTION_SPECS, REF_OFFSET, STRIDE, atomic_json

ACTIONS = ("A", "H", "T", "S-H", "S-T")


def atomic_csv(path, rows, fieldnames=None):
    if not rows:
        raise ValueError(f"拒绝写出空表：{path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fields = fieldnames or list(rows[0])
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})
    os.replace(tmp, path)


def clip_key(row):
    return (row["seq"], int(row["group"]), int(row["stride"]), int(row["base_idx"]))


def clip_name(key):
    seq, group, stride, base = key
    return f"{seq}__g{group}_s{stride}_b{base}"


def load_actions(path, stage):
    with open(path) as f:
        rows = json.load(f)
    selected = []
    seen = set()
    for row in rows:
        action = row["action"]
        if action not in ACTION_SPECS:
            raise ValueError(f"未知动作 {action}")
        key = clip_key(row) + (action,)
        if key in seen:
            raise ValueError(f"重复动作记录：{key}")
        seen.add(key)
        spec = ACTION_SPECS[action]
        if int(row["stride"]) != STRIDE or int(row["ref_offset"]) != REF_OFFSET:
            raise ValueError(f"动作协议版本不符：{key}")
        expected_idxs = [int(row["base_idx"]) + rel for rel in spec["rel_idxs"]]
        if [int(v) for v in row["frame_idxs"]] != expected_idxs:
            raise ValueError(f"动作帧索引不符：{key}")
        if (list(row["replace_edges"]) != list(spec["replace_edges"])
                or list(row["anchor_edges"]) != list(spec["anchor_edges"])):
            raise ValueError(f"动作边编号不符：{key}")
        if len(row["timestamps"]) != 8 or len(row["paths_rel"]) != 8:
            raise ValueError(f"动作窗口必须为八帧：{key}")
        if any(type(ts) is not int for ts in row["timestamps"]):
            raise ValueError(f"时间戳必须保留整数微秒：{key}")
        if stage == "all" or row["stage"] == stage:
            selected.append(row)
    if not selected:
        raise ValueError(f"没有匹配 stage={stage} 的动作")
    return sorted(selected, key=lambda r: (r["seq"], r["group"], r["base_idx"],
                                            0 if r["action"] == "H" else 1))


def frame_map(frame_idxs):
    return {int(frame): local for local, frame in enumerate(frame_idxs)}


def edge_pose(T_wc, local, base, stride, edge):
    i, j = base + stride * edge, base + stride * (edge + 1)
    if i not in local or j not in local:
        raise KeyError(f"窗口不含边 {edge}：{i}->{j}")
    return relative_pose(T_wc[local[i]], T_wc[local[j]])


def build_b2_edges(windows, base, stride):
    if set(windows) != {0, 2, 4}:
        raise ValueError(f"B2 需要完整 offset 0/2/4，实际 {sorted(windows)}")
    ordered = [{"offset": o, "frame_idxs": windows[o]["frame_idxs"],
                "T_wc": windows[o]["T_wc"]} for o in sorted(windows)]
    scale = sync_window_scale(ordered, ref_offset=REF_OFFSET)
    return fuse_synced(windows, base, stride, scale["T_wc_scaled"]), scale


def fuse_synced(windows, base, stride, synced):
    """B2 fusion in the center window's gauge, independent of the scale estimator."""
    maps = {o: frame_map(w["frame_idxs"]) for o, w in windows.items()}
    edges = []
    for edge in range(11):
        i, j = base + stride * edge, base + stride * (edge + 1)
        cands = [{"offset": o, "_Z": relative_pose(synced[o][maps[o][i]], synced[o][maps[o][j]])}
                 for o in sorted(windows) if i in maps[o] and j in maps[o]]
        edges.append(w5.select_pose(cands, "B2_equal"))
    return edges


def direction_deg(t_a, t_b):
    a, b = np.asarray(t_a, dtype=np.float64), np.asarray(t_b, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-9 or nb <= 1e-9:
        return None
    cosine = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def anchor_scale(target_T, target_frames, ref_T, ref_frames, base, stride, anchor_edges):
    """返回 ref/target 的逐边长度比及中位数；只使用未同步的原始预测。"""
    target_map, ref_map = frame_map(target_frames), frame_map(ref_frames)
    ratios = []
    for edge in anchor_edges:
        target_z = edge_pose(target_T, target_map, base, stride, edge)
        ref_z = edge_pose(ref_T, ref_map, base, stride, edge)
        target_len = float(np.linalg.norm(target_z[:3, 3]))
        ref_len = float(np.linalg.norm(ref_z[:3, 3]))
        if target_len <= 1e-12 or ref_len <= 1e-12:
            raise ValueError(f"锚定边 {edge} 位移长度无效")
        ratios.append(ref_len / target_len)
    if len(ratios) != 3 or not np.isfinite(ratios).all():
        raise ValueError("三条锚定边未全部提供有效尺度比")
    return float(np.median(ratios)), [float(v) for v in ratios]


def replace_action_edges(edges_a, action_T, action_frames, base, stride, action,
                         scale, rescale_only=False):
    spec = ACTION_SPECS[action]
    local = frame_map(action_frames)
    scaled = np.asarray(action_T, dtype=np.float64).copy()
    scaled[:, :3, 3] *= float(scale)
    edges = [np.asarray(z, dtype=np.float64).copy() for z in edges_a]
    for edge in spec["replace_edges"]:
        candidate = edge_pose(scaled, local, base, stride, edge)
        if rescale_only:
            # 廉价对照保留 A 的旋转，只替换缩放后的平移。
            edges[edge][:3, 3] = candidate[:3, 3]
        else:
            edges[edge] = candidate
    return edges


def build_chain(edges):
    if len(edges) != 11:
        raise ValueError(f"输出必须恰含 11 条边，实际 {len(edges)}")
    trajectory = [np.eye(4, dtype=np.float64)]
    for edge in edges:
        trajectory.append(trajectory[-1] @ edge)
    return np.stack(trajectory)


def side_features(windows, scale_info, base, stride, action, confidence):
    spec = ACTION_SPECS[action]
    source = spec["source_offset"]
    ref = REF_OFFSET
    source_map, ref_map = frame_map(windows[source]["frame_idxs"]), frame_map(windows[ref]["frame_idxs"])
    source_T = scale_info["T_wc_scaled"][source]
    ref_T = scale_info["T_wc_scaled"][ref]
    directions, rotations = [], []
    for edge in spec["anchor_edges"]:
        z_source = edge_pose(source_T, source_map, base, stride, edge)
        z_ref = edge_pose(ref_T, ref_map, base, stride, edge)
        directions.append(direction_deg(z_source[:3, 3], z_ref[:3, 3]))
        rotations.append(rot_deg(z_source[:3, :3], z_ref[:3, :3]))
    valid_dirs = [v for v in directions if v is not None]
    return {
        "action": action,
        "source_offset": source,
        "depth_conf_mean": confidence["depth"],
        "world_conf_mean": confidence["world"],
        "geometry_risk_deg": float(np.median(valid_dirs)) if valid_dirs else None,
        "rotation_risk_deg": float(np.median(rotations)),
        "geometry_valid_anchors": len(valid_dirs),
        "anchor_dir_1_deg": directions[0],
        "anchor_dir_2_deg": directions[1],
        "anchor_dir_3_deg": directions[2],
    }


def original_confidence(manifest, cache_dir, key, action):
    """读取原对应窗目标三个节点的逐帧置信度，不接触新增动作输出。"""
    seq, group, stride, base = key
    source = ACTION_SPECS[action]["source_offset"]
    matches = [r for r in manifest if r["seq"] == seq and int(r["group"]) == group
               and int(r["stride"]) == stride and int(r["base_idx"]) == base
               and int(r["offset"]) == source]
    if len(matches) != 1:
        raise ValueError(f"原置信度窗口匹配数量不是 1：{key} {action}")
    row = matches[0]
    clip_id = make_clip_id(seq, base, stride)
    window_id = make_window_id(clip_id, source, row["timestamps"])
    hit = load_window_cache(cache_dir, clip_id, window_id, expected=row)
    if hit is None:
        raise ValueError(f"原置信度缓存失效：{key} off{source}")
    local = frame_map(row["frame_idxs"])
    indices = [local[base + stride * node] for node in ACTION_SPECS[action]["target_nodes"]]
    depth = np.asarray(hit["poses"]["depth_conf_pf"], dtype=np.float64)[indices]
    world = np.asarray(hit["poses"]["world_conf_pf"], dtype=np.float64)[indices]
    return {"depth": float(np.mean(depth)), "world": float(np.mean(world))}


def cache_path(cache_dir, key, action):
    return Path(cache_dir) / clip_name(key) / f"{action}.npz"


def load_action_cache(path, row, weights_hash):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if [int(v) for v in data["frame_idxs"]] != [int(v) for v in row["frame_idxs"]]:
                return None
            if [int(v) for v in data["timestamps"]] != [int(v) for v in row["timestamps"]]:
                return None
            if [str(v) for v in data["paths_rel"]] != list(row["paths_rel"]):
                return None
            if str(data["weights_sha256"]) != weights_hash:
                return None
            T_wc = np.asarray(data["T_wc"], dtype=np.float64)
            if T_wc.shape != (8, 4, 4) or not np.isfinite(T_wc).all():
                return None
            return {"T_wc": T_wc, "infer_sec": float(data["infer_sec"])}
    except (OSError, KeyError, ValueError, EOFError):
        return None


def save_action_cache(path, row, T_wc, infer_sec, weights_hash):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, T_wc=np.asarray(T_wc, dtype=np.float64),
            frame_idxs=np.asarray(row["frame_idxs"], dtype=np.int64),
            timestamps=np.asarray(row["timestamps"], dtype=np.int64),
            paths_rel=np.asarray(row["paths_rel"], dtype=str),
            weights_sha256=np.asarray(weights_hash), infer_sec=np.asarray(float(infer_sec)))
    os.replace(tmp, path)


def save_prediction(path, key, action, edges, scale, status, extra_windows,
                    time_ms, anchor_ratios, cache_hit=False, error=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, edges=np.asarray(edges, dtype=np.float64),
            nodes=np.asarray([key[3] + key[2] * i for i in range(12)], dtype=np.int64),
            action=np.asarray(action), status=np.asarray(status),
            scale=np.asarray(np.nan if scale is None else float(scale)),
            anchor_ratios=np.asarray(anchor_ratios if anchor_ratios is not None else [], dtype=np.float64),
            extra_windows=np.asarray(int(extra_windows)), time_ms=np.asarray(float(time_ms)),
            cache_hit=np.asarray(bool(cache_hit)), error=np.asarray(error or ""))
    os.replace(tmp, path)
    return {
        "seq": key[0], "group": key[1], "stride": key[2], "base": key[3],
        "action": action, "status": status, "scale": scale,
        "anchor_ratios": anchor_ratios, "extra_windows": int(extra_windows),
        "time_ms": float(time_ms), "cache_hit": bool(cache_hit), "error": error,
        "path": str(path),
    }


def infer_action(row, boreas_root, cache_dir, runner_state, weights_hash):
    key = clip_key(row)
    action = row["action"]
    path = cache_path(cache_dir, key, action)
    cached = load_action_cache(path, row, weights_hash)
    if cached is not None:
        return cached["T_wc"], cached["infer_sec"], True, "ok", None
    paths = [str(Path(boreas_root) / p) for p in row["paths_rel"]]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        return None, 0.0, False, "missing_images", f"缺图 {len(missing)} 张：{missing}"
    try:
        if runner_state["runner"] is None:
            import torch
            from infer.vggt_runner import VGGTRunner
            start = time.perf_counter()
            runner_state["runner"] = VGGTRunner(device=runner_state["device"])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            runner_state["model_load_sec"] = time.perf_counter() - start
        runner = runner_state["runner"]
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        pred = runner.predict(paths)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        infer_sec = time.perf_counter() - start
        T_wc = inv_se3(to_4x4(pred["T_cw"]))
        if T_wc.shape != (8, 4, 4) or not np.isfinite(T_wc).all():
            raise ValueError(f"VGGT 输出形状或数值无效：{T_wc.shape}")
        save_action_cache(path, row, T_wc, infer_sec, weights_hash)
        return T_wc, infer_sec, False, "ok", None
    except Exception as exc:
        return None, 0.0, False, "inference_failed", f"{type(exc).__name__}: {exc}"


def run(args):
    with open(args.manifest) as f:
        original_manifest = json.load(f)
    action_rows = load_actions(args.actions, args.stage)
    selected_keys = sorted({clip_key(r) for r in action_rows})
    clips = w4.load_clip_windows(original_manifest, args.cache_dir)
    for key in selected_keys:
        if key not in clips or set(clips[key]) != {0, 2, 4}:
            raise ValueError(f"片段原三窗缓存不完整：{key}")
    by_key = {key: [] for key in selected_keys}
    for row in action_rows:
        by_key[clip_key(row)].append(row)
    if any({r["action"] for r in rows} != {"H", "T"} for rows in by_key.values()):
        raise ValueError("每段必须同时具有 H/T 动作记录")
    batch_ids = {}
    for key, rows in by_key.items():
        values = {int(r["batch_id"]) for r in rows if r.get("batch_id") is not None}
        if len(values) > 1:
            raise ValueError(f"同段 H/T 的 batch_id 不一致：{key} {sorted(values)}")
        batch_ids[key] = values.pop() if values else None

    out_dir = Path(args.out_dir)
    prediction_root = out_dir / "predictions"
    weights_hash = weights_summary()
    runner_state = {"runner": None, "device": args.device, "model_load_sec": 0.0}
    index, features = [], []
    run_start = time.perf_counter()
    newly_inferred = 0
    for key in selected_keys:
        seq, group, stride, base = key
        windows = clips[key]
        edges_a, scale_info = build_b2_edges(windows, base, stride)
        for action in ("H", "T"):
            confidence = original_confidence(original_manifest, args.cache_dir, key, action)
            row = {"seq": seq, "group": group, "stride": stride, "base": base}
            if batch_ids[key] is not None:
                row["batch_id"] = batch_ids[key]
            row.update(side_features(windows, scale_info, base, stride, action, confidence))
            features.append(row)
        index.append(save_prediction(
            prediction_root / clip_name(key) / "A.npz", key, "A", edges_a, None, "ok", 0, 0.0, None))

        for row in by_key[key]:
            action = row["action"]
            T_action, infer_sec, cache_hit, status, error = infer_action(
                row, args.boreas_root, args.action_cache_dir, runner_state, weights_hash)
            newly_inferred += int(T_action is not None and not cache_hit)
            scale, ratios = None, None
            if status == "ok":
                try:
                    scale, ratios = anchor_scale(
                        T_action, row["frame_idxs"], windows[REF_OFFSET]["T_wc"],
                        windows[REF_OFFSET]["frame_idxs"], base, stride, row["anchor_edges"])
                    edges = replace_action_edges(edges_a, T_action, row["frame_idxs"], base, stride,
                                                 action, scale)
                    if not np.isfinite(edges).all():
                        raise ValueError("组装后的相对位姿含非有限值")
                except (ValueError, KeyError, FloatingPointError) as exc:
                    status, error = "invalid_output", f"{type(exc).__name__}: {exc}"
                    edges = edges_a
                    scale, ratios = None, None
            else:
                edges = edges_a
            extra_windows = int(status != "missing_images")
            index.append(save_prediction(
                prediction_root / clip_name(key) / f"{action}.npz", key, action, edges,
                scale, status, extra_windows, infer_sec * 1000.0, ratios, cache_hit, error))

        for action in ("S-H", "S-T"):
            side = action[-1]
            spec = ACTION_SPECS[side]
            source = spec["source_offset"]
            scale, ratios = anchor_scale(
                windows[source]["T_wc"], windows[source]["frame_idxs"],
                windows[REF_OFFSET]["T_wc"], windows[REF_OFFSET]["frame_idxs"],
                base, stride, spec["anchor_edges"])
            edges = replace_action_edges(
                edges_a, windows[source]["T_wc"], windows[source]["frame_idxs"],
                base, stride, side, scale, rescale_only=True)
            index.append(save_prediction(
                prediction_root / clip_name(key) / f"{action}.npz", key, action, edges,
                scale, "ok", 0, 0.0, ratios))
        print(f"完成 {seq} g{group} s{stride} b{base}", flush=True)

    # 索引只存仓库内相对路径，避免把本机布局带入交付物。
    for row in index:
        row["path"] = str(Path(row["path"]).relative_to(out_dir))
        key = (row["seq"], int(row["group"]), int(row["stride"]), int(row["base"]))
        if batch_ids[key] is not None:
            row["batch_id"] = batch_ids[key]
    atomic_csv(out_dir / "features.csv", features)
    atomic_json(out_dir / "predictions.json", index)
    atomic_json(out_dir / "run_summary.json", {
        "stage": args.stage, "n_clips": len(selected_keys), "n_action_windows": len(action_rows),
        "newly_inferred": newly_inferred,
        "cache_hits": sum(bool(r["cache_hit"]) for r in index if r["action"] in ("H", "T")),
        "status_counts": {status: sum(r["status"] == status for r in index)
                          for status in sorted({r["status"] for r in index})},
        "model_load_sec": runner_state["model_load_sec"],
        "wall_sec": time.perf_counter() - run_start,
        "device": args.device,
        "gt_used": False,
    })
    print(f"预测完成：{len(selected_keys)} 段，新推理 {newly_inferred} 窗，输出 {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--actions", default=str(ROOT / "ReViT_W9_dev15_actions.json"))
    ap.add_argument("--boreas-root", default="/var/tmp/ljq2/data/boreas")
    ap.add_argument("--action-cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", choices=("pilot", "expand", "all"), default="pilot")
    ap.add_argument("--device", default="cuda:0")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
