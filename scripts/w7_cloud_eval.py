"""w7：同源深度下仅改变 B0/B2/PG0 位姿的跨视图一致性与点云对照。"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.boreas_gt import load_camera_poses, umeyama_align
from geometry.pose import inv_se3
from geometry.window_scale import sync_window_scale
import scripts.w4_edge_scoring as w4
import scripts.w5_trajectory_fusion as w5
import scripts.w6_pose_graph as w6

METHODS = ("B0_fixed", "B2_equal", "PG0")
SLUG = {"B0_fixed": "B0", "B2_equal": "B2", "PG0": "PG0", "GT": "GT"}
SOURCE_PRIORITY = (2, 0, 4)
OFFSETS = (0, 2, 4)
MIN_COMMON_PIXELS = 32
GT_METHODS = ("B2_equal", "GT")


def clip_name(key):
    return f"{key[0]}__g{key[1]}_s{key[2]}"


def load_clip_windows(records):
    grouped = defaultdict(dict)
    for record in records:
        key = (record["seq"], int(record["group"]), int(record["stride"]),
               int(record["base_idx"]))
        offset = int(record["offset"])
        if offset in grouped[key]:
            raise ValueError(f"重复窗口 {key} offset {offset}")
        with np.load(record["cloud_path"], allow_pickle=False) as data:
            rgb = np.asarray(data["rgb"], dtype=np.float32)
            depth = np.asarray(data["depth"], dtype=np.float64)
            confidence = np.asarray(data["depth_conf"], dtype=np.float64)
            window = {
                "offset": offset,
                "frame_idxs": [int(v) for v in data["frame_idxs"]],
                "T_wc": np.asarray(data["T_wc"], dtype=np.float64),
                "K": np.asarray(data["K"], dtype=np.float64),
                "depth": depth,
                "depth_conf": confidence,
                "rgb": rgb,
            }
        n = len(window["frame_idxs"])
        if not (window["T_wc"].shape == (n, 4, 4)
                and window["K"].shape == (n, 3, 3)
                and depth.shape == confidence.shape == rgb.shape[:3]
                and depth.shape[0] == n):
            raise ValueError(f"点云缓存形状不一致: {record['cloud_path']}")
        grouped[key][offset] = window
    if not grouped:
        raise ValueError("点云清单为空")
    for key, windows in grouped.items():
        if set(windows) != set(OFFSETS):
            raise ValueError(f"{clip_name(key)} 需要 offset {OFFSETS} 三窗，实际 {sorted(windows)}")
    return grouped


def make_frames(windows, nodes, window_scales, confidence_threshold):
    frames = []
    source_offsets = []
    for node in nodes:
        selected = None
        for offset in SOURCE_PRIORITY:
            window = windows.get(offset)
            if window is not None and node in window["frame_idxs"]:
                selected = (offset, window, window["frame_idxs"].index(node))
                break
        if selected is None:
            raise ValueError(f"节点 {node} 没有深度来源")
        offset, window, local = selected
        source_offsets.append(offset)
        depth = window["depth"][local] * float(window_scales[offset])
        confidence = window["depth_conf"][local]
        K = window["K"][local]
        rgb = window["rgb"][local]
        valid = (np.isfinite(depth) & (depth > 1e-6) & np.isfinite(confidence)
                 & (confidence >= confidence_threshold))
        v, u = np.nonzero(valid)
        z = depth[v, u]
        cam = np.stack(((u - K[0, 2]) * z / K[0, 0],
                        (v - K[1, 2]) * z / K[1, 1], z), axis=1)
        frames.append({
            "node": node, "offset": offset, "depth": depth, "K": K,
            "cam": np.asarray(cam, dtype=np.float64),
            "colors": np.clip(rgb[v, u], 0.0, 1.0), "source_valid_n": int(valid.sum()),
            "valid_mask": valid,
        })
    return frames, source_offsets


def direction_metrics(frames, a, b, trajectories, methods=METHODS):
    """a→b 方向的跨视图深度一致性；像素索引按最近邻像素中心取 floor(x+0.5)。"""
    source = frames[a]
    target = frames[b]
    n = source["source_valid_n"]
    K = target["K"]
    height, width = target["depth"].shape
    projected = {}
    for method in methods:
        trajectory = trajectories[method]
        T_cw = inv_se3(trajectory)
        relative = T_cw[b] @ trajectory[a]
        cam = source["cam"] @ relative[:3, :3].T + relative[:3, 3]
        z = cam[:, 2]
        safe_z = np.where(np.abs(z) > 1e-12, z, 1e-12)
        u = K[0, 0] * cam[:, 0] / safe_z + K[0, 2]
        v = K[1, 1] * cam[:, 1] / safe_z + K[1, 2]
        geometry_valid = (np.isfinite(z) & (z > 1e-6) & np.isfinite(u) & np.isfinite(v)
                          & (u >= -0.5) & (u < width - 0.5)
                          & (v >= -0.5) & (v < height - 0.5))
        sampled = np.full(n, np.nan, dtype=np.float64)
        valid = geometry_valid.copy()
        if geometry_valid.any():
            ui = np.floor(u[geometry_valid] + 0.5).astype(np.int64)
            vi = np.floor(v[geometry_valid] + 0.5).astype(np.int64)
            target_depth = target["depth"][vi, ui]
            target_valid = target["valid_mask"][vi, ui]
            indices = np.flatnonzero(geometry_valid)
            sampled[indices] = target_depth
            valid[indices] &= target_valid
        projected[method] = {"z": z, "sampled": sampled, "valid": valid}
    common = np.logical_and.reduce([projected[method]["valid"] for method in methods])
    common_n = int(common.sum())
    row = {"source_valid_px": n, "common_valid_px": common_n,
           "common_valid_ratio": common_n / n if n else None,
           "no_overlap": int(common_n < MIN_COMMON_PIXELS)}
    for method in methods:
        slug = SLUG[method]
        valid = projected[method]["valid"]
        row[f"{slug}_coverage"] = float(valid.sum() / n) if n else None
        if common_n >= MIN_COMMON_PIXELS:
            z = projected[method]["z"][common]
            sampled = projected[method]["sampled"][common]
            denominator = np.maximum(z, sampled)
            error = np.abs(sampled - z) / np.maximum(denominator, 1e-12)
            row[f"{slug}_depth_rel_error"] = float(error.mean())
        else:
            row[f"{slug}_depth_rel_error"] = None
    return row


def gt_trajectory(key, nodes, trajectory_b2):
    """GT 相邻位姿链式轨迹，平移到 B2 步长单位，供同源深度离线诊断。"""
    path = f"{w5.SEQ_DIR}/{key[0]}/applanix/camera_poses.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    times, T_wc_gt = load_camera_poses(path)
    if max(nodes) >= len(T_wc_gt):
        raise ValueError(f"GT 只有 {len(T_wc_gt)} 帧，节点最大 {max(nodes)}")
    T0_inv = inv_se3(T_wc_gt[nodes[0]])
    gt_rel = np.stack([T0_inv @ T_wc_gt[node] for node in nodes])
    positions_b2 = trajectory_b2[:, :3, 3]
    positions_gt = gt_rel[:, :3, 3]
    _, (_, _, scale) = umeyama_align(positions_b2, positions_gt)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Sim(3) 尺度异常: {scale}")
    gt_unit = np.tile(np.eye(4), (len(nodes), 1, 1))
    gt_unit[:, :3, :3] = gt_rel[:, :3, :3]
    gt_unit[:, :3, 3] = positions_gt / scale
    return gt_unit, float(scale), times


def build_point_cloud(frames, trajectory, unit):
    points, colors = [], []
    for index, frame in enumerate(frames):
        T = trajectory[index]
        xyz = frame["cam"] @ T[:3, :3].T + T[:3, 3]
        points.append(xyz / unit)
        colors.append(frame["colors"])
    return np.concatenate(points).astype(np.float32), np.concatenate(colors).astype(np.float32)


def voxel_cloud(points, colors, lower, upper, voxel_size=0.05):
    mask = np.all((points >= lower) & (points <= upper), axis=1)
    points, colors = points[mask], colors[mask]
    if len(points) == 0:
        return points, colors
    if len(points) > 200000:
        indices = np.linspace(0, len(points) - 1, 200000, dtype=int)
        points, colors = points[indices], colors[indices]
    keys = np.floor((points - lower) / voxel_size).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    count = np.bincount(inverse)
    center = np.zeros((len(count), 3), dtype=np.float64)
    color = np.zeros((len(count), 3), dtype=np.float64)
    np.add.at(center, inverse, points)
    np.add.at(color, inverse, colors)
    center /= count[:, None]
    color /= count[:, None]
    return center.astype(np.float32), color.astype(np.float32)


def prepare_clouds(frames, trajectories, unit):
    raw = {}
    for method in METHODS:
        raw[method] = build_point_cloud(frames, trajectories[method], unit)
    lower = np.percentile(raw["B2_equal"][0], 5, axis=0)
    upper = np.percentile(raw["B2_equal"][0], 95, axis=0)
    span = np.maximum(upper - lower, 1e-6)
    lower, upper = lower - 0.05 * span, upper + 0.05 * span
    clouds = {method: voxel_cloud(*raw[method], lower, upper) for method in METHODS}
    return clouds, (lower, upper), 0.05


def write_ply(path, points, colors):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        rgb = np.clip(np.round(colors * 255), 0, 255).astype(int)
        for point, color in zip(points, rgb):
            f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                    f"{color[0]} {color[1]} {color[2]}\n")


def _plot_panels(path, key, clouds, lower, upper, titles, caption, point_size=1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(18, 6))
    for index, method in enumerate(METHODS, 1):
        points, colors = clouds[method]
        if len(points) > 30000:
            selected = np.linspace(0, len(points) - 1, 30000, dtype=int)
            points, colors = points[selected], colors[selected]
        ax = fig.add_subplot(1, 3, index, projection="3d")
        if len(points):
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors,
                       s=point_size, linewidths=0)
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])
        ax.set_zlim(lower[2], upper[2])
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=25, azim=-60)
        ax.set_title(f"{method}\n{titles[method]}")
        ax.set_xlabel("X (B2 step)")
        ax.set_ylabel("Y (B2 step)")
        ax.set_zlabel("Z (B2 step)")
    fig.suptitle(f"{key[0]} group {key[1]} stride {key[2]}; {caption}")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _titles(rows):
    titles = {}
    for method in METHODS:
        row = next(r for r in rows if r["method"] == method)
        error = row["depth_rel_error_mean"]
        titles[method] = (f"error={error:.4f}" if error is not None else "error=n/a")
        titles[method] += f", coverage={row['reprojection_coverage_mean']:.3f}"
    return titles


def plot_comparison(path, key, clouds, limits, clip_rows):
    lower, upper = limits
    _plot_panels(path, key, clouds, lower, upper, _titles(clip_rows),
                 "shared depth/K/RGB/mask")


def plot_local_zoom(path, key, clouds, limits, clip_rows, frac=0.08):
    """同视角、同比例的局部放大：各向同性立方体，边长取最大跨度的 frac。"""
    lower, upper = limits
    span = np.maximum(upper - lower, 1e-6)
    center = 0.5 * (lower + upper)
    half = frac * float(span.max())
    crop_lower, crop_upper = center - half, center + half
    cropped = {}
    for method in METHODS:
        points, colors = clouds[method]
        mask = np.all((points >= crop_lower) & (points <= crop_upper), axis=1)
        cropped[method] = (points[mask], colors[mask])
    _plot_panels(path, key, cropped, crop_lower, crop_upper, _titles(clip_rows),
                 f"isotropic local zoom, cube side {2 * half:.2f} B2 step, shared view/scale",
                 point_size=3)


def _mean(values):
    array = [value for value in values if value is not None]
    return float(np.mean(array)) if array else None


def aggregate_method(rows, method, prefix):
    subset = [row for row in rows if row["method"] == method]
    return {
        "n_clips": len(subset),
        "depth_rel_error": w5._aggregate([row[f"{prefix}depth_rel_error_mean"]
                                          for row in subset]),
        "reprojection_coverage": w5._aggregate(
            [row[f"{prefix}reprojection_coverage_mean"] for row in subset]),
        "common_valid_ratio": w5._aggregate([row[f"{prefix}common_valid_ratio_mean"]
                                            for row in subset]),
        "n_valid_clips": sum(row[f"{prefix}depth_rel_error_mean"] is not None
                             for row in subset),
    }


def compare(rows, method, reference, metric, prefix=""):
    lookup = {(row["seq"], row["group"], row["stride"], row["base"], row["method"]): row
              for row in rows}
    keys = sorted({key[:4] for key in lookup})
    deltas = []
    for key in keys:
        current = lookup.get(key + (method,))
        baseline = lookup.get(key + (reference,))
        if current is None or baseline is None:
            continue
        a, b = current[prefix + metric], baseline[prefix + metric]
        if a is None or b is None:
            continue
        deltas.append(a - b)
    if not deltas:
        return {"n": 0, "mean": None, "median": None}
    return {"n": len(deltas), "mean": float(np.mean(deltas)),
            "median": float(np.median(deltas))}


def method_summary(rows, method):
    return {"all": aggregate_method(rows, method, ""),
            "forward": aggregate_method(rows, method, "forward_"),
            "reverse": aggregate_method(rows, method, "reverse_")}


def breakdown(rows, field):
    out = {}
    for value in sorted({row[field] for row in rows}):
        subset = [row for row in rows if row[field] == value]
        out[str(value)] = {method: method_summary(subset, method) for method in METHODS}
    return out


def aggregate_clip_rows(rows):
    methods = {method: method_summary(rows, method) for method in METHODS}
    comparisons = {}
    for name, method, reference in (("PG0_minus_B2", "PG0", "B2_equal"),
                                    ("B2_minus_B0", "B2_equal", "B0_fixed")):
        comparisons[name] = {}
        for direction, prefix in (("all", ""), ("forward", "forward_"),
                                  ("reverse", "reverse_")):
            comparisons[name][direction] = {}
            for metric in ("depth_rel_error_mean", "reprojection_coverage_mean"):
                comparisons[name][direction][metric] = compare(
                    rows, method, reference, metric, prefix)
    return methods, comparisons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-manifest", required=True)
    ap.add_argument("--noise-scales", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--confidence-threshold", type=float, default=1.0)
    ap.add_argument("--solver", choices=("lm", "trf"), default="trf")
    ap.add_argument("--max-nfev", type=int, default=100)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--gt-diagnostic", action="store_true",
                    help="另算 GT 相对位姿的离线诊断，不进入三方法主表")
    ap.add_argument("--zoom-frac", type=float, default=0.12)
    args = ap.parse_args()
    with open(args.cloud_manifest) as f:
        records = json.load(f)
    with open(args.noise_scales) as f:
        saved = json.load(f)
    noise_scales = saved.get("noise_scales", saved)
    clips = load_clip_windows(records)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "trajectories"), exist_ok=True)
    all_pair_rows, all_clip_rows, gt_rows = [], [], []
    clouds_by_key, limits_by_key, clip_key_rows = {}, {}, {}
    for key in sorted(clips):
        windows = clips[key]
        raw = {offset: {"offset": offset, "frame_idxs": window["frame_idxs"],
                        "T_wc": window["T_wc"]}
               for offset, window in windows.items()}
        graph = w6.build_graph(raw)
        scale = sync_window_scale(list(raw.values()), ref_offset=w4.REF_OFFSET)
        window_scales = {offset: (1.0 if offset == w4.REF_OFFSET else scale["scale"][offset])
                         for offset in OFFSETS}
        frames, source_offsets = make_frames(windows, graph["nodes"], window_scales,
                                              args.confidence_threshold)
        edge_map = defaultdict(list)
        for obs in graph["observations"]:
            if obs["kind"] == "adj":
                edge_map[(obs["i"], obs["j"])].append({"offset": obs["offset"], "_Z": obs["Z"]})
        trajectories = {}
        for method in ("B0_fixed", "B2_equal"):
            trajectory, nodes = w5.build_trajectory(edge_map, method)
            if nodes != graph["nodes"]:
                raise ValueError("轨迹节点顺序不一致")
            trajectories[method] = trajectory
        solved = w6.optimize_pose_graph(graph, noise_scales, adjacency_only=False,
                                        max_nfev=args.max_nfev, solver=args.solver, tol=args.tol)
        trajectories["PG0"] = solved["trajectory"]
        gt_scale = None
        if args.gt_diagnostic:
            trajectories["GT"], gt_scale, _ = gt_trajectory(key, graph["nodes"],
                                                           trajectories["B2_equal"])
        trajectory_path = os.path.join(args.out_dir, "trajectories", clip_name(key) + ".npz")
        with open(trajectory_path, "wb") as f:
            np.savez_compressed(
                f, nodes=np.asarray(graph["nodes"]), methods=np.asarray(METHODS),
                T_wc=np.stack([trajectories[method] for method in METHODS]),
                window_offsets=np.asarray(OFFSETS),
                window_scales=np.asarray([window_scales[o] for o in OFFSETS]),
                source_offsets=np.asarray(source_offsets), b2_step_unit=graph["trans_norm"],
                solver_success=np.asarray(solved["success"]),
                solver_status=np.asarray(solved["status"]),
                gt_scale=np.asarray(0.0 if gt_scale is None else gt_scale))
        pair_rows = []
        for a in range(11):
            b = a + 1
            for source, target in ((a, b), (b, a)):
                row = direction_metrics(frames, source, target, trajectories)
                row.update({"seq": key[0], "group": key[1], "stride": key[2], "base": key[3],
                            "i": graph["nodes"][source], "j": graph["nodes"][target],
                            "direction": "forward" if source < target else "reverse"})
                pair_rows.append(row)
                if args.gt_diagnostic:
                    gt_row = direction_metrics(frames, source, target, trajectories,
                                               methods=GT_METHODS)
                    gt_row.update({"seq": key[0], "group": key[1], "stride": key[2],
                                   "base": key[3], "i": graph["nodes"][source],
                                   "j": graph["nodes"][target],
                                   "direction": "forward" if source < target else "reverse",
                                   "gt_scale": gt_scale})
                    gt_rows.append(gt_row)
        all_pair_rows.extend(pair_rows)
        for method in METHODS:
            slug = SLUG[method]
            entry = {"seq": key[0], "group": key[1], "stride": key[2], "base": key[3],
                     "method": method, "solver_success":
                         solved["success"] if method == "PG0" else None}
            for direction in ("forward", "reverse"):
                subset = [row for row in pair_rows if row["direction"] == direction]
                entry[f"{direction}_depth_rel_error_mean"] = _mean(
                    [row[f"{slug}_depth_rel_error"] for row in subset])
                entry[f"{direction}_reprojection_coverage_mean"] = _mean(
                    [row[f"{slug}_coverage"] for row in subset])
                entry[f"{direction}_common_valid_ratio_mean"] = _mean(
                    [row["common_valid_ratio"] for row in subset])
                entry[f"{direction}_n_error_pairs"] = sum(
                    row[f"{slug}_depth_rel_error"] is not None for row in subset)
                entry[f"{direction}_no_overlap_pairs"] = sum(
                    row["no_overlap"] for row in subset)
            entry["depth_rel_error_mean"] = _mean(
                [row[f"{slug}_depth_rel_error"] for row in pair_rows])
            entry["reprojection_coverage_mean"] = _mean(
                [row[f"{slug}_coverage"] for row in pair_rows])
            entry["common_valid_ratio_mean"] = _mean(
                [row["common_valid_ratio"] for row in pair_rows])
            entry["n_error_pairs"] = sum(
                row[f"{slug}_depth_rel_error"] is not None for row in pair_rows)
            entry["no_overlap_pairs"] = sum(row["no_overlap"] for row in pair_rows)
            all_clip_rows.append(entry)
        if args.gt_diagnostic and gt_rows:
            clip_gt = [row for row in gt_rows
                       if (row["seq"], row["group"], row["stride"], row["base"]) == key]
            gt_entry = {"seq": key[0], "group": key[1], "stride": key[2], "base": key[3],
                        "gt_scale": gt_scale, "b2_step_unit": graph["trans_norm"]}
            for method in GT_METHODS:
                slug = SLUG[method]
                for direction in ("forward", "reverse"):
                    subset = [row for row in clip_gt if row["direction"] == direction]
                    gt_entry[f"{direction}_{slug}_depth_rel_error"] = _mean(
                        [row[f"{slug}_depth_rel_error"] for row in subset])
                    gt_entry[f"{direction}_{slug}_coverage"] = _mean(
                        [row[f"{slug}_coverage"] for row in subset])
            gt_entry["depth_rel_error_delta_gt_minus_B2"] = (
                _mean([gt_entry[f"{direction}_GT_depth_rel_error"]
                       for direction in ("forward", "reverse")])
                - _mean([gt_entry[f"{direction}_B2_depth_rel_error"]
                         for direction in ("forward", "reverse")])
                if all(gt_entry[f"{direction}_GT_depth_rel_error"] is not None
                       and gt_entry[f"{direction}_B2_depth_rel_error"] is not None
                       for direction in ("forward", "reverse")) else None)
            clip_key_rows[key] = gt_entry
        clouds, limits, _ = prepare_clouds(frames, trajectories, graph["trans_norm"])
        clouds_by_key[key], limits_by_key[key] = clouds, limits
        print(f"完成 {clip_name(key)}; PG0 success={solved['success']}", flush=True)

    pair_fields = ["seq", "group", "stride", "base", "i", "j", "direction",
                   "source_valid_px", "common_valid_px", "common_valid_ratio", "no_overlap"]
    for method in METHODS:
        slug = SLUG[method]
        pair_fields.extend([f"{slug}_depth_rel_error", f"{slug}_coverage"])
    clip_fields = ["seq", "group", "stride", "base", "method",
                   "depth_rel_error_mean", "reprojection_coverage_mean",
                   "common_valid_ratio_mean", "n_error_pairs", "no_overlap_pairs",
                   "solver_success"]
    for direction in ("forward", "reverse"):
        clip_fields.extend([f"{direction}_depth_rel_error_mean",
                            f"{direction}_reprojection_coverage_mean",
                            f"{direction}_common_valid_ratio_mean",
                            f"{direction}_n_error_pairs",
                            f"{direction}_no_overlap_pairs"])
    w5.write_csv_atomic(os.path.join(args.out_dir, "cloud_per_pair.csv"),
                        all_pair_rows, pair_fields)
    w5.write_csv_atomic(os.path.join(args.out_dir, "cloud_per_clip.csv"),
                        all_clip_rows, clip_fields)
    methods, comparisons = aggregate_clip_rows(all_clip_rows)
    lookup = {(row["seq"], row["group"], row["stride"], row["base"], row["method"]): row
              for row in all_clip_rows}
    keys = sorted(clouds_by_key)
    absolute = max(keys, key=lambda key: lookup[key + ("PG0",)]["depth_rel_error_mean"])
    relative = []
    for key in keys:
        current = lookup[key + ("PG0",)]["depth_rel_error_mean"]
        baseline = lookup[key + ("B2_equal",)]["depth_rel_error_mean"]
        if current is not None and baseline is not None:
            relative.append((current - baseline, key))
    typical = keys[0]
    if relative:
        deltas = np.asarray([delta for delta, _ in relative])
        typical = relative[int(np.argmin(np.abs(deltas - np.median(deltas))))][1]
    degradation = max(relative)[1] if relative else keys[0]
    clip_rows_for = lambda key: [row for row in all_clip_rows
                                 if (row["seq"], row["group"], row["stride"], row["base"]) == key]
    typical_path = os.path.join(args.out_dir, "cloud_typical.png")
    plot_comparison(typical_path, typical, clouds_by_key[typical], limits_by_key[typical],
                    clip_rows_for(typical))
    absolute_path = os.path.join(args.out_dir, "cloud_local_absolute_worst.png")
    degradation_path = os.path.join(args.out_dir, "cloud_local_relative_worst.png")
    plot_local_zoom(absolute_path, absolute, clouds_by_key[absolute], limits_by_key[absolute],
                    clip_rows_for(absolute), args.zoom_frac)
    plot_local_zoom(degradation_path, degradation, clouds_by_key[degradation],
                    limits_by_key[degradation], clip_rows_for(degradation), args.zoom_frac)
    ply_path = os.path.join(args.out_dir, "example_cloud.ply")
    write_ply(ply_path, *clouds_by_key[typical]["B2_equal"])
    output = {
        "n_clips": len(clips), "n_windows": len(records), "n_directed_pairs_per_clip": 22,
        "source_priority": SOURCE_PRIORITY, "confidence_threshold": args.confidence_threshold,
        "common_pixel_min": MIN_COMMON_PIXELS, "noise_scales": noise_scales,
        "noise_scales_source": os.path.abspath(args.noise_scales),
        "solver": args.solver, "max_nfev": args.max_nfev, "tol": args.tol,
        "methods": methods, "comparisons": comparisons,
        "by_stride": breakdown(all_clip_rows, "stride"),
        "by_seq": breakdown(all_clip_rows, "seq"),
        "clips": [{"seq": key[0], "group": key[1], "stride": key[2], "base": key[3]}
                  for key in keys],
        "typical": {"key": typical, "rule": "PG0-B2 片段误差差最接近中位数"},
        "absolute_worst": {"key": absolute, "rule": "PG0 片段平均误差最大"},
        "relative_worst": {"key": degradation, "rule": "PG0-B2 片段误差差最大"},
        "coordinate_unit": "各片段 B2 相邻步长中位数=1；点云未使用 GT Sim(3) 对齐",
        "evidence_boundary": "仅评价同源预测的跨视图一致性与覆盖率，不代表绝对三维精度",
        "plots": [os.path.basename(typical_path), os.path.basename(absolute_path),
                  os.path.basename(degradation_path)],
        "example_ply": os.path.basename(ply_path),
    }
    if args.gt_diagnostic:
        gt_list = [clip_key_rows[key] for key in sorted(clip_key_rows)]
        gt_fields = ["seq", "group", "stride", "base", "gt_scale", "b2_step_unit"]
        for direction in ("forward", "reverse"):
            for method in GT_METHODS:
                slug = SLUG[method]
                gt_fields.extend([f"{direction}_{slug}_depth_rel_error",
                                  f"{direction}_{slug}_coverage"])
        gt_fields.append("depth_rel_error_delta_gt_minus_B2")
        w5.write_csv_atomic(os.path.join(args.out_dir, "cloud_gt_diagnostic.csv"),
                            gt_list, gt_fields)
        deltas = [row["depth_rel_error_delta_gt_minus_B2"] for row in gt_list
                  if row["depth_rel_error_delta_gt_minus_B2"] is not None]
        output["gt_diagnostic"] = {
            "n_clips": len(gt_list),
            "delta_gt_minus_B2": w5._aggregate(deltas),
            "gt_scale": w5._aggregate([row["gt_scale"] for row in gt_list]),
            "note": "GT 仅作离线诊断；同源预测深度上 GT 也可能更差，不构成严格上界",
        }
    with open(os.path.join(args.out_dir, "cloud_summary.json"), "w") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print(json.dumps({"methods": methods, "comparisons": comparisons,
                      "typical": typical, "absolute_worst": absolute,
                      "relative_worst": degradation}, indent=2, allow_nan=False))
    print(f"输出: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
