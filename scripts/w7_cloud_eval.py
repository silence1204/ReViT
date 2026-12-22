"""w7：同源深度下仅改变 B0/B2/PG0 位姿的跨视图一致性与点云对照。"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.pose import inv_se3
from geometry.window_scale import sync_window_scale
import scripts.w4_edge_scoring as w4
import scripts.w5_trajectory_fusion as w5
import scripts.w6_pose_graph as w6

METHODS = ("B0_fixed", "B2_equal", "PG0")
SLUG = {"B0_fixed": "B0", "B2_equal": "B2", "PG0": "PG0"}
SOURCE_PRIORITY = (2, 0, 4)
MIN_COMMON_PIXELS = 32


def clip_name(key):
    return f"{key[0]}__g{key[1]}_s{key[2]}"


def load_clip_windows(records):
    grouped = defaultdict(dict)
    for record in records:
        key = (record["seq"], int(record["group"]), int(record["stride"]),
               int(record["base_idx"]))
        offset = int(record["offset"])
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
    if len(grouped) != 6 or any(set(windows) != {0, 2, 4} for windows in grouped.values()):
        raise ValueError(f"需要6段各3窗，实际{len(grouped)}段")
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
        })
    return frames, source_offsets


def direction_metrics(frames, a, b, trajectories):
    source = frames[a]
    target = frames[b]
    n = source["source_valid_n"]
    K = target["K"]
    height, width = target["depth"].shape
    projected = {}
    for method, trajectory in trajectories.items():
        T_wc = trajectory
        T_cw = inv_se3(T_wc)
        relative = T_cw[b] @ T_wc[a]
        cam = source["cam"] @ relative[:3, :3].T + relative[:3, 3]
        z = cam[:, 2]
        safe_z = np.where(np.abs(z) > 1e-12, z, 1e-12)
        u = K[0, 0] * cam[:, 0] / safe_z + K[0, 2]
        v = K[1, 1] * cam[:, 1] / safe_z + K[1, 2]
        geometry_valid = (np.isfinite(z) & (z > 1e-6) & np.isfinite(u) & np.isfinite(v)
                          & (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1))
        sampled = np.full(n, np.nan, dtype=np.float64)
        valid = geometry_valid.copy()
        if geometry_valid.any():
            ui = np.clip(np.round(u[geometry_valid]).astype(int), 0, width - 1)
            vi = np.clip(np.round(v[geometry_valid]).astype(int), 0, height - 1)
            target_depth = target["depth"][vi, ui]
            target_valid = np.isfinite(target_depth) & (target_depth > 1e-6)
            indices = np.flatnonzero(geometry_valid)
            sampled[indices] = target_depth
            valid[indices] &= target_valid
        projected[method] = {"z": z, "sampled": sampled, "valid": valid}
    common = np.logical_and.reduce([projected[method]["valid"] for method in METHODS])
    common_n = int(common.sum())
    row = {"source_valid_px": n, "common_valid_px": common_n,
           "common_valid_ratio": common_n / n if n else None,
           "no_overlap": int(common_n < MIN_COMMON_PIXELS)}
    for method in METHODS:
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


def plot_comparison(path, key, clouds, limits, clip_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(18, 6))
    lower, upper = limits
    for index, method in enumerate(METHODS, 1):
        points, colors = clouds[method]
        if len(points) > 30000:
            selected = np.linspace(0, len(points) - 1, 30000, dtype=int)
            points, colors = points[selected], colors[selected]
        ax = fig.add_subplot(1, 3, index, projection="3d")
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=1, linewidths=0)
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])
        ax.set_zlim(lower[2], upper[2])
        ax.set_box_aspect(np.maximum(upper - lower, 1e-6))
        ax.view_init(elev=25, azim=-60)
        row = next(r for r in clip_rows if r["method"] == method)
        ax.set_title(f"{method}\nerror={row['depth_rel_error_mean']:.4f}, "
                     f"coverage={row['reprojection_coverage_mean']:.3f}")
        ax.set_xlabel("X (B2 step)")
        ax.set_ylabel("Y (B2 step)")
        ax.set_zlabel("Z (B2 step)")
    fig.suptitle(f"{key[0]} group {key[1]} stride {key[2]}; shared depth/K/RGB/mask")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def aggregate_clip_rows(rows):
    methods = {}
    for method in METHODS:
        subset = [row for row in rows if row["method"] == method]
        methods[method] = {
            "n_clips": len(subset),
            "depth_rel_error": w5._aggregate([row["depth_rel_error_mean"] for row in subset]),
            "reprojection_coverage": w5._aggregate(
                [row["reprojection_coverage_mean"] for row in subset]),
            "common_valid_ratio": w5._aggregate([row["common_valid_ratio_mean"] for row in subset]),
        }
    comparisons = {}
    for name, method, reference in (("PG0_minus_B2", "PG0", "B2_equal"),
                                    ("B2_minus_B0", "B2_equal", "B0_fixed")):
        lookup = {(row["seq"], row["group"], row["stride"], row["base"], row["method"]): row
                  for row in rows}
        keys = sorted({key[:4] for key in lookup})
        comparisons[name] = {}
        for metric in ("depth_rel_error_mean", "reprojection_coverage_mean"):
            deltas = [lookup[key + (method,)][metric] - lookup[key + (reference,)][metric]
                      for key in keys]
            comparisons[name][metric] = {
                "mean": float(np.mean(deltas)), "median": float(np.median(deltas)),
                "n": len(deltas),
            }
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
    args = ap.parse_args()
    with open(args.cloud_manifest) as f:
        records = json.load(f)
    with open(args.noise_scales) as f:
        saved = json.load(f)
    noise_scales = saved.get("noise_scales", saved)
    clips = load_clip_windows(records)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "trajectories"), exist_ok=True)
    all_pair_rows, all_clip_rows = [], []
    clouds_by_key, limits_by_key = {}, {}
    for key in sorted(clips):
        windows = clips[key]
        raw = {offset: {"offset": offset, "frame_idxs": window["frame_idxs"],
                        "T_wc": window["T_wc"]}
               for offset, window in windows.items()}
        graph = w6.build_graph(raw)
        scale = sync_window_scale(list(raw.values()), ref_offset=w4.REF_OFFSET)
        window_scales = {offset: (1.0 if offset == w4.REF_OFFSET else scale["scale"][offset])
                         for offset in (0, 2, 4)}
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
        trajectory_path = os.path.join(args.out_dir, "trajectories", clip_name(key) + ".npz")
        with open(trajectory_path, "wb") as f:
            np.savez_compressed(
                f, nodes=np.asarray(graph["nodes"]), methods=np.asarray(METHODS),
                T_wc=np.stack([trajectories[method] for method in METHODS]),
                window_offsets=np.asarray((0, 2, 4)),
                window_scales=np.asarray([window_scales[o] for o in (0, 2, 4)]),
                source_offsets=np.asarray(source_offsets), b2_step_unit=graph["trans_norm"],
                solver_success=np.asarray(solved["success"]), solver_status=np.asarray(solved["status"]))
        pair_rows = []
        for a in range(11):
            b = a + 1
            for source, target in ((a, b), (b, a)):
                row = direction_metrics(frames, source, target, trajectories)
                row.update({"seq": key[0], "group": key[1], "stride": key[2], "base": key[3],
                            "i": graph["nodes"][source], "j": graph["nodes"][target]})
                pair_rows.append(row)
        all_pair_rows.extend(pair_rows)
        for method in METHODS:
            slug = SLUG[method]
            errors = [row[f"{slug}_depth_rel_error"] for row in pair_rows
                      if row[f"{slug}_depth_rel_error"] is not None]
            all_clip_rows.append({
                "seq": key[0], "group": key[1], "stride": key[2], "base": key[3], "method": method,
                "depth_rel_error_mean": float(np.mean(errors)) if errors else None,
                "reprojection_coverage_mean": float(np.mean(
                    [row[f"{slug}_coverage"] for row in pair_rows
                     if row[f"{slug}_coverage"] is not None])),
                "common_valid_ratio_mean": float(np.mean(
                    [row["common_valid_ratio"] for row in pair_rows
                     if row["common_valid_ratio"] is not None])),
                "n_error_pairs": len(errors), "no_overlap_pairs": sum(row["no_overlap"] for row in pair_rows),
                "solver_success": solved["success"] if method == "PG0" else None,
            })
        clouds, limits, _ = prepare_clouds(frames, trajectories, graph["trans_norm"])
        clouds_by_key[key], limits_by_key[key] = clouds, limits
        print(f"完成 {clip_name(key)}; PG0 success={solved['success']}", flush=True)

    pair_fields = ["seq", "group", "stride", "base", "i", "j", "source_valid_px",
                   "common_valid_px", "common_valid_ratio", "no_overlap"]
    for method in METHODS:
        slug = SLUG[method]
        pair_fields.extend([f"{slug}_depth_rel_error", f"{slug}_coverage"])
    clip_fields = ["seq", "group", "stride", "base", "method", "depth_rel_error_mean",
                   "reprojection_coverage_mean", "common_valid_ratio_mean", "n_error_pairs",
                   "no_overlap_pairs", "solver_success"]
    w5.write_csv_atomic(os.path.join(args.out_dir, "cloud_per_pair.csv"), all_pair_rows, pair_fields)
    w5.write_csv_atomic(os.path.join(args.out_dir, "cloud_per_clip.csv"), all_clip_rows, clip_fields)
    methods, comparisons = aggregate_clip_rows(all_clip_rows)
    lookup = {(row["seq"], row["group"], row["stride"], row["base"], row["method"]): row
              for row in all_clip_rows}
    keys = sorted(clouds_by_key)
    deltas = np.asarray([lookup[key + ("PG0",)]["depth_rel_error_mean"]
                         - lookup[key + ("B2_equal",)]["depth_rel_error_mean"] for key in keys])
    typical = keys[int(np.argmin(np.abs(deltas - np.median(deltas))))]
    failure = max(keys, key=lambda key: lookup[key + ("PG0",)]["depth_rel_error_mean"])
    typical_path = os.path.join(args.out_dir, "cloud_typical.png")
    failure_path = os.path.join(args.out_dir, "cloud_failure.png")
    typical_rows = [row for row in all_clip_rows
                    if (row["seq"], row["group"], row["stride"], row["base"]) == typical]
    failure_rows = [row for row in all_clip_rows
                    if (row["seq"], row["group"], row["stride"], row["base"]) == failure]
    plot_comparison(typical_path, typical, clouds_by_key[typical], limits_by_key[typical], typical_rows)
    plot_comparison(failure_path, failure, clouds_by_key[failure], limits_by_key[failure], failure_rows)
    ply_path = os.path.join(args.out_dir, "example_cloud.ply")
    write_ply(ply_path, *clouds_by_key[typical]["B2_equal"])
    output = {
        "n_clips": len(clips), "n_windows": len(records), "n_directed_pairs_per_clip": 22,
        "source_priority": SOURCE_PRIORITY, "confidence_threshold": args.confidence_threshold,
        "common_pixel_min": MIN_COMMON_PIXELS, "noise_scales": noise_scales,
        "noise_scales_source": os.path.abspath(args.noise_scales),
        "solver": args.solver, "max_nfev": args.max_nfev, "tol": args.tol,
        "methods": methods, "comparisons": comparisons,
        "typical": {"key": typical, "rule": "PG0-B2片段误差差最接近中位数"},
        "failure": {"key": failure, "rule": "PG0片段平均误差最大"},
        "coordinate_unit": "各片段B2相邻步长中位数=1；未使用GT Sim(3)对齐点云",
        "evidence_boundary": "仅评价同源预测的跨视图一致性与覆盖率，不代表绝对三维精度",
        "plots": [os.path.basename(typical_path), os.path.basename(failure_path)],
        "example_ply": os.path.basename(ply_path),
    }
    with open(os.path.join(args.out_dir, "cloud_summary.json"), "w") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print(json.dumps({"methods": methods, "comparisons": comparisons,
                      "typical": typical, "failure": failure}, indent=2, allow_nan=False))
    print(f"输出: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
