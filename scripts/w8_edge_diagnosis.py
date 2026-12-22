"""w8：三个难例片段的逐边诊断与旋转/平移替换对照。GT 仅用于诊断。"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.pose_metrics import rot_deg
from geometry.boreas_gt import load_camera_poses, umeyama_align
from geometry.pose import inv_se3
from geometry.window_scale import sync_window_scale
import scripts.w4_edge_scoring as w4
import scripts.w5_trajectory_fusion as w5
import scripts.w6_pose_graph as w6

CASES = (("boreas-2021-02-02-14-07", 8, 20),
         ("boreas-2021-02-02-14-07", 16, 20),
         ("boreas-2021-03-02-13-38", 16, 20))
METHODS = ("B0_fixed", "B2_equal")
SLUG = {"B0_fixed": "B0", "B2_equal": "B2"}
REPLACEMENTS = (("B2_rot_B0", "B0_fixed", "B2_equal"),
                ("B2_trans_B0", "B2_equal", "B0_fixed"))
ROT_DIVERGE_DEG = 2.0


def pick_case(clips, seq, group, stride):
    hits = [key for key in clips if key[0] == seq and key[1] == group and key[2] == stride]
    if len(hits) != 1:
        raise ValueError(f"{seq} g{group} s{stride} 命中 {len(hits)} 段")
    return hits[0]


def unit_rotation_error(pred, gt, R_align):
    return rot_deg(R_align @ pred, gt)


def direction_deg(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm <= 1e-12:
        return None
    cos = float(np.clip(np.dot(a, b) / norm, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def chain(edge_poses, nodes):
    T = np.eye(4)
    trajectory = [T.copy()]
    for Z in edge_poses:
        T = T @ Z
        trajectory.append(T.copy())
    return np.stack(trajectory)


def replacement_edge(edge_map, edge, rot_method, trans_method):
    rot_src = w5.select_pose(edge_map[edge], rot_method)
    trans_src = w5.select_pose(edge_map[edge], trans_method)
    Z = np.eye(4)
    Z[:3, :3] = rot_src[:3, :3]
    Z[:3, 3] = trans_src[:3, 3]
    return Z


def divergence_points(nodes, step_rot, step_trans, rot_curve, pos_curve):
    """按步进边定位明显偏离。

    位置残差为整段轨迹 Sim(3) 对齐后的逐帧偏差，旋转残差使用同一对齐的全局旋转；
    阈值只作用于单步旋转误差，不把整段对齐残差当作偏离。
    """
    step_rot = np.asarray(step_rot, dtype=np.float64)
    step_trans = np.asarray(step_trans, dtype=np.float64)
    worst_rot = int(np.argmax(step_rot))
    worst_trans = int(np.argmax(step_trans))
    over = [k for k, value in enumerate(step_rot) if value > ROT_DIVERGE_DEG]
    return {
        "max_step_rotation": {"edge_index": worst_rot,
                              "frames": [int(nodes[worst_rot]), int(nodes[worst_rot + 1])],
                              "rot_err_deg": float(step_rot[worst_rot])},
        "max_step_translation": {"edge_index": worst_trans,
                                 "frames": [int(nodes[worst_trans]), int(nodes[worst_trans + 1])],
                                 "trans_err_m": float(step_trans[worst_trans])},
        "first_step_rotation_over_threshold": (
            {"edge_index": over[0],
             "frames": [int(nodes[over[0]]), int(nodes[over[0] + 1])],
             "rot_err_deg": float(step_rot[over[0]])} if over else None),
        "step_rotation_threshold_deg": ROT_DIVERGE_DEG,
        "final_position_residual_m": float(pos_curve[-1]),
        "final_rotation_residual_deg": float(rot_curve[-1]),
        "rule": "阈值仅指单步旋转 > 2°；位置与旋转残差均为整段 Sim(3) 对齐后的逐帧量",
    }


def diagnose(clips, key):
    windows = clips[key]
    raw = {offset: {"offset": offset, "frame_idxs": w["frame_idxs"], "T_wc": w["T_wc"]}
           for offset, w in windows.items()}
    graph = w6.build_graph(raw)
    nodes = graph["nodes"]
    scale = sync_window_scale([raw[o] for o in sorted(raw)], ref_offset=w4.REF_OFFSET)
    edge_map = defaultdict(list)
    for obs in graph["observations"]:
        if obs["kind"] == "adj":
            edge_map[(obs["i"], obs["j"])].append({"offset": obs["offset"], "_Z": obs["Z"]})
    edges = sorted(edge_map)
    if len(edges) != 11:
        raise ValueError(f"{key} 相邻边 {len(edges)} 条")

    path = f"{w5.SEQ_DIR}/{key[0]}/applanix/camera_poses.csv"
    _, T_wc_gt = load_camera_poses(path)
    T0_inv = inv_se3(T_wc_gt[nodes[0]])
    gt = np.stack([T0_inv @ T_wc_gt[node] for node in nodes])
    trajectories = {}
    for method in METHODS:
        trajectory, out_nodes = w5.build_trajectory(edge_map, method)
        if out_nodes != nodes:
            raise ValueError("节点顺序不一致")
        trajectories[method] = trajectory
    metrics = {method: w5.clip_metrics(trajectories[method], T_wc_gt, nodes)
               for method in METHODS}
    aligned, (R_align, t_align, s) = umeyama_align(trajectories["B2_equal"][:, :3, 3],
                                                   gt[:, :3, 3])
    s = float(np.asarray(s).reshape(-1)[0])
    aligned_cache = {method: umeyama_align(trajectories[method][:, :3, 3], gt[:, :3, 3])
                     for method in METHODS}

    rows = []
    curves = {}
    for method in METHODS:
        aligned_pos, (method_R, _, _) = aligned_cache[method]
        rot_curve = np.zeros(len(nodes))
        pos_curve = np.zeros(len(nodes))
        rot_step, trans_step = [], []
        for index, node in enumerate(nodes):
            T_pred = trajectories[method][index]
            rot_curve[index] = unit_rotation_error(T_pred[:3, :3], gt[index, :3, :3], method_R)
            pos_curve[index] = float(np.linalg.norm(aligned_pos[index] - gt[index, :3, 3]))
        for edge_index, edge in enumerate(edges):
            pred_z = w5.select_pose(edge_map[edge], method)
            gt_z = inv_se3(gt[edge_index]) @ gt[edge_index + 1]
            rot_step.append(rot_deg(pred_z[:3, :3], gt_z[:3, :3]))
            trans_step.append(float(np.linalg.norm(s * pred_z[:3, 3] - gt_z[:3, 3])))
        curves[method] = {"rotation": rot_curve.tolist(), "position": pos_curve.tolist(),
                          "step_rotation": rot_step, "step_translation": trans_step}

    for edge_index, edge in enumerate(edges):
        gt_z = inv_se3(gt[edge_index]) @ gt[edge_index + 1]
        gt_t_unit = gt_z[:3, 3] / s
        sources = sorted(edge_map[edge], key=lambda c: c["offset"])
        for cand in sources:
            Z = cand["_Z"]
            rows.append({
                "seq": key[0], "group": key[1], "stride": key[2], "base": key[3],
                "edge_index": edge_index, "i_frame": edge[0], "j_frame": edge[1],
                "source_kind": f"offset{cand['offset']}", "offset": cand["offset"],
                "n_sources": len(sources), "single_source": len(sources) == 1,
                "window_scale": float(scale["scale"].get(cand["offset"], 1.0)),
                "rot_err_deg_vs_gt": rot_deg(Z[:3, :3], gt_z[:3, :3]),
                "trans_len_pred_unit": float(np.linalg.norm(Z[:3, 3])),
                "trans_len_gt_unit": float(np.linalg.norm(gt_t_unit)),
                "trans_len_ratio": float(np.linalg.norm(Z[:3, 3]) / np.linalg.norm(gt_t_unit)),
                "trans_dir_err_deg": direction_deg(Z[:3, 3], gt_t_unit),
                "trans_vec_err_m": float(np.linalg.norm(s * Z[:3, 3] - gt_z[:3, 3])),
            })
        for method in METHODS:
            Z = w5.select_pose(edge_map[edge], method)
            rows.append({
                "seq": key[0], "group": key[1], "stride": key[2], "base": key[3],
                "edge_index": edge_index, "i_frame": edge[0], "j_frame": edge[1],
                "source_kind": SLUG[method], "offset": "",
                "n_sources": len(sources), "single_source": len(sources) == 1,
                "window_scale": "",
                "rot_err_deg_vs_gt": rot_deg(Z[:3, :3], gt_z[:3, :3]),
                "trans_len_pred_unit": float(np.linalg.norm(Z[:3, 3])),
                "trans_len_gt_unit": float(np.linalg.norm(gt_t_unit)),
                "trans_len_ratio": float(np.linalg.norm(Z[:3, 3]) / np.linalg.norm(gt_t_unit)),
                "trans_dir_err_deg": direction_deg(Z[:3, 3], gt_t_unit),
                "trans_vec_err_m": float(np.linalg.norm(s * Z[:3, 3] - gt_z[:3, 3])),
            })

    multi = [edge for edge in edges if len(edge_map[edge]) > 1]
    single = [edge for edge in edges if len(edge_map[edge]) == 1]
    share = {}
    for method in METHODS:
        method_rot = np.asarray(curves[method]["step_rotation"])
        method_trans = np.asarray(curves[method]["step_translation"])
        single_idx = [k for k, edge in enumerate(edges) if len(edge_map[edge]) == 1]
        multi_idx = [k for k, edge in enumerate(edges) if len(edge_map[edge]) > 1]
        share[method] = {
            "single_source": {"n_edges": len(single_idx),
                              "rot_err_deg_sum": float(method_rot[single_idx].sum()),
                              "trans_err_m_sum": float(method_trans[single_idx].sum())},
            "multi_source": {"n_edges": len(multi_idx),
                             "rot_err_deg_sum": float(method_rot[multi_idx].sum()),
                             "trans_err_m_sum": float(method_trans[multi_idx].sum())},
        }
    replacements = {}
    for name, rot_method, trans_method in REPLACEMENTS:
        poses = [replacement_edge(edge_map, edge, rot_method, trans_method) for edge in edges]
        trajectory = chain(poses, nodes)
        result = w5.clip_metrics(trajectory, T_wc_gt, nodes)
        result["n_replaced_edges"] = len(multi)
        replacements[name] = result
    summary = {
        "seq": key[0], "group": key[1], "stride": key[2], "base": key[3],
        "nodes": [int(v) for v in nodes],
        "n_edges": len(edges), "n_multi_source_edges": len(multi),
        "multi_source_edges": [list(edge) for edge in multi],
        "single_source_edges": [list(edge) for edge in single],
        "single_source_detail": [{"frames": [int(edge[0]), int(edge[1])],
                                  "offsets": sorted(c["offset"] for c in edge_map[edge])}
                                 for edge in single],
        "aligned_xy_m": {method: aligned_cache[method][0][:, :2].tolist()
                         for method in METHODS},
        "gt_xy_m": gt[:, :2].tolist(),
        "edge_error_share": share,
        "b2_sim3_scale": s, "b2_step_unit_m": float(graph["trans_norm"]) * s,
        "metrics": metrics, "replacements": replacements,
        "divergence": {method: divergence_points(
            nodes, curves[method]["step_rotation"], curves[method]["step_translation"],
            curves[method]["rotation"], curves[method]["position"]) for method in METHODS},
        "curves": curves,
        "gt_route_m": float(np.sum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))),
        "gt_rot_sum_deg": float(sum(rot_deg(gt[k, :3, :3], gt[k + 1, :3, :3])
                                    for k in range(len(nodes) - 1))),
    }
    return rows, summary


def plot_clip(path, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nodes = summary["nodes"]
    curves = summary["curves"]
    rows_edges = [f"{nodes[k]}→{nodes[k + 1]}" for k in range(len(nodes) - 1)]
    fig, axes = plt.subplots(3, 1, figsize=(13, 12))
    colors = {"B0_fixed": "#1f77b4", "B2_equal": "#d62728"}
    for method in METHODS:
        axes[0].plot(range(11), curves[method]["step_rotation"], "o-",
                     label=SLUG[method], color=colors[method])
        axes[1].plot(range(11), curves[method]["step_translation"], "o-",
                     label=SLUG[method], color=colors[method])
        axes[2].plot(range(12), curves[method]["position"], "o-",
                     label=SLUG[method], color=colors[method])
    axes[0].set_ylabel("edge rotation error vs GT (deg)\n(rotation compared after global alignment)")
    axes[1].set_ylabel("edge translation error (m)")
    axes[2].set_ylabel("per-frame position residual after\nsegment Sim(3) alignment (m)")
    axes[2].set_xlabel("node index (0-11)")
    axes[0].set_xticks(range(11))
    axes[0].set_xticklabels(rows_edges, rotation=45, ha="right", fontsize=8)
    axes[1].set_xticks(range(11))
    axes[1].set_xticklabels(rows_edges, rotation=45, ha="right", fontsize=8)
    axes[2].set_xticks(range(12))
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    divergence = summary["divergence"].get("B2_equal")
    if divergence:
        worst = divergence["max_step_rotation"]["edge_index"]
        axes[0].annotate(f"B2 max step rotation at {worst}\n"
                         f"{divergence['max_step_rotation']['rot_err_deg']:.2f}°",
                         xy=(worst, divergence["max_step_rotation"]["rot_err_deg"]),
                         xytext=(worst + 0.2, divergence["max_step_rotation"]["rot_err_deg"]),
                         fontsize=8, color="darkred")
        axes[2].annotate(f"final B2 position residual "
                         f"{divergence['final_position_residual_m']:.2f} m",
                         xy=(11, divergence["final_position_residual_m"]),
                         xytext=(8.4, divergence["final_position_residual_m"] * 0.75),
                         fontsize=8)
    axis_title = (f"{summary['seq']} group {summary['group']} stride {summary['stride']}; "
                  f"GT route {summary['gt_route_m']:.1f} m, GT rotation sum "
                  f"{summary['gt_rot_sum_deg']:.1f}°, B2 ATE {summary['metrics']['B2_equal']['ate']:.2f} m")
    fig.suptitle(axis_title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_trajectory(path, summary):
    """整段 Sim(3) 对齐后的俯视轨迹 + 逐帧位置残差，同尺度对比 B0/B2。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt = np.asarray(summary["gt_xy_m"])
    curves = summary["curves"]
    colors = {"B0_fixed": "#1f77b4", "B2_equal": "#d62728"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 6.5))
    handles = []
    line = left.plot(gt[:, 0], gt[:, 1], "k--", linewidth=2, label="GT")[0]
    handles.append(line)
    for method in METHODS:
        xy = np.asarray(summary["aligned_xy_m"][method])
        line = left.plot(xy[:, 0], xy[:, 1], "-o", markersize=3, linewidth=1.5,
                         color=colors[method],
                         label=f"{SLUG[method]} (ATE "
                               f"{summary['metrics'][method]['ate']:.2f} m)")[0]
        handles.append(line)
    start = left.scatter(gt[0, 0], gt[0, 1], marker="s", s=70, c="green", zorder=5,
                         label="start")
    left.set_aspect("equal", adjustable="datalim")
    left.grid(alpha=0.3)
    left.legend(handles=handles + [start], fontsize=9)
    left.set_xlabel("East (m, after segment Sim(3) alignment)")
    left.set_ylabel("North (m)")
    left.set_title("aligned trajectory (top view)")

    for method in METHODS:
        right.plot(range(12), curves[method]["position"], "-o", markersize=4,
                   color=colors[method], label=SLUG[method])
    right.set_xlabel("node index (0-11)")
    right.set_ylabel("per-frame position residual after\nsegment Sim(3) alignment (m)")
    right.grid(alpha=0.3)
    right.legend(fontsize=9)
    right.set_title("position residual growth")

    fig.suptitle(f"{summary['seq']} group {summary['group']} stride {summary['stride']}; "
                 f"GT route {summary['gt_route_m']:.1f} m")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    with open(args.manifest) as f:
        manifest = json.load(f)
    clips = w4.load_clip_windows(manifest, args.cache_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    rows, summaries = [], []
    for seq, group, stride in CASES:
        key = pick_case(clips, seq, group, stride)
        clip_rows, summary = diagnose(clips, key)
        rows.extend(clip_rows)
        summaries.append(summary)
        name = f"{key[0]}__g{key[1]}_s{key[2]}"
        plot_clip(os.path.join(args.out_dir, f"diagnosis_{name}.png"), summary)
        plot_trajectory(os.path.join(args.out_dir, f"trajectory_{name}.png"), summary)
        print(f"完成 {name}: B2 ATE {summary['metrics']['B2_equal']['ate']:.4f}, "
              f"B0 ATE {summary['metrics']['B0_fixed']['ate']:.4f}, "
              f"多来源边 {summary['n_multi_source_edges']}", flush=True)
    fields = ["seq", "group", "stride", "base", "edge_index", "i_frame", "j_frame",
              "source_kind", "offset", "n_sources", "single_source", "window_scale",
              "rot_err_deg_vs_gt", "trans_len_pred_unit", "trans_len_gt_unit",
              "trans_len_ratio", "trans_dir_err_deg", "trans_vec_err_m"]
    w5.write_csv_atomic(os.path.join(args.out_dir, "edge_diagnosis.csv"), rows, fields)
    with open(os.path.join(args.out_dir, "edge_diagnosis_summary.json"), "w") as f:
        json.dump(summaries, f, indent=2, allow_nan=False)
    print(f"输出: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
