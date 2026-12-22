"""
scripts/w6_pose_graph.py — 等权位姿图对照：PG-adj 与 PG0

直接从三个尺度同步窗口提取相对位姿，固定首帧，以 B2 相邻边累乘轨迹初始化。
PG-adj 只使用 11 个相邻物理帧对；PG0 再加入 10 个跨步物理帧对。
同一帧对的 n 个来源分别产生残差，每条残差乘 1/sqrt(n)。不使用 GT、学习权重或鲁棒核。

残差: Log(inv(Z_ij) @ inv(T_i) @ T_j)，旋转使用弧度；平移先除以该段
B2 相邻步长中位数，再除以开发集拟合的归一化跨窗分歧。噪声尺度可保存并复用。
"""
import argparse
import itertools
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.boreas_gt import load_camera_poses, umeyama_align
from geometry.pose import pose_graph_residual, relative_pose, skew
from geometry.window_scale import sync_window_scale
from eval.pose_metrics import compute_ate, rot_deg
import scripts.w4_edge_scoring as w4
import scripts.w5_trajectory_fusion as w5

METHODS = ("B0_fixed", "B2_equal", "PG-adj", "PG0")


def so3_exp(omega):
    omega = np.asarray(omega, dtype=np.float64)
    theta = float(np.linalg.norm(omega))
    Omega = skew(omega)
    if theta < 1e-8:
        a = 1.0 - theta * theta / 6.0
        b = 0.5 - theta * theta / 24.0
    else:
        a = np.sin(theta) / theta
        b = (1.0 - np.cos(theta)) / (theta * theta)
    return np.eye(3) + a * Omega + b * (Omega @ Omega)


def se3_exp(xi):
    """[omega(3), v(3)] -> SE(3)，与 geometry.pose.se3_log 的左乘约定一致。"""
    xi = np.asarray(xi, dtype=np.float64)
    omega, v = xi[:3], xi[3:]
    theta = float(np.linalg.norm(omega))
    Omega = skew(omega)
    if theta < 1e-8:
        b = 0.5 - theta * theta / 24.0
        c = 1.0 / 6.0 - theta * theta / 120.0
    else:
        b = (1.0 - np.cos(theta)) / (theta * theta)
        c = (1.0 - np.sin(theta) / theta) / (theta * theta)
    T = np.eye(4)
    T[:3, :3] = so3_exp(omega)
    T[:3, 3] = (np.eye(3) + b * Omega + c * (Omega @ Omega)) @ v
    return T


def build_graph(windows):
    """从原始三窗构造 12 节点、21 物理帧对、39 条逐来源观测。"""
    ordered = [{"offset": o, "frame_idxs": w["frame_idxs"], "T_wc": w["T_wc"]}
               for o, w in sorted(windows.items())]
    scale = sync_window_scale(ordered, ref_offset=w4.REF_OFFSET)
    if not all(scale["scale_valid"].values()):
        raise ValueError("窗口尺度同步无效")
    scaled = scale["T_wc_scaled"]
    nodes = sorted({int(i) for w in windows.values() for i in w["frame_idxs"]})
    if len(nodes) != 12:
        raise ValueError(f"需要 12 个节点，实际 {len(nodes)}")
    pos = {n: k for k, n in enumerate(nodes)}
    pairs = ([(nodes[k], nodes[k + 1], "adj") for k in range(11)] +
             [(nodes[k], nodes[k + 2], "skip") for k in range(10)])
    observations = []
    for i, j, kind in pairs:
        for offset, w in sorted(windows.items()):
            local = {int(f): k for k, f in enumerate(w["frame_idxs"])}
            if i not in local or j not in local:
                continue
            T = scaled[offset]
            observations.append({
                "i": i, "j": j, "ia": pos[i], "ib": pos[j], "kind": kind,
                "offset": int(offset),
                "Z": relative_pose(T[local[i]], T[local[j]]),
            })
    if len(observations) != 39:
        raise ValueError(f"需要 39 条逐来源观测，实际 {len(observations)}")
    by_pair = defaultdict(list)
    for obs in observations:
        by_pair[(obs["i"], obs["j"])].append(obs)
    if len(by_pair) != 21:
        raise ValueError(f"需要 21 个不同物理帧对，实际 {len(by_pair)}")
    for obs in observations:
        obs["weight"] = 1.0 / np.sqrt(len(by_pair[(obs["i"], obs["j"])]))

    edge_map = {(i, j): [{"offset": o["offset"], "_Z": o["Z"]} for o in obs]
                for (i, j), obs in by_pair.items()
                if obs[0]["kind"] == "adj"}
    init, init_nodes = w5.build_trajectory(edge_map, "B2_equal")
    if init_nodes != nodes:
        raise ValueError("B2 初始化节点顺序不一致")
    steps = np.linalg.norm(np.diff(init[:, :3, 3], axis=0), axis=1)
    trans_norm = float(np.median(steps))
    if not np.isfinite(trans_norm) or trans_norm < 1e-12:
        raise ValueError("B2 相邻步长中位数无法定标")
    return {"nodes": nodes, "observations": observations, "init": init,
            "trans_norm": trans_norm, "scale_valid": True}


def fit_noise_scales(graphs):
    """只用预测窗口之间的分歧估计一次尺度，不读取 GT。"""
    rot_samples, trans_samples = [], []
    for graph in graphs:
        by_pair = defaultdict(list)
        for obs in graph["observations"]:
            by_pair[(obs["i"], obs["j"])].append(obs)
        for observations in by_pair.values():
            for a, b in itertools.combinations(observations, 2):
                rot_samples.append(np.radians(rot_deg(a["Z"][:3, :3], b["Z"][:3, :3])))
                trans_samples.append(float(np.linalg.norm(a["Z"][:3, 3] - b["Z"][:3, 3])
                                           / graph["trans_norm"]))
    rot_positive = [x for x in rot_samples if np.isfinite(x) and x > 1e-12]
    trans_positive = [x for x in trans_samples if np.isfinite(x) and x > 1e-12]
    return {
        "rot_rad": max(float(np.median(rot_positive)), 1e-6) if rot_positive else 1.0,
        "trans_normalized": max(float(np.median(trans_positive)), 1e-6) if trans_positive else 1.0,
        "n_rotation_divergences": len(rot_positive),
        "n_translation_divergences": len(trans_positive),
        "estimator": "所有物理帧对逐来源跨窗分歧的正值中位数；不使用 GT",
    }


def optimize_pose_graph(graph, noise_scales, adjacency_only=False, max_nfev=100,
                        solver="lm", tol=1e-6):
    observations = [o for o in graph["observations"]
                    if not adjacency_only or o["kind"] == "adj"]
    initial = graph["init"]
    rot_scale = float(noise_scales["rot_rad"])
    trans_scale = graph["trans_norm"] * float(noise_scales["trans_normalized"])

    def unpack(x):
        T = np.empty_like(initial)
        T[0] = initial[0]
        for k in range(1, len(initial)):
            T[k] = se3_exp(x[6 * (k - 1):6 * k]) @ initial[k]
        return T

    def residual(x):
        T = unpack(x)
        out = np.empty(6 * len(observations), dtype=np.float64)
        for k, obs in enumerate(observations):
            r = pose_graph_residual(T[obs["ia"]], T[obs["ib"]], obs["Z"])
            r[:3] /= rot_scale
            r[3:] /= trans_scale
            out[6 * k:6 * (k + 1)] = obs["weight"] * r
        return out

    x0 = np.zeros(6 * (len(initial) - 1), dtype=np.float64)
    initial_cost = 0.5 * float(np.dot(residual(x0), residual(x0)))
    t0 = time.time()
    options = {"x_scale": "jac"} if solver == "trf" else {}
    result = least_squares(residual, x0, method=solver, loss="linear",
                           max_nfev=max_nfev, ftol=tol, xtol=tol, gtol=tol,
                           **options)
    return {
        "trajectory": unpack(result.x), "runtime_sec": time.time() - t0,
        "nfev": int(result.nfev), "cost": float(result.cost),
        "initial_cost": initial_cost, "status": int(result.status),
        "success": bool(result.success), "n_observations": len(observations),
        "solver": solver, "message": str(result.message),
    }


def _paired_summary(rows, baseline_rows, prefix):
    baseline = {(r["seq"], r["group"], r["stride"], r["base"]): r["ate"]
                for r in baseline_rows}
    paired = [(r, baseline[(r["seq"], r["group"], r["stride"], r["base"])])
              for r in rows if (r["seq"], r["group"], r["stride"], r["base"]) in baseline]
    deltas = [r["ate"] - b for r, b in paired]
    return {
        f"delta_ate_vs_{prefix}": w5._aggregate(deltas),
        f"win_rate_vs_{prefix}": float(np.mean([r["ate"] < b for r, b in paired])) if paired else None,
        f"degraded_vs_{prefix}_over_10pct": int(sum(r["ate"] > 1.1 * b for r, b in paired)),
    }


def _plot_extremes(graphs, gt_cache, trajectories, rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    candidates = [r for r in rows if r["method"] == "PG0" and r["stride"] == 20]
    if not candidates:
        return []
    selected = [("best", min(candidates, key=lambda r: r["delta_ate_vs_B2"])),
                ("worst", max(candidates, key=lambda r: r["delta_ate_vs_B2"]))]
    colors = {"B2_equal": "#2878b5", "PG-adj": "#e49b0f", "PG0": "#d1495b"}
    paths = []
    for label, case in selected:
        key = (case["seq"], case["group"], case["stride"], case["base"])
        graph = graphs[key]
        gt = np.stack([gt_cache[key[0]][n] for n in graph["nodes"]])
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.plot(gt[:, 0, 3], gt[:, 1, 3], "o--", color="#222222", linewidth=2,
                markersize=5, label="GT")
        for method in ("B2_equal", "PG-adj", "PG0"):
            traj = trajectories[(key, method)]
            ate, _, aligned = compute_ate(traj[:, :3, 3], gt[:, :3, 3], umeyama_align)
            ax.plot(aligned[:, 0], aligned[:, 1], "o-", color=colors[method],
                    linewidth=1.5, markersize=3.5, label=f"{method} (ATE {ate:.3f} m)")
        ax.set_title(f"stride 20 {label}: {key[0][-11:]} g{key[1]}\n"
                     f"PG0 delta ATE vs B2 = {case['delta_ate_vs_B2']:+.4f} m")
        ax.set_xlabel("Aligned X (m)")
        ax.set_ylabel("Aligned Y (m)")
        ax.axis("equal")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
        fig.tight_layout()
        path = os.path.join(out_dir, f"pg_stride20_{label}.png")
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--noise-scales", help="开发集保存的 JSON；留出集必须复用，不在测试集重拟合")
    ap.add_argument("--max-nfev", type=int, default=100)
    ap.add_argument("--solver", choices=("lm", "trf"), default="trf")
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.manifest) as f:
        manifest = json.load(f)
    clips = w4.load_clip_windows(manifest, args.cache_dir)
    graphs = {}
    for key, windows in sorted(clips.items()):
        try:
            graphs[key] = build_graph(windows)
        except ValueError as exc:
            print(f"跳过 {key}: {exc}")
    if not graphs:
        raise RuntimeError("没有可优化的完整三窗片段")

    if args.noise_scales:
        with open(args.noise_scales) as f:
            saved = json.load(f)
        noise_scales = saved.get("noise_scales", saved)
        noise_source = os.path.abspath(args.noise_scales)
    else:
        noise_scales = fit_noise_scales(list(graphs.values()))
        noise_source = "当前输入（仅允许开发集）"
    print(f"片段 {len(graphs)}, 噪声尺度 {noise_scales}, 来源 {noise_source}")

    gt_cache = {}
    for seq in sorted({key[0] for key in graphs}):
        gt_cache[seq] = load_camera_poses(f"{w5.SEQ_DIR}/{seq}/applanix/camera_poses.csv")[1]
    rows, trajectories = [], {}
    for key, graph in sorted(graphs.items()):
        for method in ("B0_fixed", "B2_equal"):
            t0 = time.time()
            # 相邻观测重新组织为 w5 的候选格式，B0/B2 与位姿图共享同一批输入。
            edge_map = defaultdict(list)
            for obs in graph["observations"]:
                if obs["kind"] == "adj":
                    edge_map[(obs["i"], obs["j"])].append({"offset": obs["offset"], "_Z": obs["Z"]})
            traj, nodes = w5.build_trajectory(edge_map, method)
            runtime = time.time() - t0
            metrics = w5.clip_metrics(traj, gt_cache[key[0]], nodes)
            rows.append({"seq": key[0], "group": key[1], "stride": key[2], "base": key[3],
                         "method": method, "runtime_sec": runtime, **metrics})
            trajectories[(key, method)] = traj
        for method, adjacent in (("PG-adj", True), ("PG0", False)):
            result = optimize_pose_graph(graph, noise_scales, adjacency_only=adjacent,
                                         max_nfev=args.max_nfev, solver=args.solver,
                                         tol=args.tol)
            metrics = w5.clip_metrics(result["trajectory"], gt_cache[key[0]], graph["nodes"])
            rows.append({"seq": key[0], "group": key[1], "stride": key[2], "base": key[3],
                         "method": method, "runtime_sec": result["runtime_sec"],
                         "solver_nfev": result["nfev"], "solver_cost": result["cost"],
                         "solver_initial_cost": result["initial_cost"],
                         "solver_status": result["status"], "solver_success": result["success"],
                         "solver": result["solver"], "solver_message": result["message"],
                         "n_observations": result["n_observations"], **metrics})
            trajectories[(key, method)] = result["trajectory"]
        print(f"完成 {key[0][-11:]} g{key[1]} s{key[2]}", flush=True)

    b2 = [r for r in rows if r["method"] == "B2_equal"]
    pg_adj = [r for r in rows if r["method"] == "PG-adj"]
    b2_map = {(r["seq"], r["group"], r["stride"], r["base"]): r["ate"] for r in b2}
    adj_map = {(r["seq"], r["group"], r["stride"], r["base"]): r["ate"] for r in pg_adj}
    for r in rows:
        key = (r["seq"], r["group"], r["stride"], r["base"])
        r["delta_ate_vs_B2"] = r["ate"] - b2_map[key]
        r["delta_ate_vs_PG-adj"] = r["ate"] - adj_map[key]

    methods = {}
    for method in METHODS:
        subset = [r for r in rows if r["method"] == method]
        summary = w5.summarize_method(subset, baseline=b2)
        summary["runtime_sec"] = w5._aggregate([r["runtime_sec"] for r in subset])
        summary["runtime_scope"] = ("least_squares 求解；不含构图与 B2 初始化"
                                    if method.startswith("PG") else "相邻边整理与轨迹拼接")
        summary["sim3_scale"] = w5._aggregate([r["sim3_scale"] for r in subset])
        summary.update(_paired_summary(subset, pg_adj, "PG-adj"))
        if method.startswith("PG"):
            summary["solver_success_n"] = int(sum(bool(r.get("solver_success")) for r in subset))
            summary["solver_total_n"] = len(subset)
        methods[method] = summary
    by_stride, by_seq = {}, {}
    for stride in sorted({r["stride"] for r in rows}):
        subset = [r for r in rows if r["stride"] == stride]
        by_stride[str(stride)] = {m: {**_paired_summary([r for r in subset if r["method"] == m],
                                                        b2, "B2"),
                                      "ate": w5._aggregate([r["ate"] for r in subset
                                                            if r["method"] == m])}
                                  for m in METHODS}
    for seq in sorted({r["seq"] for r in rows}):
        subset = [r for r in rows if r["seq"] == seq]
        by_seq[seq] = {m: {**_paired_summary([r for r in subset if r["method"] == m], b2, "B2"),
                           "ate": w5._aggregate([r["ate"] for r in subset if r["method"] == m])}
                       for m in METHODS}

    plots = _plot_extremes(graphs, gt_cache, trajectories, rows, args.out_dir)
    output = {
        "n_clips": len(graphs), "n_nodes": 12, "n_physical_pairs": 21,
        "n_observations_pg0": 39, "n_observations_pg_adj": 21,
        "noise_scales": noise_scales, "noise_scales_source": noise_source,
        "solver": args.solver, "max_nfev": args.max_nfev, "tol": args.tol,
        "methods": methods, "by_stride": by_stride, "by_seq": by_seq,
        "plots": [os.path.basename(p) for p in plots],
    }
    path = os.path.join(args.out_dir, "pose_graph_summary.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    os.replace(tmp, path)
    fields = ["seq", "group", "stride", "base", "method", "ate", "delta_ate_vs_B2",
              "delta_ate_vs_PG-adj", "rpe_rot", "rpe_trans", "sim3_scale", "runtime_sec",
              "solver_nfev", "solver_cost", "solver_initial_cost", "solver_status",
              "solver_success", "solver", "solver_message", "n_observations"]
    csv_path = os.path.join(args.out_dir, "pose_graph_per_clip.csv")
    w5.write_csv_atomic(csv_path, rows, fields)

    print(f"\n{'方法':<10}{'ATE均值':>10}{'ATE中位':>10}{'ATE P90':>10}"
          f"{'ΔB2均值':>11}{'ΔB2中位':>11}{'胜B2':>8}{'退化>10%':>10}"
          f"{'求解成功':>10}{'阶段耗时s':>10}")
    for method in METHODS:
        r = methods[method]
        solved = (f"{r['solver_success_n']}/{r['solver_total_n']}"
                  if method.startswith("PG") else "—")
        print(f"{method:<10}{r['ate']['mean']:>10.4f}{r['ate']['median']:>10.4f}"
              f"{r['ate']['p90']:>10.4f}{r['delta_ate_vs_B2']['mean']:>11.4f}"
              f"{r['delta_ate_vs_B2']['median']:>11.4f}{r['win_rate_vs_B2']:>8.3f}"
              f"{r['degraded_vs_B2_over_10pct']:>10}{solved:>10}{r['runtime_sec']['mean']:>10.3f}")
    print(f"输出: {path}, {csv_path}; 图表: {output['plots']}")


if __name__ == "__main__":
    main()
