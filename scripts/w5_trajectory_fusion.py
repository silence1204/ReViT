"""
scripts/w5_trajectory_fusion.py — 阶段 3: B0–B4 轨迹对比

同一批片段、12 个节点、11 条相邻边。首帧设为单位位姿, 按顺序累乘相对变换
T_wc_j = T_wc_i @ Z_ij。旋转在 SO(3) 上求加权均值, 平移在尺度同步后求加权平均。

方法:
  B0 固定来源   按 offset 2 → 0 → 4 优先取可用预测
  B1 随机来源   每条边随机选择, 种子 0–19, 报告均值与标准差
  B2 等权融合   所有来源等权
  B3 硬选择     旋转、平移分别选风险最低的来源
  R  仅旋转评分 旋转用 softmax(-S_R/τ)，平移等权
  T  仅平移评分 旋转等权，平移用 softmax(-S_t/τ)
  B4 软融合     两分支分别用 softmax(-S/τ)，默认 τ=0.25
  Oracle_gt    逐边用 GT 分别选旋转和平移来源，仅估计上界，非可部署方法

评价: 每条预测轨迹单独做一次整段 Sim(3) 对齐, 报告位置 ATE RMSE 与相邻帧 RPE。
B0–B4 的评分与融合均不使用 GT；Oracle_gt 显式使用 GT，只用于诊断选优空间。
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.boreas_gt import load_camera_poses, umeyama_align
from geometry.pose import relative_pose
from eval.pose_metrics import compute_ate, compute_rpe, rot_deg
import scripts.w4_edge_scoring as w4

SEQ_DIR = "/var/tmp/ljq2/data/boreas"
FIXED_PRIORITY = (2, 0, 4)
TAU = 0.25
B1_SEEDS = range(20)
METHODS = ("B0_fixed", "B1_random", "B2_equal", "B3_select",
           "R_rot", "T_trans", "B4_soft", "Oracle_gt")
BREAKDOWN_METHODS = ("B2_equal", "R_rot", "T_trans", "B4_soft")


def _mat_to_quat(R):
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                         (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s,
                         (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
                         0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
                     (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def _quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_mean(rotations, weights):
    """SO(3) 加权均值 (四元数外积最大特征向量), 先统一符号避免 q 与 -q 抵消。"""
    quats = [_mat_to_quat(R) for R in rotations]
    ref = quats[0]
    aligned = [q if np.dot(q, ref) >= 0 else -q for q in quats]
    A = np.zeros((4, 4))
    for q, w in zip(aligned, weights):
        A += float(w) * np.outer(q, q)
    vals, vecs = np.linalg.eigh(A)
    return _quat_to_mat(vecs[:, int(np.argmax(vals))])


def _weights_from_scores(cands, key, tau):
    scores = [c.get(key) for c in cands]
    if any(s is None for s in scores):
        return np.ones(len(cands)) / len(cands)
    s = np.array([float(v) for v in scores])
    e = np.exp(-(s - s.min()) / tau)
    return e / e.sum()


def select_pose(cands, method, rng=None, tau=TAU):
    """返回该边的融合相对位姿 Z。"""
    if method == "B0_fixed":
        by_offset = {c["offset"]: c for c in cands}
        for offset in FIXED_PRIORITY:
            if offset in by_offset:
                return by_offset[offset]["_Z"]
        return cands[0]["_Z"]

    if method == "B1_random":
        return cands[int(rng.integers(len(cands)))]["_Z"]

    equal = np.ones(len(cands)) / len(cands)
    if method == "B2_equal":
        wr = wt = equal
    elif method == "R_rot":
        wr = _weights_from_scores(cands, "s_rot", tau)
        wt = equal
    elif method == "T_trans":
        wr = equal
        wt = _weights_from_scores(cands, "s_trans", tau)
    elif method == "B4_soft":
        wr = _weights_from_scores(cands, "s_rot", tau)
        wt = _weights_from_scores(cands, "s_trans", tau)
    elif method == "B3_select":
        rot_pick = min(cands, key=lambda c: (float(c["s_rot"]) if c.get("s_rot") is not None
                                             else np.inf, c["offset"]))
        trans_pick = min(cands, key=lambda c: (float(c["s_trans"]) if c.get("s_trans") is not None
                                               else np.inf, c["offset"]))
        Z = np.eye(4)
        Z[:3, :3] = rot_pick["_Z"][:3, :3]
        Z[:3, 3] = trans_pick["_Z"][:3, 3]
        return Z
    else:
        raise ValueError(f"未知方法 {method}")

    Z = np.eye(4)
    Z[:3, :3] = rot_mean([c["_Z"][:3, :3] for c in cands], wr)
    ts = np.array([c["_Z"][:3, 3] for c in cands], dtype=np.float64)
    Z[:3, 3] = (wt[:, None] * ts).sum(axis=0) / wt.sum()
    return Z


def group_edges(rows):
    """(片段, 边) -> 候选列表, 候选按 offset 稳定排序。"""
    clips = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["seq"], int(r["group"]), int(r["stride"]), int(r["base"]))
        clips[key][(int(r["i"]), int(r["j"]))].append(r)
    for key, edges in clips.items():
        for edge, cands in edges.items():
            cands.sort(key=lambda c: c["offset"])
    return clips


def build_trajectory(edge_map, method, rng=None, tau=TAU):
    """按物理顺序累乘; 返回 12 个节点的 T_wc 与节点列表。"""
    edges = sorted(edge_map.keys())
    nodes = [edges[0][0]] + [j for _, j in edges]
    T = np.eye(4)
    traj = [T.copy()]
    for edge in edges:
        Z = select_pose(edge_map[edge], method, rng=rng, tau=tau)
        T = T @ Z
        traj.append(T.copy())
    return np.stack(traj), nodes


def select_oracle_pose(cands, gt_z, scale):
    """逐边贪心 Oracle：旋转和平移分别选 GT 误差最小的来源。

    平移向量误差统一使用该片段 B2 轨迹的 Sim(3) 尺度，禁止逐边拟合尺度。
    仅用于估计上界，不是可部署方法，也不保证全局最优。
    """
    rot_pick = min(cands, key=lambda c: (
        rot_deg(c["_Z"][:3, :3], gt_z[:3, :3]), c["offset"]))
    trans_pick = min(cands, key=lambda c: (
        float(np.linalg.norm(scale * c["_Z"][:3, 3] - gt_z[:3, 3])), c["offset"]))
    Z = np.eye(4)
    Z[:3, :3] = rot_pick["_Z"][:3, :3]
    Z[:3, 3] = trans_pick["_Z"][:3, 3]
    return Z


def build_oracle_trajectory(edge_map, gt_poses):
    """用 GT 逐边选来源；平移比较尺度来自同片段 B2 轨迹的一次整段对齐。"""
    b2_traj, nodes = build_trajectory(edge_map, "B2_equal")
    gt = np.stack([gt_poses[n] for n in nodes])
    _, (_, _, scale), _ = compute_ate(
        b2_traj[:, :3, 3], gt[:, :3, 3], umeyama_align)
    scale = float(np.asarray(scale).reshape(-1)[0])

    T = np.eye(4)
    traj = [T.copy()]
    for i, j in sorted(edge_map.keys()):
        gt_z = relative_pose(gt_poses[i], gt_poses[j])
        Z = select_oracle_pose(edge_map[(i, j)], gt_z, scale)
        T = T @ Z
        traj.append(T.copy())
    return np.stack(traj), nodes


def clip_metrics(traj, gt_poses, nodes):
    gt = np.stack([gt_poses[n] for n in nodes])
    # compute_ate 返回 (ate, (R, t, s), pred_aligned)，尺度在第二个返回值里
    ate, (R, t, s), _ = compute_ate(traj[:, :3, 3], gt[:, :3, 3], umeyama_align)
    rpe_rot, rpe_trans, _ = compute_rpe(traj, gt, float(np.asarray(s).reshape(-1)[0]))
    return {
        "ate": float(ate),
        "rpe_rot": float(np.mean(rpe_rot)) if rpe_rot.size else None,
        "rpe_trans": float(np.mean(rpe_trans)) if rpe_trans.size else None,
        "sim3_scale": float(np.asarray(s).reshape(-1)[0]),
    }


def _aggregate(values):
    vals = np.array([v for v in values if v is not None], dtype=np.float64)
    if vals.size == 0:
        return {"mean": None, "median": None, "p90": None, "n": 0}
    return {
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "p90": float(np.percentile(vals, 90)),
        "n": int(vals.size),
    }


def run_method(clips, gt_cache, method, rng=None, tau=TAU):
    per_clip = []
    for key, edge_map in sorted(clips.items()):
        t0 = time.time()
        seq = key[0]
        if len(edge_map) != 11:
            continue
        if method == "Oracle_gt":
            traj, nodes = build_oracle_trajectory(edge_map, gt_cache[seq])
        else:
            traj, nodes = build_trajectory(edge_map, method, rng=rng, tau=tau)
        m = clip_metrics(traj, gt_cache[seq], nodes)
        m["runtime_sec"] = time.time() - t0
        m.update({"seq": seq, "group": key[1], "stride": key[2], "base": key[3],
                  "method": method})
        per_clip.append(m)
    return per_clip


def average_seed_runs(runs):
    """先对每个片段跨种子求均值，再进入整体统计。"""
    grouped = defaultdict(list)
    for run in runs:
        for row in run:
            key = (row["seq"], row["group"], row["stride"], row["base"])
            grouped[key].append(row)
    averaged = []
    for key, rows in sorted(grouped.items()):
        averaged.append({
            "seq": key[0], "group": key[1], "stride": key[2], "base": key[3],
            "method": "B1_random",
            "ate": float(np.mean([r["ate"] for r in rows])),
            "rpe_rot": float(np.mean([r["rpe_rot"] for r in rows
                                      if r["rpe_rot"] is not None])),
            "rpe_trans": float(np.mean([r["rpe_trans"] for r in rows
                                        if r["rpe_trans"] is not None])),
            "sim3_scale": (float(np.mean([r["sim3_scale"] for r in rows
                                         if r.get("sim3_scale") is not None]))
                           if any(r.get("sim3_scale") is not None for r in rows) else None),
            "n_seeds": len(rows),
            "runtime_sec": float(np.mean([r["runtime_sec"] for r in rows
                                          if r.get("runtime_sec") is not None]))
                           if any(r.get("runtime_sec") is not None for r in rows) else None,
        })
    return averaged


def summarize_method(per_clip, baseline=None, seeds=None):
    out = {
        "n_clips": len(per_clip),
        "ate": _aggregate([c["ate"] for c in per_clip]),
        "rpe_rot": _aggregate([c["rpe_rot"] for c in per_clip]),
        "rpe_trans": _aggregate([c["rpe_trans"] for c in per_clip]),
    }
    if baseline:
        base = {(c["seq"], c["group"], c["stride"], c["base"]): c["ate"] for c in baseline}
        paired = [(c, base[(c["seq"], c["group"], c["stride"], c["base"])])
                  for c in per_clip
                  if (c["seq"], c["group"], c["stride"], c["base"]) in base]
        deltas = [c["ate"] - b for c, b in paired]
        out["paired_n"] = len(paired)
        out["delta_ate_vs_B2"] = _aggregate(deltas)
        out["win_rate_vs_B2"] = (float(np.mean([c["ate"] < b for c, b in paired]))
                                 if paired else None)
        out["degraded_vs_B2_over_10pct"] = int(sum(c["ate"] > b * 1.1 for c, b in paired))
    if seeds is not None:
        out["seeds"] = {
            "n_seeds": len(seeds["ate"]),
            "ate_mean_std": float(np.std(seeds["ate"])),
            "ate_mean_over_seeds": float(np.mean(seeds["ate"])),
            "ate_seed_min": float(np.min(seeds["ate"])),
            "ate_seed_max": float(np.max(seeds["ate"])),
        }
    return out


def decompose_translation_error(t_pred, t_gt):
    """||t_pred-t_gt||² = (a-b)² + 2ab(1-cosθ)。"""
    t_pred = np.asarray(t_pred, dtype=np.float64)
    t_gt = np.asarray(t_gt, dtype=np.float64)
    a = float(np.linalg.norm(t_pred))
    b = float(np.linalg.norm(t_gt))
    vector_sq = float(np.linalg.norm(t_pred - t_gt) ** 2)
    length_sq = (a - b) ** 2
    if a * b > 1e-24:
        cos_theta = float(np.clip(np.dot(t_pred, t_gt) / (a * b), -1.0, 1.0))
        theta_deg = float(np.degrees(np.arccos(cos_theta)))
        direction_sq = float(2.0 * a * b * (1.0 - cos_theta))
    else:
        theta_deg = None
        direction_sq = 0.0
    return {
        "a_m": a, "b_m": b, "theta_deg": theta_deg,
        "length_sq_m2": float(length_sq),
        "direction_sq_m2": direction_sq,
        "vector_sq_m2": vector_sq,
        "identity_abs_error_m2": abs(vector_sq - length_sq - direction_sq),
    }


def build_edge_error_breakdown(clips, gt_cache, tau=TAU):
    """每个多来源物理边分别融合，平移尺度统一取自该片段 B2 的整段对齐。"""
    rows = []
    for key, edge_map in sorted(clips.items()):
        if len(edge_map) != 11:
            continue
        seq = key[0]
        b2_traj, nodes = build_trajectory(edge_map, "B2_equal", tau=tau)
        gt_traj = np.stack([gt_cache[seq][n] for n in nodes])
        _, (_, _, scale), _ = compute_ate(
            b2_traj[:, :3, 3], gt_traj[:, :3, 3], umeyama_align)
        scale = float(np.asarray(scale).reshape(-1)[0])
        for (i, j), cands in sorted(edge_map.items()):
            if len(cands) < 2:
                continue
            gt_z = relative_pose(gt_cache[seq][i], gt_cache[seq][j])
            for method in BREAKDOWN_METHODS:
                z = select_pose(cands, method, tau=tau)
                dec = decompose_translation_error(scale * z[:3, 3], gt_z[:3, 3])
                rows.append({
                    "seq": seq, "group": key[1], "stride": key[2], "base": key[3],
                    "i": i, "j": j, "method": method, "n_sources": len(cands),
                    "scale": scale,
                    "rot_err_deg": rot_deg(z[:3, :3], gt_z[:3, :3]),
                    **dec,
                })
    return rows


def summarize_edge_breakdown(rows):
    def agg(subset):
        if not subset:
            return {"n_edges": 0}
        result = {"n_edges": len(subset)}
        for key in ("length_sq_m2", "direction_sq_m2", "vector_sq_m2",
                    "identity_abs_error_m2"):
            values = [r[key] for r in subset]
            result[f"mean_{key}"] = float(np.mean(values))
            result[f"sum_{key}"] = float(np.sum(values))
        result["mean_rot_err_deg"] = float(np.mean([r["rot_err_deg"] for r in subset]))
        total = result["sum_vector_sq_m2"]
        result["length_share"] = result["sum_length_sq_m2"] / total if total > 0 else None
        result["direction_share"] = result["sum_direction_sq_m2"] / total if total > 0 else None
        return result

    return {
        "all": {m: agg([r for r in rows if r["method"] == m])
                for m in BREAKDOWN_METHODS},
        "by_stride": {
            str(stride): {m: agg([r for r in rows if r["method"] == m
                                  and r["stride"] == stride])
                          for m in BREAKDOWN_METHODS}
            for stride in sorted({r["stride"] for r in rows})
        },
        "scale_convention": "每个片段 B2 轨迹相对 GT 的一次 Sim(3) 尺度；无逐边尺度拟合",
    }


def write_csv_atomic(path, rows, fieldnames):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k))
                             for k in fieldnames})
    os.replace(tmp, path)


def plot_delta_ate(per_clip_all, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ("R_rot", "T_trans", "B4_soft")
    colors = {"R_rot": "#2878b5", "T_trans": "#d1495b", "B4_soft": "#3a9d5d"}
    strides = sorted({r["stride"] for r in per_clip_all})
    positions = {s: i for i, s in enumerate(strides)}
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for mi, method in enumerate(methods):
        for stride in strides:
            subset = sorted([r for r in per_clip_all if r["method"] == method
                             and r["stride"] == stride],
                            key=lambda r: (r["seq"], r["group"], r["base"]))
            if not subset:
                continue
            offsets = np.linspace(-0.055, 0.055, len(subset))
            x = positions[stride] + (mi - 1) * 0.22 + offsets
            y = np.array([r["delta_ate_vs_B2"] for r in subset])
            ax.scatter(x, y, s=24, alpha=0.68, color=colors[method],
                       label=method if stride == strides[0] else None)
            ax.scatter([positions[stride] + (mi - 1) * 0.22], [y.mean()],
                       marker="D", s=62, color=colors[method], edgecolor="black", zorder=4)
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xticks(range(len(strides)), [f"stride {s}" for s in strides])
    ax.set_ylabel("Delta ATE vs B2 (m)")
    ax.set_title("Per-clip ATE change (diamonds: mean)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = os.path.join(out_dir, "delta_ate_by_stride.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_stride20_extremes(clips, gt_cache, per_clip_all, out_dir, tau=TAU):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    candidates = [r for r in per_clip_all
                  if r["method"] == "T_trans" and r["stride"] == 20]
    if not candidates:
        return []
    selected = [("best", min(candidates, key=lambda r: r["delta_ate_vs_B2"])),
                ("worst", max(candidates, key=lambda r: r["delta_ate_vs_B2"]))]
    paths = []
    colors = {"GT": "#222222", "B2_equal": "#2878b5",
              "T_trans": "#d1495b", "B4_soft": "#3a9d5d"}
    for label, case in selected:
        key = (case["seq"], case["group"], case["stride"], case["base"])
        edge_map = clips[key]
        # build_trajectory 的节点顺序才是轨迹对齐依据。
        _, nodes = build_trajectory(edge_map, "B2_equal", tau=tau)
        gt = np.stack([gt_cache[case["seq"]][n] for n in nodes])
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.plot(gt[:, 0, 3], gt[:, 1, 3], "o--", color=colors["GT"],
                linewidth=2.0, markersize=5, label="GT")
        ate_text = []
        for method in ("B2_equal", "T_trans", "B4_soft"):
            traj, _ = build_trajectory(edge_map, method, tau=tau)
            ate, _, aligned = compute_ate(
                traj[:, :3, 3], gt[:, :3, 3], umeyama_align)
            ax.plot(aligned[:, 0], aligned[:, 1], "o-", color=colors[method],
                    linewidth=1.5, markersize=3.5, label=f"{method} (ATE {ate:.3f} m)")
            ate_text.append(f"{method}={ate:.4f}")
        ax.set_title(f"stride 20 {label}: {case['seq'][-11:]} g{case['group']}\n"
                     f"T delta ATE={case['delta_ate_vs_B2']:+.4f} m; " + ", ".join(ate_text))
        ax.set_xlabel("Aligned X (m)")
        ax.set_ylabel("Aligned Y (m)")
        ax.axis("equal")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
        fig.tight_layout()
        path = os.path.join(out_dir, f"trajectory_stride20_T_{label}.png")
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tau", type=float, default=TAU)
    args = ap.parse_args()

    with open(args.manifest) as f:
        manifest = json.load(f)
    os.makedirs(args.out_dir, exist_ok=True)

    clips_windows = w4.load_clip_windows(manifest, args.cache_dir)
    multi, _ = w4.build_candidates(clips_windows, min_sources=2)
    pct = w4.fit_scores(multi)                     # 百分位只在多来源候选上拟合
    rows, _ = w4.build_candidates(clips_windows, min_sources=1)
    w4.apply_scores(rows, pct)                     # 单来源边也纳入轨迹拼接

    clips = group_edges(rows)
    gt_cache = {}
    for seq in sorted({k[0] for k in clips}):
        path = f"{SEQ_DIR}/{seq}/applanix/camera_poses.csv"
        gt_cache[seq] = load_camera_poses(path)[1]

    print(f"片段 {len(clips)}, 候选 {len(rows)}, tau={args.tau}")

    results = {}
    per_clip_all = []
    timings = {}
    b1_runs = []
    for method in METHODS:
        t0 = time.time()
        if method == "B1_random":
            seed_means = []
            for seed in B1_SEEDS:
                rng = np.random.default_rng(seed)
                run = run_method(clips, gt_cache, method, rng=rng, tau=args.tau)
                seed_means.append(float(np.mean([c["ate"] for c in run])))
                b1_runs.append(run)
            per_clip = average_seed_runs(b1_runs)
            results[method] = summarize_method(
                per_clip, seeds={"ate": seed_means})
            per_clip_all.extend(per_clip)
        else:
            run = run_method(clips, gt_cache, method, tau=args.tau)
            results[method] = summarize_method(run)
            per_clip_all.extend(run)
        timings[method] = time.time() - t0

    baseline = [c for c in per_clip_all if c["method"] == "B2_equal"]
    base_ate = {(c["seq"], c["group"], c["stride"], c["base"]): c["ate"] for c in baseline}
    for row in per_clip_all:
        key = (row["seq"], row["group"], row["stride"], row["base"])
        row["delta_ate_vs_B2"] = row["ate"] - base_ate[key] if key in base_ate else None
    for method, summary in results.items():
        subset = [c for c in per_clip_all if c["method"] == method]
        paired = summarize_method(subset, baseline=baseline)
        for key in ("paired_n", "delta_ate_vs_B2", "win_rate_vs_B2",
                    "degraded_vs_B2_over_10pct"):
            summary[key] = paired.get(key)
        summary["runtime_sec"] = timings[method]
        summary["sim3_scale"] = _aggregate([c.get("sim3_scale") for c in subset])
        summary["runtime_per_clip_sec"] = _aggregate([c.get("runtime_sec") for c in subset])

    # B1 的胜率按全部种子平均, 避免只用种子 0 的偶然结果
    if b1_runs:
        wins = [c["ate"] < base_ate[(c["seq"], c["group"], c["stride"], c["base"])]
                for run in b1_runs for c in run
                if (c["seq"], c["group"], c["stride"], c["base"]) in base_ate]
        results["B1_random"]["win_rate_vs_B2"] = float(np.mean(wins))

    summary = {
        "n_clips": results["B2_equal"]["n_clips"],
        "n_nodes": 12,
        "n_edges": 11,
        "tau": args.tau,
        "methods": results,
        "b1_aggregation": "逐片段先在 20 个种子上求均值，再计算整体均值/中位数/P90；胜率分母为片段数×20",
        "b1_win_rate_denominator": results["B2_equal"]["n_clips"] * len(B1_SEEDS),
        "oracle_definition": (
            "Oracle_gt 逐边贪心：旋转取最小 GT 旋转角误差，平移取最小 GT 平移向量误差；"
            "所有候选共用该片段 B2 轨迹的一次 Sim(3) 尺度。仅估计上界，非全局最优。"
        ),
        "by_stride_ate": {},
        "by_seq_ate": {},
        "by_stride_delta_ate": {},
        "by_seq_delta_ate": {},
    }
    for stride in sorted({c["stride"] for c in per_clip_all}):
        subset = [c for c in per_clip_all if c["stride"] == stride]
        summary["by_stride_ate"][str(stride)] = {
            m: _aggregate([c["ate"] for c in subset if c["method"] == m])
            for m in METHODS
        }
        summary["by_stride_delta_ate"][str(stride)] = {
            m: _aggregate([c["delta_ate_vs_B2"] for c in subset if c["method"] == m])
            for m in METHODS
        }
    for seq in sorted({c["seq"] for c in per_clip_all}):
        subset = [c for c in per_clip_all if c["seq"] == seq]
        summary["by_seq_ate"][seq] = {
            m: _aggregate([c["ate"] for c in subset if c["method"] == m])
            for m in METHODS
        }
        summary["by_seq_delta_ate"][seq] = {
            m: _aggregate([c["delta_ate_vs_B2"] for c in subset if c["method"] == m])
            for m in METHODS
        }
    summary["b4_degraded_clips"] = results["B4_soft"]["degraded_vs_B2_over_10pct"]
    summary["degraded_examples"] = {}
    for method in ("R_rot", "T_trans", "B4_soft"):
        degraded = [c for c in per_clip_all if c["method"] == method
                    and c["ate"] > base_ate[(c["seq"], c["group"], c["stride"], c["base"])] * 1.1]
        summary["degraded_examples"][method] = [
            {"seq": c["seq"], "group": c["group"], "stride": c["stride"],
             "ate_method": c["ate"], "ate_b2": base_ate[(c["seq"], c["group"],
                                                        c["stride"], c["base"])]}
            for c in degraded[:5]
        ]

    breakdown_rows = build_edge_error_breakdown(clips, gt_cache, tau=args.tau)
    summary["edge_error_decomposition"] = summarize_edge_breakdown(breakdown_rows)
    breakdown_path = os.path.join(args.out_dir, "edge_error_breakdown.csv")
    breakdown_fields = ["seq", "group", "stride", "base", "i", "j", "method",
                        "n_sources", "scale", "rot_err_deg", "a_m", "b_m", "theta_deg",
                        "length_sq_m2", "direction_sq_m2", "vector_sq_m2",
                        "identity_abs_error_m2"]
    write_csv_atomic(breakdown_path, breakdown_rows, breakdown_fields)

    delta_plot = plot_delta_ate(per_clip_all, args.out_dir)
    trajectory_plots = plot_stride20_extremes(
        clips, gt_cache, per_clip_all, args.out_dir, tau=args.tau)
    summary["plots"] = [os.path.basename(p) for p in [delta_plot, *trajectory_plots]]

    path = os.path.join(args.out_dir, "trajectory_summary.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    os.replace(tmp, path)

    csv_path = os.path.join(args.out_dir, "trajectory_per_clip.csv")
    write_csv_atomic(csv_path, per_clip_all,
                     ["seq", "group", "stride", "base", "method", "ate",
                      "delta_ate_vs_B2", "rpe_rot", "rpe_trans", "sim3_scale",
                      "runtime_sec"])

    print("\n轨迹对比 (12 节点 / 11 边, 每条轨迹整段 Sim(3) 对齐)")
    print(f"{'方法':<12}{'片段':>6}{'ATE均值':>10}{'ATE中位':>10}{'ATE P90':>10}"
          f"{'ΔATE均值':>11}{'胜B2':>8}{'退化>10%':>10}{'耗时s':>8}")
    for method in METHODS:
        r = results[method]
        win = r.get("win_rate_vs_B2")
        delta = r["delta_ate_vs_B2"]["mean"]
        print(f"{method:<12}{r['n_clips']:>6}"
              f"{r['ate']['mean']:>10.4f}{r['ate']['median']:>10.4f}{r['ate']['p90']:>10.4f}"
              f"{delta:>11.4f}{(f'{win:.3f}' if win is not None else '—'):>8}"
              f"{r['degraded_vs_B2_over_10pct']:>10}{r['runtime_sec']:>8.1f}")

    b1 = results["B1_random"]
    print(f"\nB1 随机来源: {b1['seeds']['n_seeds']} 个种子, ATE 均值 "
          f"{b1['seeds']['ate_mean_over_seeds']:.4f} ± {b1['seeds']['ate_mean_std']:.4f} "
          f"(单种子区间 {b1['seeds']['ate_seed_min']:.4f}–{b1['seeds']['ate_seed_max']:.4f}); "
          f"胜率分母 {summary['b1_win_rate_denominator']}")

    print("\n分步长 ATE / ΔATE 均值")
    for stride, blocks in summary["by_stride_ate"].items():
        cells = "  ".join(
            f"{m.split('_')[0]} {blocks[m]['mean']:.4f}/"
            f"{summary['by_stride_delta_ate'][stride][m]['mean']:+.4f}"
            for m in ("B2_equal", "R_rot", "T_trans", "B4_soft", "Oracle_gt"))
        print(f"  stride {stride}: {cells}")
    for method in ("R_rot", "T_trans", "B4_soft"):
        print(f"\n{method} 相对 B2 退化超过 10% 的片段: "
              f"{results[method]['degraded_vs_B2_over_10pct']}/{results['B2_equal']['n_clips']}")
        for item in summary["degraded_examples"][method]:
            print(f"  {item['seq'][-11:]} g{item['group']} s{item['stride']}: "
                  f"{item['ate_method']:.4f} vs B2 {item['ate_b2']:.4f}")

    print("\n逐边误差分解 (均值, 单位 m²; 旋转单列)")
    for method, block in summary["edge_error_decomposition"]["all"].items():
        print(f"  {method:<10} length={block['mean_length_sq_m2']:.6f} "
              f"direction={block['mean_direction_sq_m2']:.6f} "
              f"vector={block['mean_vector_sq_m2']:.6f} "
              f"rot={block['mean_rot_err_deg']:.4f}°")
    print(f"输出: {path}, {csv_path}, {breakdown_path}")
    print(f"图表: {', '.join(summary['plots'])}")


if __name__ == "__main__":
    main()
