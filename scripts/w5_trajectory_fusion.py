"""
scripts/w5_trajectory_fusion.py — 阶段 3: B0–B4 轨迹对比

同一批片段、12 个节点、11 条相邻边。首帧设为单位位姿, 按顺序累乘相对变换
T_wc_j = T_wc_i @ Z_ij。旋转在 SO(3) 上求加权均值, 平移在尺度同步后求加权平均。

方法:
  B0 固定来源   按 offset 2 → 0 → 4 优先取可用预测
  B1 随机来源   每条边随机选择, 种子 0–19, 报告均值与标准差
  B2 等权融合   所有来源等权
  B3 硬选择     旋转、平移分别选风险最低的来源
  B4 软融合     两分支分别用 softmax(-S/τ), τ=0.25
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
METHODS = ("B0_fixed", "B1_random", "B2_equal", "B3_select", "B4_soft", "Oracle_gt")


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

    if method == "B2_equal":
        wr = wt = np.ones(len(cands)) / len(cands)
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


def run_method(clips, gt_cache, method, rng=None):
    per_clip = []
    for key, edge_map in sorted(clips.items()):
        seq = key[0]
        if len(edge_map) != 11:
            continue
        if method == "Oracle_gt":
            traj, nodes = build_oracle_trajectory(edge_map, gt_cache[seq])
        else:
            traj, nodes = build_trajectory(edge_map, method, rng=rng)
        m = clip_metrics(traj, gt_cache[seq], nodes)
        m.update({"seq": seq, "group": key[1], "stride": key[2], "base": key[3],
                  "method": method})
        per_clip.append(m)
    return per_clip


def summarize_method(per_clip, baseline=None, seeds=None):
    out = {
        "n_clips": len(per_clip),
        "ate": _aggregate([c["ate"] for c in per_clip]),
        "rpe_rot": _aggregate([c["rpe_rot"] for c in per_clip]),
        "rpe_trans": _aggregate([c["rpe_trans"] for c in per_clip]),
    }
    if baseline:
        base = {(c["seq"], c["group"], c["stride"], c["base"]): c["ate"] for c in baseline}
        wins = [c["ate"] < base[(c["seq"], c["group"], c["stride"], c["base"])]
                for c in per_clip
                if (c["seq"], c["group"], c["stride"], c["base"]) in base]
        out["win_rate_vs_B2"] = float(np.mean(wins)) if wins else None
    if seeds is not None:
        out["seeds"] = {
            "n_seeds": len(seeds["ate"]),
            "ate_mean_std": float(np.std(seeds["ate"])),
            "ate_mean_over_seeds": float(np.mean(seeds["ate"])),
            "ate_seed_min": float(np.min(seeds["ate"])),
            "ate_seed_max": float(np.max(seeds["ate"])),
        }
    return out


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
            seed_means, seed_runs = [], None
            for seed in B1_SEEDS:
                rng = np.random.default_rng(seed)
                run = run_method(clips, gt_cache, method, rng=rng)
                seed_means.append(float(np.mean([c["ate"] for c in run])))
                b1_runs.append(run)
                if seed == 0:
                    seed_runs = run
            results[method] = summarize_method(
                seed_runs, baseline=None, seeds={"ate": seed_means})
            per_clip_all.extend(seed_runs)
        else:
            run = run_method(clips, gt_cache, method)
            results[method] = summarize_method(run)
            per_clip_all.extend(run)
        timings[method] = time.time() - t0

    baseline = [c for c in per_clip_all if c["method"] == "B2_equal"]
    base_ate = {(c["seq"], c["group"], c["stride"], c["base"]): c["ate"] for c in baseline}
    for method, summary in results.items():
        subset = [c for c in per_clip_all if c["method"] == method]
        if method != "B2_equal":
            summary["win_rate_vs_B2"] = summarize_method(
                subset, baseline=baseline)["win_rate_vs_B2"]
        summary["runtime_sec"] = timings[method]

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
        "oracle_definition": (
            "Oracle_gt 逐边贪心：旋转取最小 GT 旋转角误差，平移取最小 GT 平移向量误差；"
            "所有候选共用该片段 B2 轨迹的一次 Sim(3) 尺度。仅估计上界，非全局最优。"
        ),
        "by_stride_ate": {},
    }
    for stride in sorted({c["stride"] for c in per_clip_all}):
        summary["by_stride_ate"][str(stride)] = {
            m: _aggregate([c["ate"] for c in per_clip_all
                           if c["method"] == m and c["stride"] == stride])
            for m in METHODS
        }
    b4_ate = {(c["seq"], c["group"], c["stride"], c["base"]): c["ate"]
              for c in per_clip_all if c["method"] == "B4_soft"}
    degraded = [k for k, v in b4_ate.items()
                if k in base_ate and v > base_ate[k] * 1.1]
    summary["b4_degraded_clips"] = len(degraded)
    summary["b4_degraded_examples"] = [
        {"seq": k[0], "group": k[1], "stride": k[2],
         "ate_b4": b4_ate[k], "ate_b2": base_ate[k]} for k in degraded[:5]]
    path = os.path.join(args.out_dir, "trajectory_summary.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    os.replace(tmp, path)

    csv_path = os.path.join(args.out_dir, "trajectory_per_clip.csv")
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seq", "group", "stride", "base",
                                               "method", "ate", "rpe_rot", "rpe_trans"])
        writer.writeheader()
        for c in per_clip_all:
            writer.writerow({k: ("" if c.get(k) is None else c[k])
                             for k in writer.fieldnames})
    os.replace(tmp, csv_path)

    print("\n轨迹对比 (12 节点 / 11 边, 每条轨迹整段 Sim(3) 对齐)")
    print(f"{'方法':<12}{'片段':>6}{'ATE均值':>10}{'ATE中位':>10}{'ATE P90':>10}"
          f"{'旋转RPE':>10}{'平移RPE':>10}{'胜B2':>8}{'耗时s':>8}")
    for method in METHODS:
        r = results[method]
        win = r.get("win_rate_vs_B2")
        print(f"{method:<12}{r['n_clips']:>6}"
              f"{r['ate']['mean']:>10.4f}{r['ate']['median']:>10.4f}{r['ate']['p90']:>10.4f}"
              f"{r['rpe_rot']['mean']:>10.4f}{r['rpe_trans']['mean']:>10.4f}"
              f"{(f'{win:.3f}' if win is not None else '—'):>8}"
              f"{r['runtime_sec']:>8.1f}")

    b1 = results["B1_random"]
    print(f"\nB1 随机来源: {b1['seeds']['n_seeds']} 个种子, ATE 均值 "
          f"{b1['seeds']['ate_mean_over_seeds']:.4f} ± {b1['seeds']['ate_mean_std']:.4f} "
          f"(单种子区间 {b1['seeds']['ate_seed_min']:.4f}–{b1['seeds']['ate_seed_max']:.4f})")

    print("\n分步长 ATE 均值")
    for stride, blocks in summary["by_stride_ate"].items():
        cells = "  ".join(f"{m.split('_')[0]} {blocks[m]['mean']:.4f}" for m in METHODS)
        print(f"  stride {stride}: {cells}")
    print(f"\nB4 相对 B2 退化超过 10% 的片段: {summary['b4_degraded_clips']}/45")
    for item in summary["b4_degraded_examples"]:
        print(f"  {item['seq'][-11:]} g{item['group']} s{item['stride']}: "
              f"B4 {item['ate_b4']:.4f} vs B2 {item['ate_b2']:.4f}")
    print(f"输出: {path}, {csv_path}")


if __name__ == "__main__":
    main()
