"""
signals/multiview_consistency.py — 多窗口位姿一致性信号（GPT P0 + B组滑窗）

核心思想:
  同一物理帧对 (i,j) 出现在多个不同的输入窗口中, VGGT 独立推理得到
  R_ij^(1), R_ij^(2), R_ij^(3)。若位姿预测稳定, 这些相对旋转应一致。

  旋转一致性误差:
    e_ij^rot = 2/(K(K-1)) * sum_{a<b} ||log((R_ij^(a))^T R_ij^(b))||

  平移方向一致性:
    类似, 比较 t_ij^(a) 的方向角差异。

B 组滑窗扩展 (T5):
  同一 clip 取 W0(0-7)/W1(2-9)/W2(4-11) 三窗, 共享 4/5/6/7 四帧。
  对共享帧对用 itertools.combinations 枚举全部 C(4,2)=6 对 (而非仅相邻 3 对),
  每个共享对在 K 个窗口中独立推理 → 一致性越差越可能是几何退化难例。

用法:
  旧接口 (相邻对):  window_group_consistency(window_results)
  新接口 (全帧对): all_pairs_consistency(window_results)
"""
import itertools
import numpy as np


def rel_pose_from_window(T_wc_i, T_wc_j):
    """从两帧世界系位姿提取相对位姿 T_ij = inv(T_wc_i) @ T_wc_j"""
    T_ij = np.linalg.inv(T_wc_i) @ T_wc_j
    return T_ij


def rot_diff(R_a, R_b):
    """两旋转矩阵的旋转角差异(度)"""
    R_err = R_a.T @ R_b
    cosang = np.clip((np.trace(R_err) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


def trans_dir_diff(t_a, t_b):
    """两平移向量的方向角差异(度)"""
    na = np.linalg.norm(t_a)
    nb = np.linalg.norm(t_b)
    if na < 1e-6 or nb < 1e-6:
        return np.nan
    cosang = np.clip(np.dot(t_a, t_b) / (na * nb), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


def pair_consistency(rel_poses):
    """
    同一物理帧对在多个窗口中的相对位姿一致性。
    rel_poses: list of [4,4] 矩阵, 每个来自不同窗口的独立推理
    返回: rot_consistency_err, trans_dir_consistency_err
    """
    K = len(rel_poses)
    if K < 2:
        return {"rot_consistency": np.nan, "trans_dir_consistency": np.nan}

    rots = [T[:3, :3] for T in rel_poses]
    trans = [T[:3, 3] for T in rel_poses]

    rot_errs = []
    trans_errs = []
    for a in range(K):
        for b in range(a + 1, K):
            rot_errs.append(rot_diff(rots[a], rots[b]))
            td = trans_dir_diff(trans[a], trans[b])
            if not np.isnan(td):
                trans_errs.append(td)

    return {
        "rot_consistency": float(np.mean(rot_errs)) if rot_errs else np.nan,
        "trans_dir_consistency": float(np.mean(trans_errs)) if trans_errs else np.nan,
    }


def window_group_consistency(window_results):
    """
    对一组共享物理帧的窗口结果, 计算每个帧对的一致性, 取平均。

    window_results: list of dict, 每个含:
      "frame_idxs": [i0,i1,...,i7]  (物理帧索引)
      "T_wc": [8,4,4]  世界系位姿

    返回:
      mean_rot_consistency: 平均旋转一致性误差(度)
      mean_trans_dir_consistency: 平均平移方向一致性误差(度)
    """
    # 收集每个物理帧对 (a,b) 在哪些窗口出现
    pair_windows = {}  # (a,b) -> list of (window_idx, T_wc_a, T_wc_b)
    for w_idx, wres in enumerate(window_results):
        idxs = wres["frame_idxs"]
        Twc = wres["T_wc"]  # [S,4,4]
        for k in range(len(idxs) - 1):
            pair = (idxs[k], idxs[k + 1])
            if pair not in pair_windows:
                pair_windows[pair] = []
            T_ij = rel_pose_from_window(Twc[k], Twc[k + 1])
            pair_windows[pair].append(T_ij)

    # 对每个出现 >=2 次的帧对计算一致性
    rot_errs, trans_errs = [], []
    for pair, rel_poses in pair_windows.items():
        if len(rel_poses) >= 2:
            r = pair_consistency(rel_poses)
            if not np.isnan(r["rot_consistency"]):
                rot_errs.append(r["rot_consistency"])
            if not np.isnan(r["trans_dir_consistency"]):
                trans_errs.append(r["trans_dir_consistency"])

    return {
        "mean_rot_consistency": float(np.mean(rot_errs)) if rot_errs else np.nan,
        "mean_trans_dir_consistency": float(np.mean(trans_errs)) if trans_errs else np.nan,
        "n_pairs_used": len(rot_errs),
    }


def all_pairs_consistency(window_results, min_overlap=2):
    """
    T5 B 组滑窗: 对窗口集合中每个物理帧对 (i,j), 枚举其在多少窗口中独立出现。
    出现 >= min_overlap 次才计入一致性 (否则统计无意义)。

    与 window_group_consistency 的区别:
      - 后者只枚举相邻对 (k, k+1)
      - 本函数用 itertools.combinations 枚举窗口内全部 C(S,2) 对,
        跨窗口聚合后只对共享 >=2 次的物理对求一致性

    Args:
        window_results: list[dict], 每个含 "frame_idxs"[S] 与 "T_wc"[S,4,4]
        min_overlap: 物理对至少在几个窗口中出现才计入

    Returns:
        mean_rot_consistency: 平均旋转一致性误差(度)
        mean_trans_dir_consistency: 平均平移方向一致性误差(度)
        n_pairs_used: 参与统计的物理对数量
        n_pairs_total: 全部物理对数量 (含出现 < min_overlap 的)
        per_pair: dict {(i,j): {"rot":..., "trans":..., "n":...}} 每个物理对的明细
    """
    # 收集每个物理对 (a,b) 在各窗口中的相对位姿
    pair_windows = {}  # (a,b) -> list of [4,4]
    for wres in window_results:
        idxs = wres["frame_idxs"]
        Twc = wres["T_wc"]  # [S,4,4]
        S = len(idxs)
        for a, b in itertools.combinations(range(S), 2):
            phys_pair = (int(idxs[a]), int(idxs[b]))
            T_ij = rel_pose_from_window(Twc[a], Twc[b])
            pair_windows.setdefault(phys_pair, []).append(T_ij)

    per_pair = {}
    rot_errs, trans_errs = [], []
    for pair, rel_poses in pair_windows.items():
        n = len(rel_poses)
        if n >= min_overlap:
            r = pair_consistency(rel_poses)
            per_pair[f"{pair[0]}_{pair[1]}"] = {
                "rot": r["rot_consistency"],
                "trans": r["trans_dir_consistency"],
                "n": n,
            }
            if not np.isnan(r["rot_consistency"]):
                rot_errs.append(r["rot_consistency"])
            if not np.isnan(r["trans_dir_consistency"]):
                trans_errs.append(r["trans_dir_consistency"])

    return {
        "mean_rot_consistency": float(np.mean(rot_errs)) if rot_errs else np.nan,
        "mean_trans_dir_consistency": float(np.mean(trans_errs)) if trans_errs else np.nan,
        "n_pairs_used": len(rot_errs),
        "n_pairs_total": len(pair_windows),
        "per_pair": per_pair,
    }
