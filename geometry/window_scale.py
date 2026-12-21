"""
geometry/window_scale.py — B 组滑窗尺度同步 (T5)

问题:
  VGGT 每窗独立推理 → W0/W1/W2 各有自己的尺度 (任意单位)。
  要把三窗位姿合并到同一坐标系 (用于位姿图优化), 必须先同步尺度。

约定 (计划 3.3 节):
  - W1 为参考窗 (中间窗, 索引 offset=2)
  - 共享帧: 同一 clip 的三窗共享物理帧 4/5/6/7 (W0 索引 4-7, W1 索引 2-5, W2 索引 0-3)
  - 对每个共享物理帧 k, 计算相邻 (k, k+1) 平移长度比
      s_ij = ||t_W1(k→k+1)|| / ||t_Wx(k→k+1)||
    其中 x ∈ {0, 2}
  - 取 median 作为尺度系数 s_x (稳健, 抗一两个退化对)
  - 把 Wx 的所有平移乘以 s_x, 旋转不变

严格禁止:
  - 不读 GT 位姿
  - 不用全局 Sim3 对齐 (那是评估时才用的)
  - 不用深度反投影算尺度 (深度未启用)

输出:
  scale_w0, scale_w2 (相对 W1 的尺度系数); 同步后的 T_wc_w0_scaled, T_wc_w2_scaled
"""
import numpy as np


def _shared_pairs_lengths(T_wc_w, frame_idxs_w, shared_phys_pairs):
    """
    对给定窗口, 返回每个共享物理帧对 (a,b) 的平移长度。

    T_wc_w: [S,4,4] 该窗口的世界系位姿
    frame_idxs_w: [S] 该窗口每帧的物理索引
    shared_phys_pairs: list[(a,b)] 共享物理对

    Returns:
        dict {(a,b): float} 平移长度 (单位 = 窗口自身尺度)
    """
    phys_to_local = {int(p): i for i, p in enumerate(frame_idxs_w)}
    out = {}
    for a, b in shared_phys_pairs:
        if a not in phys_to_local or b not in phys_to_local:
            continue
        ia, ib = phys_to_local[a], phys_to_local[b]
        t = T_wc_w[ib, :3, 3] - T_wc_w[ia, :3, 3]
        out[(a, b)] = float(np.linalg.norm(t))
    return out


def sync_window_scale(window_results, ref_offset=2, min_pairs=2):
    """
    以 ref 窗 (默认 W1, offset=2) 为参考, 同步 W0/W2 的尺度。

    Args:
        window_results: list[dict] 长度=3, 每个含:
            "offset": int (0/2/4, 对应 W0/W1/W2)
            "frame_idxs": [8] 物理帧索引
            "T_wc": [8,4,4] float64 该窗世界系位姿 (任意尺度)
        ref_offset: 参考窗 offset, 默认 2 (W1)
        min_pairs: 至少多少对共享平移比才将 scale_valid 置真；不足时 s=1.0 且明确无效

    Returns:
        dict:
            "scale": {offset_x: float} 每个非参考窗相对参考窗的尺度系数
            "shared_pairs": list[(a,b)] 实际使用的共享物理对
            "ratios_per_pair": {offset_x: {(a,b): float}} 每对的长度比 (参考/x)
            "T_wc_scaled": {offset_x: [8,4,4]} 尺度同步后的位姿 (仅平移乘系数)
    """
    # 按 offset 索引
    by_offset = {int(w["offset"]): w for w in window_results}
    if ref_offset not in by_offset:
        raise ValueError(f"参考窗 offset={ref_offset} 不在 window_results 中")
    ref = by_offset[ref_offset]

    # 找所有窗口共享的物理帧交集
    all_idxs = [set(int(i) for i in w["frame_idxs"]) for w in window_results]
    shared_frames = set.intersection(*all_idxs)
    shared_frames = sorted(shared_frames)
    if len(shared_frames) < 2:
        return {
            "scale": {o: 1.0 for o in by_offset if o != ref_offset},
            "scale_valid": {o: False for o in by_offset if o != ref_offset},
            "n_valid_ratios": {o: 0 for o in by_offset if o != ref_offset},
            "ratio_iqr": {o: None for o in by_offset if o != ref_offset},
            "ref_offset": int(ref_offset),
            "shared_pairs": [],
            "ratios_per_pair": {},
            "T_wc_scaled": {o: np.asarray(by_offset[o]["T_wc"]) for o in by_offset},
        }

    # 共享相邻物理对 (a,b) a<b 都在共享帧内
    shared_pairs = [(shared_frames[i], shared_frames[i + 1])
                    for i in range(len(shared_frames) - 1)]

    # 各窗每个共享对的平移长度
    ref_lens = _shared_pairs_lengths(
        np.asarray(ref["T_wc"]), ref["frame_idxs"], shared_pairs
    )

    scales = {}
    scale_valid = {}
    n_valid_ratios = {}
    ratio_iqr = {}
    ratios_per_pair = {}
    T_wc_scaled = {}
    for offset, w in by_offset.items():
        if offset == ref_offset:
            T_wc_scaled[offset] = np.asarray(w["T_wc"])
            continue
        w_lens = _shared_pairs_lengths(
            np.asarray(w["T_wc"]), w["frame_idxs"], shared_pairs
        )
        # 每对的长度比 (ref / x)
        ratios = {}
        for pair in shared_pairs:
            if pair in ref_lens and pair in w_lens:
                ref_l = ref_lens[pair]
                x_l = w_lens[pair]
                if x_l > 1e-6 and ref_l > 1e-6:
                    ratios[pair] = ref_l / x_l
        ratios_per_pair[offset] = {f"{a}_{b}": r for (a, b), r in ratios.items()}

        values = list(ratios.values())
        valid = len(values) >= min_pairs
        s = float(np.median(values)) if valid else 1.0
        scales[offset] = s
        scale_valid[offset] = valid
        n_valid_ratios[offset] = len(values)
        ratio_iqr[offset] = (float(np.percentile(values, 75) - np.percentile(values, 25))
                             if values else None)

        # 仅缩放平移, 旋转不变
        T_wc = np.asarray(w["T_wc"], dtype=np.float64).copy()
        T_wc[:, :3, 3] *= s
        T_wc_scaled[offset] = T_wc

    return {
        "scale": scales,
        "scale_valid": scale_valid,
        "n_valid_ratios": n_valid_ratios,
        "ratio_iqr": ratio_iqr,
        "ref_offset": int(ref_offset),
        "shared_pairs": [list(p) for p in shared_pairs],
        "ratios_per_pair": ratios_per_pair,
        "T_wc_scaled": T_wc_scaled,
    }
