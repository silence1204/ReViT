"""
signals/depth_consistency.py — 跨视图深度一致性信号（GPT P0）

对每对相邻视图 (i,j):
  1. i 视图 depth_i 反投影到世界点 P
  2. P 变换到 j 相机系, 投影到 j 图像像素 (u,v)
  3. 在 (u,v) 处采样 j 的 depth_j
  4. 计算 depth_j vs z_j 的相对误差

物理意义:
  - 几何一致时, depth_j ≈ z_j (同一 3D 点在两视图的深度应一致)
  - 不一致说明: 位姿错 / depth 估计错 / 视差大导致遮挡

输出:
  mean_depth_consistency: 平均相对误差 (越低越好)
  valid_depth_ratio: depth 一致的像素占比 (越高越好)
"""
import numpy as np


def depth_consistency_pair(depth_i, depth_j, T_cw_i, T_cw_j, K_i, K_j):
    """
    单对视图 (i,j) 的深度一致性。
    depth_i/depth_j: [H,W]
    T_cw_i/T_cw_j: [4,4]
    K_i/K_j: [3,3]
    """
    H_i, W_i = depth_i.shape
    H_j, W_j = depth_j.shape

    fx_i, fy_i = K_i[0, 0], K_i[1, 1]
    cx_i, cy_i = K_i[0, 2], K_i[1, 2]

    # i 视图反投影到世界
    u, v = np.meshgrid(np.arange(W_i), np.arange(H_i))
    z_i = depth_i
    valid_i = z_i > 1e-6
    x_i = (u - cx_i) * z_i / fx_i
    y_i = (v - cy_i) * z_i / fy_i
    cam_i = np.stack([x_i, y_i, z_i, np.ones_like(z_i)], axis=-1)  # [H,W,4]

    # 世界系 = inv(T_cw_i) @ cam_i
    T_wc_i = np.linalg.inv(T_cw_i)
    world = (T_wc_i @ cam_i.reshape(-1, 4).T).T.reshape(H_i, W_i, 4)

    # 变换到 j 相机系
    cam_j = (T_cw_j @ world.reshape(-1, 4).T).T.reshape(H_i, W_i, 4)
    z_j = cam_j[..., 2]
    valid_j = z_j > 1e-6

    # 投影到 j 像素
    fx_j, fy_j = K_j[0, 0], K_j[1, 1]
    cx_j, cy_j = K_j[0, 2], K_j[1, 2]
    u_j = fx_j * cam_j[..., 0] / (z_j + 1e-9) + cx_j
    v_j = fy_j * cam_j[..., 1] / (z_j + 1e-9) + cy_j

    in_bounds = (u_j >= 0) & (u_j < W_j - 1) & (v_j >= 0) & (v_j < H_j - 1)
    valid = valid_i & valid_j & in_bounds

    if valid.sum() < 32:
        return {"depth_consistency_error": np.nan, "valid_depth_ratio": 0.0}

    # 采样 j 的 depth_j
    ui = np.clip(np.round(u_j[valid]).astype(int), 0, W_j - 2)
    vi = np.clip(np.round(v_j[valid]).astype(int), 0, H_j - 2)
    depth_j_sampled = depth_j[vi, ui]
    z_j_valid = z_j[valid]

    # 相对误差: |depth_j - z_j| / max(z_j, depth_j)
    denom = np.maximum(z_j_valid, depth_j_sampled)
    rel_err = np.abs(depth_j_sampled - z_j_valid) / (denom + 1e-6)

    # 有效: 相对误差 < 10% 认为一致
    consistent = rel_err < 0.10

    return {
        "depth_consistency_error": float(rel_err.mean()),
        "valid_depth_ratio": float(consistent.mean()),
    }


def window_depth_consistency(pred):
    """
    对一个窗口 (8 帧) 的相邻视图对算平均深度一致性。
    pred: VGGTRunner.predict 输出 dict
    """
    from geometry.pose import to_4x4
    T_cw = pred["T_cw"]       # [S,3,4]
    K = pred["K"]             # [S,3,3]
    depth = pred["depth"][..., 0]  # [S,H,W]
    S = T_cw.shape[0]
    T_cw_4 = to_4x4(T_cw)

    errs, ratios = [], []
    for i in range(S - 1):
        r = depth_consistency_pair(depth[i], depth[i + 1], T_cw_4[i], T_cw_4[i + 1], K[i], K[i + 1])
        if not np.isnan(r["depth_consistency_error"]):
            errs.append(r["depth_consistency_error"])
            ratios.append(r["valid_depth_ratio"])

    if not errs:
        return {"mean_depth_consistency_error": np.nan, "mean_valid_depth_ratio": 0.0}

    return {
        "mean_depth_consistency_error": float(np.mean(errs)),
        "mean_valid_depth_ratio": float(np.mean(ratios)),
    }
