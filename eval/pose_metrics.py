"""
eval/pose_metrics.py — 统一 ATE / RPE 指标（P0 修复版）

修复点:
  - RPE 平移使用 Sim(3) 对齐的尺度 s 校正（VGGT 非米制）
  - RPE 平移用向量差 norm，而不是仅比位移长度（保留方向误差）
  - 同时输出平移方向角误差
"""
import numpy as np
from geometry.pose import to_4x4, inv_se3, relative_pose


def rot_deg(R1, R2):
    R1 = np.asarray(R1, dtype=np.float64)
    R2 = np.asarray(R2, dtype=np.float64)
    R = R1.T @ R2
    vee = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ])
    sin_theta = 0.5 * np.linalg.norm(vee)
    cos_theta = (np.trace(R) - 1) / 2
    return float(np.degrees(np.arctan2(sin_theta, cos_theta)))


def compute_ate(pred_xyz, gt_xyz, umeyama_align):
    """
    Sim(3) 对齐后的 ATE。返回 (ate_rmse, R, t, s)。
    s 需传给 RPE 做尺度校正。
    """
    pred_aligned, (R, t, s) = umeyama_align(pred_xyz, gt_xyz, with_scale=True)
    err = np.linalg.norm(pred_aligned - gt_xyz, axis=1)
    return float(np.sqrt((err ** 2).mean())), (R, t, s), pred_aligned


def compute_rpe(T_wc_pred, T_wc_gt, scale):
    """
    尺度校正后的 RPE（相对位姿误差）。
    pred 平移乘 scale（来自离线 Sim3 对齐），平移误差用向量 norm（含方向）。
    返回: (rot_deg_arr, trans_vec_err_arr, trans_angle_err_deg_arr)
    """
    rot_e, trans_e, ang_e = [], [], []
    for i in range(1, len(T_wc_pred)):
        Zp = relative_pose(T_wc_pred[i - 1], T_wc_pred[i])
        Zg = relative_pose(T_wc_gt[i - 1], T_wc_gt[i])
        # 旋转
        rot_e.append(rot_deg(Zp[:3, :3], Zg[:3, :3]))
        # 平移向量（尺度校正）
        tp = scale * Zp[:3, 3]
        tg = Zg[:3, 3]
        trans_e.append(float(np.linalg.norm(tp - tg)))
        # 平移方向角（无效样本记 NaN，避免把"无法评价"当作"完全正确"）
        n1, n2 = np.linalg.norm(tp), np.linalg.norm(tg)
        if n1 > 1e-9 and n2 > 1e-9:
            cosang = np.clip(np.dot(tp, tg) / (n1 * n2), -1, 1)
            ang_e.append(float(np.degrees(np.arccos(cosang))))
        else:
            ang_e.append(np.nan)
    return np.array(rot_e), np.array(trans_e), np.array(ang_e)
