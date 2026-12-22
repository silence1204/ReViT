"""
geometry/pose.py — §2.5.1 位姿变换约定（W1 核心交付）

统一约定（实现前必须固定，四处一致）：
  T_wc ∈ SE(3)   相机系 -> 世界系,   x_w = T_wc · x_c
  T_cw = T_wc^-1 世界系 -> 相机系 (extrinsic, OpenCV 约定)

与 VGGT 接口：
  VGGT 原生输出 T_cw (camera-from-world) [S,3,4]
    -> 位姿图:  T_wc,i = inv(T_cw,i)
    -> BA 投影: 仍用 T_cw,i
    -> 二者严格互逆，禁止混用

相对位姿观测 (i -> j, Camera i 系下):
  Z_ij = T_wc,i^-1 · T_wc,j
  恒等式校验: T_wc,i · Z_ij = T_wc,j   (实现后先跑这条断言)

扰动方向: 左乘  T_wc,i <- Exp(delta_i^) · T_wc,i
"""
import numpy as np


def to_4x4(T):
    """[...,3,4] -> [...,4,4] 齐次矩阵。"""
    T = np.asarray(T, dtype=np.float64)
    if T.shape[-2:] == (4, 4):
        return T
    bottom = np.zeros(T.shape[:-2] + (1, 4), dtype=np.float64)
    bottom[..., 0, 3] = 1.0
    return np.concatenate([T, bottom], axis=-2)


def inv_se3(T):
    """SE(3) 逆（齐次 4x4）。R,t 形式: inv = [R^T, -R^T t; 0,1]。"""
    T = to_4x4(T)
    R = T[..., :3, :3]
    t = T[..., :3, 3:]
    Rt = np.swapaxes(R, -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3:] = -Rt @ t
    out[..., 3, 3] = 1.0
    return out


def vggt_tcw_to_twc(T_cw):
    """VGGT 原生 T_cw [S,3,4] -> T_wc [S,4,4]。位姿图与参考系对齐用。"""
    return inv_se3(to_4x4(T_cw))


def relative_pose(T_wc_i, T_wc_j):
    """Z_ij = T_wc,i^-1 · T_wc,j  (Camera i 系下, i->j 的变换)。"""
    return inv_se3(to_4x4(T_wc_i)) @ to_4x4(T_wc_j)


def assert_identity(T_wc_i, T_wc_j, tol=1e-6):
    """§2.5.1 恒等式: T_wc,i · Z_ij = T_wc,j。返回最大残差。"""
    Zi = relative_pose(T_wc_i, T_wc_j)
    pred = to_4x4(T_wc_i) @ Zi
    gt = to_4x4(T_wc_j)
    err = np.abs(pred - gt).max()
    assert err < tol, f"恒等式失败: max|T_wc,i·Z_ij - T_wc,j| = {err:.2e} > {tol}"
    return err


def so3_log(R):
    """旋转矩阵 -> 轴角 (3,)。向量形式 Log(R)。"""
    R = np.asarray(R, dtype=np.float64)
    cos_theta = (np.trace(R) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    vee = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ])
    if theta < 1e-3:
        return 0.5 * vee
    ln = (theta / (2.0 * np.sin(theta))) * vee
    return ln


def se3_log(T):
    """SE(3) -> R^6: [omega(3,); v(3,)] (左乘扰动约定)。"""
    T = to_4x4(T)
    R = T[:3, :3]
    t = T[:3, 3]
    omega = so3_log(R)
    theta = np.linalg.norm(omega)
    if theta < 1e-10:
        V_inv = np.eye(3) - 0.5 * skew(omega)
    else:
        omega_n = omega / theta
        V_inv = (np.eye(3) - 0.5 * skew(omega)
                 + (1.0 / theta - 1.0 / (2.0 * np.tan(theta / 2.0))) / theta
                 * skew(omega) @ skew(omega))
    v = V_inv @ t
    return np.concatenate([omega, v])


def skew(w):
    w = np.asarray(w).reshape(3)
    return np.array([[0, -w[2], w[1]],
                     [w[2], 0, -w[0]],
                     [-w[1], w[0], 0]])


def pose_graph_residual(T_wc_i, T_wc_j, Z_ij_obs):
    """
    位姿图残差 r_ij = Log(Z_obs^-1 · T_wc,i^-1 · T_wc,j)∨  (R^6)。
    当前预测相对位姿 = T_wc,i^-1 · T_wc,j；与观测 Z_ij_obs 之差。
    """
    pred = inv_se3(to_4x4(T_wc_i)) @ to_4x4(T_wc_j)
    err = inv_se3(to_4x4(Z_ij_obs)) @ pred
    return se3_log(err)
