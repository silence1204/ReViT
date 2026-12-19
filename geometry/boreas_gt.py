"""
geometry/boreas_gt.py — §3.7 Boreas GT 对齐（P0 修复版）

关键修正（依据 pyboreas 官方 utils.get_transform）：
  1. camera_poses.csv 直接给出相机传感器在 ENU 系的位姿 C_enu_camera。
     → 不再调用 imu_to_camera() 外参链（那是错误的双重应用）。
  2. 旋转约定改用官方 yawPitchRollToRot(heading, pitch, roll)，
     其 sin 符号与组合顺序与此前自实现版本相反。
  3. 全程 float64；先转相对首帧（消掉 ENU 大坐标），供后续 Sim3 对齐。
"""
import os
import numpy as np


# ---- 官方旋转约定（与 pyboreas/utils/utils.py 完全一致）----
def _roll(r):
    return np.array([[1, 0, 0],
                     [0, np.cos(r), np.sin(r)],
                     [0, -np.sin(r), np.cos(r)]], dtype=np.float64)

def _pitch(p):
    return np.array([[np.cos(p), 0, -np.sin(p)],
                     [0, 1, 0],
                     [np.sin(p), 0, np.cos(p)]], dtype=np.float64)

def _yaw(y):
    return np.array([[np.cos(y), np.sin(y), 0],
                     [-np.sin(y), np.cos(y), 0],
                     [0, 0, 1]], dtype=np.float64)

def yaw_pitch_roll_to_rot(y, p, r):
    """官方约定: C_enu_sensor = roll(r) @ pitch(p) @ yaw(y)。"""
    return _roll(r) @ _pitch(p) @ _yaw(y)


def get_transform(row):
    """
    pyboreas 官方 get_transform：CSV 一行 -> 4x4 位姿（sensor 在 ENU 系）。
    列索引: 0=GPSTime, 1=easting, 2=northing, 3=altitude,
            7=roll, 8=pitch, 9=heading。
    """
    T = np.identity(4, dtype=np.float64)
    C = yaw_pitch_roll_to_rot(row[9], row[8], row[7])
    T[0, 3] = row[1]
    T[1, 3] = row[2]
    T[2, 3] = row[3]
    T[0:3, 0:3] = C
    return T


def load_camera_poses(csv_path):
    """
    读 camera_poses.csv。返回:
      times: [N] int64
      T_enu_cam: [N,4,4] 相机在 ENU 全局系的位姿 (直接相机系, 无需外参链)
    """
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1, dtype=np.float64)
    times = data[:, 0].astype(np.int64)
    T = np.stack([get_transform(data[i]) for i in range(len(data))])
    return times, T


def relative_to_start(T):
    """
    转相对序列起点 (float64)。T_rel_i = T0^-1 @ T_i。
    消掉 ENU 大坐标数值，供后续 Sim3 对齐与 RPE 计算。
    """
    T0inv = np.linalg.inv(T[0])
    return np.einsum("ij,njk->nik", T0inv, T)


def umeyama_align(src, tgt, with_scale=True):
    """
    Sim(3) 对齐：求 R,t,s 使 src ≈ s·R·src + t -> tgt。
    返回 (aligned [N,3], (R,t,s))。用于 ATE 评估，RPE 需复用同一尺度 s。
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    tgt = np.asarray(tgt, dtype=np.float64).reshape(-1, 3)
    mu_s, mu_t = src.mean(0), tgt.mean(0)
    src_c, tgt_c = src - mu_s, tgt - mu_t
    cov = tgt_c.T @ src_c / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    if with_scale:
        var = (src_c ** 2).sum() / len(src)
        s = (D * np.diag(S)).sum() / var
    else:
        s = 1.0
    t = mu_t - s * R @ mu_s
    aligned = (s * R @ src.T).T + t
    return aligned, (R, t, s)
