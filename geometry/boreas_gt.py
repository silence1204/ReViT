"""
geometry/boreas_gt.py — §3.7 Boreas GT 四步对齐协议

Boreas 的 Applanix 参考轨迹不自动等于相机系 GT。必须显式实现四步：
  1. 外参：applanix(IMU) -> lidar -> camera
  2. 时间同步：camera_poses.csv 已为曝光中点校正，按图像时间戳取（本序列已对齐）
  3. 坐标系转换：ENU(全局, IMU系) -> 相机系，统一到 T_wc 约定
  4. 轨迹评估对齐：预测与 GT 做 SE(3)/Umeyama 对齐，先转相对起点 (float64)

⚠️ 数值陷阱：UTM/ENU 全局坐标数值很大（百米级），必须先转相对序列起点，
   全程 float64，避免隐式 float32 量化误差。
"""
import os
import numpy as np


def load_calib(calib_dir):
    """读取外参矩阵 (4x4)。返回 dict。"""
    def _load(name):
        return np.loadtxt(os.path.join(calib_dir, name), dtype=np.float64)
    return {
        "T_applanix_lidar": _load("T_applanix_lidar.txt"),   # lidar <- applanix?
        "T_camera_lidar": _load("T_camera_lidar.txt"),       # camera <- lidar
    }


def load_camera_poses(csv_path):
    """
    读 camera_poses.csv。
    列: GPSTime, easting, northing, altitude, vel..., roll, pitch, heading, ...
    返回:
      times: [N] int64 us 时间戳
      T_enu_imu: [N,4,4]  Applanix(IMU) 在 ENU 全局系的位姿 (imu <- enu? 需按 pyboreas 约定)
        位置 = (easting, northing, altitude)，姿态由 RPY 转旋转。
    """
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1, dtype=np.float64)
    times = data[:, 0].astype(np.int64)
    t = data[:, 1:4]                       # easting, northing, altitude (ENU)
    rpy = data[:, 7:10]                    # roll, pitch, heading
    R = euler_to_rot(rpy[:, 0], rpy[:, 1], rpy[:, 2])   # [N,3,3]
    T = np.zeros((len(t), 4, 4), dtype=np.float64)
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    T[:, 3, 3] = 1.0
    return times, T


def euler_to_rot(roll, pitch, heading):
    """
    Applanix RPY (ENU 系) -> 旋转矩阵。
    约定: R = Rz(heading) @ Ry(pitch) @ Rx(roll)。返回 [N,3,3]。
    """
    N = len(roll)
    R = np.zeros((N, 3, 3), dtype=np.float64)
    for i in range(N):
        cr, sr = np.cos(roll[i]), np.sin(roll[i])
        cp, sp = np.cos(pitch[i]), np.sin(pitch[i])
        ch, sh = np.cos(heading[i]), np.sin(heading[i])
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rz = np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1]])
        R[i] = Rz @ Ry @ Rx
    return R


def imu_to_camera(T_enu_imu, calib):
    """
    第 3 步：ENU 全局系 (IMU) -> 相机系。

    pyboreas 约定:
      frame.pose = T_enu_sensor (sensor <- enu 的逆，即 enu <- sensor)
    本函数直接用标定链把 IMU 位姿转到相机位姿 (T_enu_camera)。

    T_enu_cam = T_enu_imu @ T_imu_lidar @ T_lidar_camera
      其中 T_imu_lidar = inv(T_applanix_lidar), T_lidar_camera = inv(T_camera_lidar)
    """
    T_imu_lidar = np.linalg.inv(calib["T_applanix_lidar"])
    T_lidar_cam = np.linalg.inv(calib["T_camera_lidar"])
    T_cam_enu = T_enu_imu @ T_imu_lidar @ T_lidar_cam
    return T_cam_enu   # 相机在 ENU 全局系的位姿


def relative_to_start(T):
    """
    第 4 步前半：转相对序列起点 (float64)。
    T_rel_i = T0^-1 @ T_i,  其中 T0 为第一帧。返回 [N,4,4]，数值缩小到局部量级。
    """
    T0 = T[0]
    T0inv = np.linalg.inv(T0)
    return np.einsum("ij,njk->nik", T0inv, T)


def umeyama_align(src, tgt, with_scale=True):
    """
    SE(3)/Sim(3) 对齐：求 R,t,s 使 src ≈ s R src + t -> tgt。
    返回对齐后的 src_aligned [N,3] 与变换 (R,t,s)。
    用于 §3.7 第 4 步：预测轨迹与 GT 轨迹对齐后再算 ATE/RPE。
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
