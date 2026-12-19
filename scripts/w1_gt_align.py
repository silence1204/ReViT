"""
experiments/w1_gt_align.py — §3.7 GT 四步对齐执行脚本
输出: 6 帧相机 GT 位姿 (相对起点, float64) -> experiments/w1_infer/gt_camera_poses.npz
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from geometry.boreas_gt import (load_calib, load_camera_poses, imu_to_camera,
                                  relative_to_start, umeyama_align)

SEQ_DIR = "/var/tmp/ljq2/data/boreas/boreas-2020-11-26-13-58"
OUT = os.path.join(ROOT, "experiments", "w1_infer")

# 我们下载的 8 帧连续图像时间戳（us）
FRAME_TS = [1606417598250146, 1606417598300147, 1606417598350147, 1606417598400147,
            1606417598450147, 1606417598500148, 1606417598550148, 1606417598600148]

def main():
    # 第 1 步：外参
    calib = load_calib(os.path.join(SEQ_DIR, "calib"))
    print("[GT] 外参链: T_applanix_lidar, T_camera_lidar")

    # 第 2 步：时间同步 — camera_poses.csv 已是曝光中点，按时间戳取行
    times, T_enu_imu = load_camera_poses(os.path.join(SEQ_DIR, "applanix", "camera_poses.csv"))
    print(f"[GT] camera_poses.csv 共 {len(times)} 帧")

    idx = [np.where(times == ts)[0][0] for ts in FRAME_TS]
    T_enu_imu_sel = T_enu_imu[idx]
    print(f"[GT] 选中 6 帧 (idx={idx})")

    # 第 3 步：ENU(IMU) -> 相机系
    T_enu_cam = imu_to_camera(T_enu_imu_sel, calib)
    print(f"[GT] T_enu_cam shape: {T_enu_cam.shape} (float64={T_enu_cam.dtype})")

    # 第 4 步前半：转相对序列起点 (float64, 避免大坐标量化)
    T_rel = relative_to_start(T_enu_cam)

    # 验证：平移量（米）应符合车辆运动 (~百m/200s)
    trans = T_rel[:, :3, 3]
    print("[GT] 6 帧相对起点的相机平移 (m):")
    for i, t in enumerate(trans):
        print(f"  frame{i}: ({t[0]:8.2f}, {t[1]:8.2f}, {t[2]:7.2f})")

    # 相邻帧位移间隔 (~40s/帧 * ~5m/s ≈ 200m)
    step = np.linalg.norm(np.diff(trans, axis=0), axis=1)
    print(f"[GT] 相邻帧位移间隔 (m): {np.round(step, 1)}")

    np.savez_compressed(
        os.path.join(OUT, "gt_camera_poses.npz"),
        frame_ts=np.array(FRAME_TS),
        T_wc_gt=T_rel,                 # 相对起点相机位姿 (4x4, float64)
        T_enu_cam=T_enu_cam,           # 全局 ENU 相机位姿 (留档)
    )
    print(f"[GT] 已保存 -> {OUT}/gt_camera_poses.npz")


if __name__ == "__main__":
    main()
