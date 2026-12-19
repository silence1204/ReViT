"""
experiments/w1_ate_rpe.py — 启动清单第 6 步：ATE/RPE 基线数值

ATE (Absolute Trajectory Error):
  Umeyama (Sim3) 对齐预测->GT 后，逐帧平移欧氏距离的 RMSE。
  注意: 8 帧近直线轨迹下全局旋转对齐退化, ATE 仅供参考, RPE 更可信。

RPE (Relative Pose Error):
  帧间步长位移差 + 帧间相对旋转角, 报 mean / median / max。
  这是本 W1 8 帧场景的主指标。
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from geometry.pose import to_4x4, inv_se3, relative_pose
from geometry.boreas_gt import umeyama_align

INFER = os.path.join(ROOT, "experiments", "w1_infer")


def rot_deg(R1, R2):
    R = R1.T @ R2
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def main():
    d = np.load(os.path.join(INFER, "vggt_out.npz"), allow_pickle=True)
    g = np.load(os.path.join(INFER, "gt_camera_poses.npz"), allow_pickle=True)

    T_wc_pred = inv_se3(to_4x4(d["T_cw"]))
    T_wc_gt = g["T_wc_gt"]
    S = len(T_wc_pred)

    pred_xyz = T_wc_pred[:, :3, 3]
    gt_xyz = T_wc_gt[:, :3, 3]

    # ---- ATE ----
    pred_aligned, (R, t, s) = umeyama_align(pred_xyz, gt_xyz, with_scale=True)
    ate_per = np.linalg.norm(pred_aligned - gt_xyz, axis=1)
    ate_rmse = np.sqrt((ate_per ** 2).mean())
    ate_mean = ate_per.mean()
    ate_max = ate_per.max()

    # ---- RPE ----
    rpe_rot, rpe_trans = [], []
    for i in range(1, S):
        Zp = relative_pose(T_wc_pred[i-1], T_wc_pred[i])
        Zg = relative_pose(T_wc_gt[i-1], T_wc_gt[i])
        rpe_rot.append(rot_deg(Zp[:3, :3], Zg[:3, :3]))
        rpe_trans.append(abs(np.linalg.norm(Zp[:3, 3]) - np.linalg.norm(Zg[:3, 3])))
    rpe_rot = np.array(rpe_rot); rpe_trans = np.array(rpe_trans)

    # ---- 报告 ----
    print("=" * 55)
    print("  W1 基线数值 (Boreas boreas-2020-11-26-13-58)")
    print(f"  帧数: {S}  时间跨度: 8*0.5s = 4s  轨迹长度: {np.linalg.norm(gt_xyz[-1]-gt_xyz[0]):.2f} m")
    print("=" * 55)
    print(f"  ATE (Sim3对齐后):  RMSE={ate_rmse:.3f} m  mean={ate_mean:.3f} m  max={ate_max:.3f} m")
    print(f"    [注: 近直线短轨迹, 全局旋转对齐退化, ATE 仅参考]")
    print("-" * 55)
    print(f"  RPE 旋转角:  mean={rpe_rot.mean():.2f}°  median={np.median(rpe_rot):.2f}°  max={rpe_rot.max():.2f}°")
    print(f"  RPE 平移差:  mean={rpe_trans.mean():.3f} m  median={np.median(rpe_trans):.3f} m  max={rpe_trans.max():.3f} m")
    print("=" * 55)

    np.savez(os.path.join(INFER, "ate_rpe_baseline.npz"),
             ate_rmse=ate_rmse, ate_mean=ate_mean, ate_max=ate_max,
             rpe_rot_mean=rpe_rot.mean(), rpe_rot_median=np.median(rpe_rot), rpe_rot_max=rpe_rot.max(),
             rpe_trans_mean=rpe_trans.mean(), rpe_trans_median=np.median(rpe_trans), rpe_trans_max=rpe_trans.max())
    print(f"[落盘] {INFER}/ate_rpe_baseline.npz")


if __name__ == "__main__":
    main()
