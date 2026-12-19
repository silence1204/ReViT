"""
scripts/w1_ate_rpe.py — ATE/RPE 基线（P0 修复版）
尺度校正 + 向量平移误差 + 平移方向角。
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from geometry.pose import to_4x4, inv_se3
from geometry.boreas_gt import umeyama_align
from eval.pose_metrics import compute_ate, compute_rpe

INFER = os.path.join(ROOT, "experiments", "w1_infer")


def main():
    d = np.load(os.path.join(INFER, "vggt_out.npz"), allow_pickle=True)
    g = np.load(os.path.join(INFER, "gt_camera_poses.npz"), allow_pickle=True)

    T_wc_pred = inv_se3(to_4x4(d["T_cw"]))
    T_wc_gt = g["T_wc_gt"]

    pred_xyz = T_wc_pred[:, :3, 3]
    gt_xyz = T_wc_gt[:, :3, 3]

    # ATE + 尺度
    ate_rmse, (R, t, s), pred_aligned = compute_ate(pred_xyz, gt_xyz, umeyama_align)

    # RPE (使用统一尺度 s)
    rot_e, trans_e, ang_e = compute_rpe(T_wc_pred, T_wc_gt, scale=s)

    print("=" * 60)
    print("  W1 基线数值 (P0 修复版, Boreas boreas-2020-11-26-13-58)")
    print(f"  帧数: 8  时间跨度: ~0.35s  轨迹长度: {np.linalg.norm(gt_xyz[-1]-gt_xyz[0]):.3f} m")
    print(f"  Sim3 尺度 s = {s:.4f}  (VGGT 预测/GT 米制)")
    print("=" * 60)
    print(f"  ATE (Sim3对齐):  RMSE = {ate_rmse:.4f} m")
    print("-" * 60)
    print(f"  RPE 旋转角:  mean={rot_e.mean():.2f}°  median={np.median(rot_e):.2f}°  max={rot_e.max():.2f}°")
    print(f"  RPE 平移向量: mean={trans_e.mean():.4f} m  median={np.median(trans_e):.4f} m  max={trans_e.max():.4f} m")
    print(f"  RPE 方向角:  mean={ang_e.mean():.2f}°  max={ang_e.max():.2f}°")
    print("=" * 60)

    np.savez(os.path.join(INFER, "ate_rpe_baseline.npz"),
             ate_rmse=ate_rmse, sim3_scale=s,
             rpe_rot_mean=rot_e.mean(), rpe_rot_median=np.median(rot_e), rpe_rot_max=rot_e.max(),
             rpe_trans_mean=trans_e.mean(), rpe_trans_median=np.median(trans_e), rpe_trans_max=trans_e.max(),
             rpe_angle_mean=ang_e.mean(), rpe_angle_max=ang_e.max())
    print(f"[落盘] {INFER}/ate_rpe_baseline.npz")


if __name__ == "__main__":
    main()
