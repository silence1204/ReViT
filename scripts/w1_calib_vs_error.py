"""
experiments/w1_calib_vs_error.py — 启动清单第 5 步（修正版）
原生置信度 vs 真实位姿误差 分层散点

关键修正：8 帧仅 2.3m 近直线轨迹，Umeyama 全局对齐退化，
  故改用帧间相对位姿误差 (RPE 口径) —— 这也是 ATE/RPE 评估的正确口径之一。
  帧间相对旋转/平移误差消掉全局旋转，不依赖 Umeyama。
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from geometry.pose import to_4x4, inv_se3, relative_pose

INFER = os.path.join(ROOT, "experiments", "w1_infer")


def rot_deg(R1, R2):
    R = R1.T @ R2
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(c))


def main():
    d = np.load(os.path.join(INFER, "vggt_out.npz"), allow_pickle=True)
    g = np.load(os.path.join(INFER, "gt_camera_poses.npz"), allow_pickle=True)

    T_wc_pred = inv_se3(to_4x4(d["T_cw"]))
    T_wc_gt = g["T_wc_gt"]
    S = len(T_wc_pred)

    # 帧间相对位姿误差 (RPE): pred 步长 vs gt 步长
    rot_err = np.zeros(S)
    trans_err = np.zeros(S)
    for i in range(1, S):
        Zp = relative_pose(T_wc_pred[i-1], T_wc_pred[i])
        Zg = relative_pose(T_wc_gt[i-1], T_wc_gt[i])
        rot_err[i] = rot_deg(Zp[:3, :3], Zg[:3, :3])
        trans_err[i] = abs(np.linalg.norm(Zp[:3, 3]) - np.linalg.norm(Zg[:3, 3]))

    depth_conf = d["depth_conf"].mean(axis=(1, 2))
    world_conf = d["world_conf"].mean(axis=(1, 2))

    print("step  相对旋转误差(°)  相对平移误差(m)  depth_conf  world_conf")
    for i in range(S):
        print(f"  {i}      {rot_err[i]:8.2f}        {trans_err[i]:8.3f}       {depth_conf[i]:.3f}     {world_conf[i]:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, conf, name in [(axes[0], depth_conf, "depth_conf"),
                            (axes[1], world_conf, "world_conf")]:
        sc = ax.scatter(conf, rot_err, c=trans_err, cmap="viridis", s=80, edgecolor="k")
        for i in range(S):
            ax.annotate(str(i), (conf[i], rot_err[i]), fontsize=9)
        ax.set_xlabel(f"VGGT native {name} (mean, higher=more confident)")
        ax.set_ylabel("relative rotation error (deg)")
        ax.set_title(f"{name} vs relative pose error")
        plt.colorbar(sc, ax=ax, label="rel trans err (m)")
    fig.suptitle("Native confidence vs pose error (Boreas boreas-2020-11-26-13-58, 8 consecutive clean frames)")
    fig.tight_layout()
    out_png = os.path.join(INFER, "conf_vs_pose_error.png")
    fig.savefig(out_png, dpi=120)
    print(f"\n[fig] saved -> {out_png}")

    np.savez(os.path.join(INFER, "pose_error.npz"),
             rot_err=rot_err, trans_err=trans_err,
             depth_conf=depth_conf, world_conf=world_conf)


if __name__ == "__main__":
    main()
