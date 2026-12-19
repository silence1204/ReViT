"""
scripts/w1_gt_align.py — §3.7 GT 对齐（P0 修复版）
camera_poses.csv 直接是相机位姿，不再过外参链。
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from geometry.boreas_gt import load_camera_poses, relative_to_start

SEQ_DIR = "/var/tmp/ljq2/data/boreas/boreas-2020-11-26-13-58"
OUT = os.path.join(ROOT, "experiments", "w1_infer")

FRAME_TS = [1606417598250146, 1606417598300147, 1606417598350147, 1606417598400147,
            1606417598450147, 1606417598500148, 1606417598550148, 1606417598600148]


def main():
    times, T_enu_cam = load_camera_poses(os.path.join(SEQ_DIR, "applanix", "camera_poses.csv"))
    print(f"[GT] camera_poses.csv 共 {len(times)} 帧 (相机系位姿, 无外参链)")

    idx = [np.where(times == ts)[0][0] for ts in FRAME_TS]
    T_enu_cam_sel = T_enu_cam[idx]

    # 时间跨度检查
    dt = (times[idx[-1]] - times[idx[0]]) / 1e6
    print(f"[GT] 选中 8 帧, 时间跨度 {dt:.3f}s, 帧间隔 {dt/7*1000:.0f}ms")

    # 转相对首帧
    T_rel = relative_to_start(T_enu_cam_sel)

    trans = T_rel[:, :3, 3]
    print("[GT] 8 帧相对起点相机平移 (m):")
    for i, t in enumerate(trans):
        print(f"  frame{i}: ({t[0]:8.3f}, {t[1]:8.3f}, {t[2]:7.3f})")

    step = np.linalg.norm(np.diff(trans, axis=0), axis=1)
    print(f"[GT] 相邻帧位移间隔 (m): {np.round(step, 3)}")

    np.savez_compressed(
        os.path.join(OUT, "gt_camera_poses.npz"),
        frame_ts=np.array(FRAME_TS),
        T_wc_gt=T_rel,
        T_enu_cam=T_enu_cam_sel,
    )
    print(f"[GT] 已保存 -> {OUT}/gt_camera_poses.npz")


if __name__ == "__main__":
    main()
