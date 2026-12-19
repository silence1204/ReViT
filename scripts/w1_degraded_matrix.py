"""
scripts/w1_degraded_matrix.py — D0-D5 跨视图退化矩阵实验

ChatGPT 路线图最后一项：验证光照退化 vs 几何退化的失效差异。
  D0: clean 对照
  D1: 全帧雾 0.6
  D2: 全帧弱光 0.15
  D3: 全帧模糊 r=5
  D4: 跨视图非一致 (帧0-2清晰, 帧3-5雾0.6, 帧6-7模糊r=5)
  D5: 极端复合 (全帧雾0.7+弱光0.1+模糊r=8)

每档跑 stride=1 干净8帧 (idx 0-7), 算 RPE旋转/depth_conf/world_conf/mean_valid_ratio。
"""
import os, sys, json
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from infer.vggt_runner import VGGTRunner
from geometry.pose import to_4x4, inv_se3
from geometry.boreas_gt import get_transform, umeyama_align
from eval.pose_metrics import compute_ate, compute_rpe
from signals.photometric import window_consistency
from signals.degradation import degrade_frame

SEQ_DIR = "/var/tmp/ljq2/data/boreas/boreas-2020-11-26-13-58"
IMG_DIR = os.path.join(SEQ_DIR, "stride_sweep")
OUT = os.path.join(ROOT, "experiments", "degraded_matrix")
os.makedirs(OUT, exist_ok=True)

# 取 stride=1 前 8 帧 (idx 0-7)
FILES = sorted([f for f in os.listdir(IMG_DIR) if f.endswith(".png")])[:8]

# D0-D5 退化配置: 每帧的 degrade 参数
D_MATRIX = {
    "D0_clean":  [dict(fog=0, dim=1.0, blur=0)] * 8,
    "D1_foggy":  [dict(fog=0.6, dim=1.0, blur=0)] * 8,
    "D2_night":  [dict(fog=0, dim=0.15, blur=0)] * 8,
    "D3_blurry": [dict(fog=0, dim=1.0, blur=5)] * 8,
    "D4_cross":   [dict(fog=0, dim=1.0, blur=0)] * 3 + [dict(fog=0.6, dim=1.0, blur=0)] * 3 + [dict(fog=0, dim=1.0, blur=5)] * 2,
    "D5_extreme": [dict(fog=0.7, dim=0.1, blur=8)] * 8,
}


def load_degraded_img(path, cfg):
    img = np.array(Image.open(path))
    return degrade_frame(img, **cfg)


def main():
    runner = VGGTRunner()

    # GPT P0 修复：GT 用时间戳映射，而非 data[0:8]。
    # FILES 前 8 张图不一定对应 CSV 前 8 行。
    from geometry.boreas_gt import load_camera_poses
    times, _ = load_camera_poses(os.path.join(SEQ_DIR, "applanix", "camera_poses.csv"))
    ts_to_idx = {str(t): i for i, t in enumerate(times)}
    data = np.genfromtxt(os.path.join(SEQ_DIR, "applanix", "camera_poses.csv"),
                         delimiter=",", skip_header=1)
    # FILES 的时间戳 -> CSV 行号
    frame_idxs = [ts_to_idx[f.replace(".png", "")] for f in FILES]
    print(f"[GT] FILES 前 8 张图对应 CSV 行号: {frame_idxs}")
    gt_rows = data[frame_idxs]
    T_enu = np.stack([get_transform(gt_rows[k]) for k in range(8)])
    T0inv = np.linalg.inv(T_enu[0])
    T_wc_gt = np.einsum("ij,njk->nik", T0inv, T_enu)

    results = []
    for dname, cfgs in D_MATRIX.items():
        # 生成退化图像到临时目录
        tmp_dir = f"/tmp/degraded_{dname}"
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_paths = []
        for i, (f, cfg) in enumerate(zip(FILES, cfgs)):
            img = load_degraded_img(os.path.join(IMG_DIR, f), cfg)
            p = os.path.join(tmp_dir, f"f{i}.png")
            Image.fromarray(img).save(p)
            tmp_paths.append(p)

        # VGGT 推理
        pred = runner.predict(tmp_paths)
        T_wc_pred = inv_se3(to_4x4(pred["T_cw"]))
        pred_xyz = T_wc_pred[:, :3, 3]
        gt_xyz = T_wc_gt[:, :3, 3]
        ate, (R, t, s), _ = compute_ate(pred_xyz, gt_xyz, umeyama_align)
        rot_e, trans_e, ang_e = compute_rpe(T_wc_pred, T_wc_gt, scale=s)

        cons = window_consistency(pred)

        r = {
            "degradation": dname,
            "ate": ate, "scale": s,
            "rpe_rot_mean": float(rot_e.mean()),
            "rpe_trans_mean": float(trans_e.mean()),
            "depth_conf": float(pred["depth_conf"].mean()),
            "world_conf": float(pred["world_conf"].mean()),
            "mean_valid_ratio": cons["mean_valid_ratio"],
        }
        results.append(r)
        print(f"{dname:12s}: RPErot={rot_e.mean():.3f}°  conf_d={pred['depth_conf'].mean():.2f}  "
              f"conf_w={pred['world_conf'].mean():.2f}  valid_ratio={cons['mean_valid_ratio']:.3f}")

    # 汇总
    print("\n" + "=" * 80)
    print(f"{'degradation':<14} {'RPErot(°)':<12} {'depth_conf':<12} {'world_conf':<12} {'valid_ratio':<12}")
    print("-" * 80)
    for r in results:
        print(f"{r['degradation']:<14} {r['rpe_rot_mean']:<12.3f} {r['depth_conf']:<12.2f} "
              f"{r['world_conf']:<12.2f} {r['mean_valid_ratio']:<12.3f}")
    print("=" * 80)

    with open(os.path.join(OUT, "degraded_matrix.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[落盘] {OUT}/degraded_matrix.json")


if __name__ == "__main__":
    main()
