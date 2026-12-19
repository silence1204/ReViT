"""
scripts/w1_geometry_sweep.py — 几何退化采样实验（Stride sweep）

ChatGPT 建议实验一：
  保持每次 8 帧输入，改变相邻输入帧的时间间隔 (stride)。
  stride = 1/2/5/10/20/40 对应不同基线长度。
  观察: RPE 旋转/平移 随 stride 增大是否劣化, 原生置信度是否仍高。

窗口切分: 从下载好的连续帧序列中, 按 stride 抽取 8 帧组成一个窗口。
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from infer.vggt_runner import VGGTRunner
from geometry.pose import to_4x4, inv_se3
from geometry.boreas_gt import load_camera_poses, umeyama_align
from eval.pose_metrics import compute_ate, compute_rpe
from signals.photometric import window_consistency
from signals.permutation import permutation_stability

SEQ_DIR = "/var/tmp/ljq2/data/boreas/boreas-2020-11-26-13-58"
IMG_DIR = os.path.join(SEQ_DIR, "stride_sweep")
OUT = os.path.join(ROOT, "experiments", "geometry_sweep")
os.makedirs(OUT, exist_ok=True)

STRIDES = [1, 2, 5, 10, 20]   # 150 帧 (跨度149) 支撑 stride<=20
WINDOW_LEN = 8
N_WINDOWS = 8   # 每 stride 8 个窗口


def frame_index_map(img_dir):
    """文件名(时间戳)-> idx in camera_times.txt 的映射。"""
    times, _ = load_camera_poses(os.path.join(SEQ_DIR, "applanix", "camera_poses.csv"))
    ts_to_idx = {str(t): i for i, t in enumerate(times)}
    files = sorted([f for f in os.listdir(img_dir) if f.endswith(".png")])
    return times, ts_to_idx, files


def main():
    times, ts_to_idx, files = frame_index_map(IMG_DIR)
    print(f"[Sweep] 已下载 {len(files)} 帧")
    # 这些文件对应的连续 idx 范围
    idxs = sorted(ts_to_idx[f.replace('.png', '')] for f in files if f.replace('.png', '') in ts_to_idx)
    print(f"[Sweep] idx 范围: {idxs[0]}..{idxs[-1]}")

    runner = VGGTRunner()

    results = []
    for stride in STRIDES:
        # 每个 stride 切 N_WINDOWS 个窗口, 每窗 8 帧
        window_starts = np.linspace(idxs[0], idxs[-1] - (WINDOW_LEN - 1) * stride,
                                    N_WINDOWS, dtype=int)
        for w, start in enumerate(window_starts):
            # 抽取 8 帧
            frame_idxs = [start + k * stride for k in range(WINDOW_LEN)]
            frame_files = [f"{times[i]}.png" for i in frame_idxs]
            paths = [os.path.join(IMG_DIR, f) for f in frame_files]
            if not all(os.path.exists(p) for p in paths):
                continue

            # VGGT 推理
            pred = runner.predict(paths)
            T_wc_pred = inv_se3(to_4x4(pred["T_cw"]))

            # GT (相对首帧)
            T_enu_cam = load_camera_poses.__wrapped__ if False else None
            from geometry.boreas_gt import get_transform
            data = np.genfromtxt(os.path.join(SEQ_DIR, "applanix", "camera_poses.csv"),
                                 delimiter=",", skip_header=1)
            gt_rows = data[frame_idxs]
            T_enu = np.stack([get_transform(gt_rows[k]) for k in range(WINDOW_LEN)])
            T0inv = np.linalg.inv(T_enu[0])
            T_wc_gt = np.einsum("ij,njk->nik", T0inv, T_enu)

            # ATE + 尺度 + RPE
            pred_xyz = T_wc_pred[:, :3, 3]
            gt_xyz = T_wc_gt[:, :3, 3]
            ate, (R, t, s), _ = compute_ate(pred_xyz, gt_xyz, umeyama_align)
            rot_e, trans_e, ang_e = compute_rpe(T_wc_pred, T_wc_gt, scale=s)

            # 跨视图重投影一致性信号（无需额外推理）
            cons = window_consistency(pred)

            # 帧排列稳定性信号（K=2, n_trials=1）
            perm = permutation_stability(runner, paths, K=2, n_trials=1)

            results.append({
                "stride": stride, "window": w,
                "ate": ate, "scale": s,
                "rpe_rot_mean": rot_e.mean(),
                "rpe_trans_mean": trans_e.mean(),
                "rpe_angle_mean": ang_e.mean(),
                "depth_conf": float(pred["depth_conf"].mean()),
                "world_conf": float(pred["world_conf"].mean()),
                "mean_valid_ratio": cons["mean_valid_ratio"],
                "min_valid_ratio": cons["min_valid_ratio"],
                "permutation_drift": perm["permutation_drift"],
                "stability_score": perm["stability_score"],
            })
            print(f"  stride={stride:2d} w{w}: ATE={ate:.3f}m RPErot={rot_e.mean():.2f}° "
                  f"RPEtrans={trans_e.mean():.3f}m conf_d={pred['depth_conf'].mean():.2f} conf_w={pred['world_conf'].mean():.2f}")

    # 汇总表: 按 stride 平均
    print("\n" + "=" * 80)
    print(f"{'stride':<8} {'windows':<8} {'ATE(m)':<10} {'RPErot(°)':<12} {'RPEtrans(m)':<13} {'depth_conf':<12} {'world_conf':<12}")
    print("-" * 80)
    for stride in STRIDES:
        rows = [r for r in results if r["stride"] == stride]
        if not rows:
            continue
        print(f"{stride:<8} {len(rows):<8} "
              f"{np.mean([r['ate'] for r in rows]):<10.3f} "
              f"{np.mean([r['rpe_rot_mean'] for r in rows]):<12.2f} "
              f"{np.mean([r['rpe_trans_mean'] for r in rows]):<13.3f} "
              f"{np.mean([r['depth_conf'] for r in rows]):<12.3f} "
              f"{np.mean([r['world_conf'] for r in rows]):<12.3f}")
    print("=" * 80)

    with open(os.path.join(OUT, "sweep_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[落盘] {OUT}/sweep_results.json")


if __name__ == "__main__":
    main()
