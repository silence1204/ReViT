"""
scripts/w1_fixed_stride.py — 固定 Stride 密集窗口实验

GPT 核心问题: 在相同基线条件下(stride 固定), valid_ratio 能否识别重建难例?
  - stride=5 固定, 用现有 150 帧密集切窗
  - 每窗口 8 帧, 滑动步长 = 1 (帧 idx 从 0 到 142 滑)
  - 目标窗口数 ~24

输出: 每窗口 RPE旋转 + valid_ratio + depth_conf, 算同 stride 内 Spearman/Recall@20%
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from infer.vggt_runner import VGGTRunner
from geometry.pose import to_4x4, inv_se3
from geometry.boreas_gt import get_transform, umeyama_align
from eval.pose_metrics import compute_ate, compute_rpe
from signals.photometric import window_consistency

SEQ_DIR = "/var/tmp/ljq2/data/boreas/boreas-2020-11-26-13-58"
IMG_DIR = os.path.join(SEQ_DIR, "stride_sweep")
OUT = os.path.join(ROOT, "experiments", "fixed_stride")
os.makedirs(OUT, exist_ok=True)

STRIDE = 5
WINDOW_LEN = 8
SLIDE = 1   # 滑动步长 (帧 idx)


def main():
    from geometry.boreas_gt import load_camera_poses
    times, _ = load_camera_poses(os.path.join(SEQ_DIR, "applanix", "camera_poses.csv"))
    ts_to_idx = {str(t): i for i, t in enumerate(times)}
    files = sorted([f for f in os.listdir(IMG_DIR) if f.endswith(".png")])
    idxs = sorted(ts_to_idx[f.replace(".png", "")] for f in files if f.replace(".png", "") in ts_to_idx)
    print(f"[FixedStride] 已下载 {len(idxs)} 帧, idx 范围 {idxs[0]}..{idxs[-1]}")

    data = np.genfromtxt(os.path.join(SEQ_DIR, "applanix", "camera_poses.csv"),
                         delimiter=",", skip_header=1)

    runner = VGGTRunner()

    # 滑动窗口: start 从 idxs[0] 滑到 idxs[-1]-(WINDOW_LEN-1)*STRIDE
    max_start = idxs[-1] - (WINDOW_LEN - 1) * STRIDE
    starts = list(range(idxs[0], max_start + 1, SLIDE))
    print(f"[FixedStride] stride={STRIDE}, 窗口数={len(starts)}")

    results = []
    for w, start in enumerate(starts):
        frame_idxs = [start + k * STRIDE for k in range(WINDOW_LEN)]
        frame_files = [f"{times[i]}.png" for i in frame_idxs]
        paths = [os.path.join(IMG_DIR, f) for f in frame_files]
        if not all(os.path.exists(p) for p in paths):
            continue

        pred = runner.predict(paths)
        T_wc_pred = inv_se3(to_4x4(pred["T_cw"]))

        gt_rows = data[frame_idxs]
        T_enu = np.stack([get_transform(gt_rows[k]) for k in range(WINDOW_LEN)])
        T0inv = np.linalg.inv(T_enu[0])
        T_wc_gt = np.einsum("ij,njk->nik", T0inv, T_enu)

        pred_xyz = T_wc_pred[:, :3, 3]
        gt_xyz = T_wc_gt[:, :3, 3]
        ate, (R, t, s), _ = compute_ate(pred_xyz, gt_xyz, umeyama_align)
        rot_e, trans_e, ang_e = compute_rpe(T_wc_pred, T_wc_gt, scale=s)

        cons = window_consistency(pred)

        results.append({
            "window": w, "start": start,
            "ate": ate, "scale": s,
            "rpe_rot_mean": float(rot_e.mean()),
            "depth_conf": float(pred["depth_conf"].mean()),
            "world_conf": float(pred["world_conf"].mean()),
            "mean_valid_ratio": cons["mean_valid_ratio"],
        })
        if w % 5 == 0:
            print(f"  w{w:2d} start={start}: RPErot={rot_e.mean():.3f}°  "
                  f"valid_ratio={cons['mean_valid_ratio']:.3f}  conf_d={pred['depth_conf'].mean():.2f}")

    # 同 stride 内排序能力
    from scipy.stats import spearmanr
    err = np.array([r["rpe_rot_mean"] for r in results])
    vr = np.array([r["mean_valid_ratio"] for r in results])
    dc = np.array([r["depth_conf"] for r in results])
    wc = np.array([r["world_conf"] for r in results])

    print("\n" + "=" * 70)
    print(f"固定 stride={STRIDE}, 窗口数={len(results)}")
    print(f"RPErot 范围: [{err.min():.3f}, {err.max():.3f}]°")
    print(f"valid_ratio 范围: [{vr.min():.3f}, {vr.max():.3f}]")
    print("-" * 70)
    for name, risk in [("depth_conf(risk=-c)", -dc), ("world_conf(risk=-c)", -wc), ("valid_ratio(risk=-v)", -vr)]:
        rho, p = spearmanr(risk, err)
        # Recall@20%: 取 risk 最高20%窗口, 命中 top20% 高误差
        k = max(int(len(err) * 0.2), 1)
        top_risk = set(np.argsort(-risk)[:k])
        top_err = set(np.argsort(-err)[:k])
        rec = len(top_risk & top_err) / len(top_err)
        print(f"{name:25s}: Spearman={rho:+.3f} (p={p:.3f})  Recall@20%={rec:.2f}")
    print("=" * 70)

    with open(os.path.join(OUT, f"fixed_stride{STRIDE}.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[落盘] {OUT}/fixed_stride{STRIDE}.json")


if __name__ == "__main__":
    main()
