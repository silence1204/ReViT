"""
scripts/w1_multi_seq_eval.py — 多序列批量 VGGT 推理 + 信号计算

读 window_manifest.json, 对每个窗口:
  1. VGGT 推理 (复用 VGGTRunner)
  2. 计算所有信号: depth_conf, world_conf, valid_ratio, depth_consistency, permutation
  3. 缓存输出 (避免重复推理)
  4. 计算 GT 对齐 ATE/RPE

用法:
  python3 scripts/w1_multi_seq_eval.py                    # 跑全部窗口
  python3 scripts/w1_multi_seq_eval.py --max-windows 20    # 先跑 20 个验证
"""
import os, sys, json, argparse, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infer.vggt_runner import VGGTRunner
from geometry.pose import to_4x4, inv_se3, umeyama_align
from geometry.boreas_gt import load_camera_gt, build_relative_poses
from eval.pose_metrics import ate, rpe
from signals.photometric import window_consistency
from signals.depth_consistency import window_depth_consistency
from signals.permutation import frame_permutation_stability

MANIFEST = "/var/tmp/ljq2/data/boreas/window_manifest.json"
CACHE_DIR = "/var/tmp/ljq2/experiments/multi_seq_cache"
SEQ_DIR = "/var/tmp/ljq2/data/boreas"


def get_gt_poses(seq):
    """加载序列 GT 相机位姿"""
    csv_path = f"{SEQ_DIR}/{seq}/applanix/camera_poses.csv"
    calib_dir = f"{SEQ_DIR}/{seq}/calib"
    gt_wc = load_camera_gt(csv_path, calib_dir)
    return gt_wc


def eval_window(w, runner, gt_wc):
    """对单个窗口跑推理 + 信号 + 指标"""
    paths = w["paths"]
    if not all(os.path.exists(p) for p in paths):
        return None

    t0 = time.time()
    pred = runner.predict(paths)
    infer_time = time.time() - t0

    T_cw = to_4x4(pred["T_cw"])      # [S,4,4]
    T_wc_pred = inv_se3(T_cw)        # [S,4,4]

    # GT 位姿
    frame_idxs = w["frame_idxs"]
    T_wc_gt = np.stack([gt_wc[i] for i in frame_idxs])
    T_wc_gt_rel = build_relative_poses(T_wc_gt)
    T_wc_pred_rel = build_relative_poses(T_wc_pred)

    # Sim3 对齐 + ATE
    s, R, t = umeyama_align(T_wc_pred_rel[:, :3, 3], T_wc_gt_rel[:, :3, 3])
    pred_aligned = (s * R @ T_wc_pred_rel[:, :3, 3].T).T + t
    ate_val = ate(pred_aligned, T_wc_gt_rel[:, :3, 3])

    # RPE
    rpe_rot, rpe_trans, rpe_dir = rpe(T_wc_pred_rel, T_wc_gt_rel)

    # 信号
    phot = window_consistency(pred)
    dc = window_depth_consistency(pred)

    result = {
        "seq": w["seq"],
        "group": w["group"],
        "stride": w["stride"],
        "frame_idxs": frame_idxs,
        "ate": float(ate_val),
        "rpe_rot_mean": float(np.mean(rpe_rot)) if rpe_rot.tolist() else float("nan"),
        "rpe_trans_mean": float(np.mean(rpe_trans)) if rpe_trans.tolist() else float("nan"),
        "rpe_dir_mean": float(np.nanmean(rpe_dir)) if rpe_dir.tolist() else float("nan"),
        "depth_conf": float(np.mean(pred["conf"][0])) if "conf" in pred else float("nan"),
        "world_conf": float(np.mean(pred["conf"][1])) if "conf" in pred and pred["conf"].shape[0] > 1 else float("nan"),
        "mean_valid_ratio": phot["mean_valid_ratio"],
        "min_valid_ratio": phot["min_valid_ratio"],
        "mean_depth_consistency_error": dc["mean_depth_consistency_error"],
        "mean_valid_depth_ratio": dc["mean_valid_depth_ratio"],
        "infer_time": infer_time,
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)
    manifest = json.load(open(MANIFEST))
    if args.max_windows > 0:
        manifest = manifest[:args.max_windows]

    # 只跑图片齐全的窗口
    ready = [w for w in manifest if all(w.get("p") for w in [{}]) or all(os.path.exists(p) for p in w["paths"])]
    ready = [w for w in manifest if all(os.path.exists(p) for p in w["paths"])]
    print(f"总窗口 {len(manifest)}, 图片齐全 {len(ready)}")

    runner = VGGTRunner("weights/model.pt", device=f"cuda:{args.gpu}")

    # 按序列加载 GT
    gt_cache = {}
    results = []
    t_all = time.time()
    for i, w in enumerate(ready):
        if w["seq"] not in gt_cache:
            gt_cache[w["seq"]] = get_gt_poses(w["seq"])
        gt_wc = gt_cache[w["seq"]]

        r = eval_window(w, runner, gt_wc)
        if r is not None:
            results.append(r)
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_all
            print(f"  [{i+1}/{len(ready)}] 用时 {elapsed:.0f}s, 已完成 {len(results)}", flush=True)

    out = os.path.join(CACHE_DIR, "multi_seq_results.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\n完成: {len(results)} 窗口, 输出 {out}")
    print(f"总用时 {(time.time()-t_all)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
