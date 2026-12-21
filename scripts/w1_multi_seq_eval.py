"""
scripts/w1_multi_seq_eval.py — 多序列批量 VGGT 推理 + 信号计算

读 window_manifest.json, 对每个窗口:
  1. VGGT 推理 (复用 VGGTRunner)
  2. 计算所有信号: depth_conf, world_conf, valid_ratio, depth_consistency
  3. 按窗口缓存输出 (--resume 断点续跑, --output-dir 隔离试跑)
  4. 计算 GT 对齐 ATE/RPE

用法:
  python3 scripts/w1_multi_seq_eval.py                    # 跑全部窗口
  python3 scripts/w1_multi_seq_eval.py --max-windows 20 --output-dir /tmp/试跑  # 隔离试跑
  python3 scripts/w1_multi_seq_eval.py --resume          # 断点续跑
"""
import os, sys, json, argparse, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infer.vggt_runner import VGGTRunner
from geometry.pose import to_4x4, inv_se3
from geometry.boreas_gt import load_camera_poses, relative_to_start, umeyama_align
from eval.pose_metrics import compute_ate, compute_rpe
from signals.photometric import window_consistency
from signals.depth_consistency import window_depth_consistency

MANIFEST = "/var/tmp/ljq2/data/boreas/window_manifest.json"
CACHE_DIR = "/var/tmp/ljq2/experiments/multi_seq_cache"
SEQ_DIR = "/var/tmp/ljq2/data/boreas"


def confidence_stats(pred, key, n_frames):
    """指南01项: 按真实字段读取置信度, 带形状/有限值校验。"""
    x = np.asarray(pred[key], dtype=np.float64)
    if x.ndim < 2 or x.shape[0] != n_frames or x.size == 0:
        raise ValueError(f"{key} shape={x.shape}, expected {n_frames} frames")
    if not np.isfinite(x).all():
        raise ValueError(f"non-finite {key}")
    frame_mean = x.reshape(n_frames, -1).mean(axis=1)
    return float(frame_mean.mean()), frame_mean.tolist()


def get_gt_poses(seq):
    """加载序列 GT 相机位姿, 返回 T_wc [N,4,4]"""
    csv_path = f"{SEQ_DIR}/{seq}/applanix/camera_poses.csv"
    times, T_wc = load_camera_poses(csv_path)
    return T_wc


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

    # GT 位姿 (相对窗口第一帧)
    frame_idxs = w["frame_idxs"]
    T_wc_gt = np.stack([gt_wc[i] for i in frame_idxs])
    T_wc_gt_rel = relative_to_start(T_wc_gt)
    T_wc_pred_rel = relative_to_start(T_wc_pred)

    # Sim3 对齐 + ATE (复用尺度 s 给 RPE)
    ate_val, (R, t, s), pred_aligned = compute_ate(
        T_wc_pred_rel[:, :3, 3], T_wc_gt_rel[:, :3, 3], umeyama_align
    )

    # RPE (尺度校正)
    rpe_rot, rpe_trans, rpe_dir = compute_rpe(T_wc_pred_rel, T_wc_gt_rel, s)

    # 信号
    phot = window_consistency(pred)
    dc = window_depth_consistency(pred)

    # 指南01项: 用真实字段 depth_conf / world_conf, 带校验
    depth_conf_mean, depth_conf_per_frame = confidence_stats(pred, "depth_conf", len(paths))
    world_conf_mean, world_conf_per_frame = confidence_stats(pred, "world_conf", len(paths))

    result = {
        "seq": w["seq"],
        "group": w["group"],
        "stride": w["stride"],
        "frame_idxs": frame_idxs,
        "ate": float(ate_val),
        "rpe_rot_mean": float(np.mean(rpe_rot)) if rpe_rot.tolist() else float("nan"),
        "rpe_trans_mean": float(np.mean(rpe_trans)) if rpe_trans.tolist() else float("nan"),
        "rpe_dir_mean": float(np.nanmean(rpe_dir)) if rpe_dir.tolist() else float("nan"),
        "depth_conf": depth_conf_mean,
        "depth_conf_per_frame": depth_conf_per_frame,
        "world_conf": world_conf_mean,
        "world_conf_per_frame": world_conf_per_frame,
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
    ap.add_argument("--output-dir", type=str, default=None, help="隔离试跑输出目录")
    ap.add_argument("--resume", action="store_true", help="断点续跑: 跳过已完成窗口")
    args = ap.parse_args()

    out_dir = args.output_dir or CACHE_DIR
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "multi_seq_results.json")

    manifest = json.load(open(MANIFEST))
    if args.max_windows > 0:
        manifest = manifest[:args.max_windows]

    # 只跑图片齐全的窗口
    ready = [w for w in manifest if all(os.path.exists(p) for p in w["paths"])]
    print(f"总窗口 {len(manifest)}, 图片齐全 {len(ready)}, 输出 {out_file}")

    # 断点续跑: 加载已完成
    done_keys = set()
    results = []
    if args.resume and os.path.exists(out_file):
        old = json.load(open(out_file))
        results = old
        done_keys = {(r["seq"], r["group"], r["stride"]) for r in old}
        ready = [w for w in ready if (w["seq"], w["group"], w["stride"]) not in done_keys]
        print(f"断点续跑: 已完成 {len(done_keys)}, 剩余 {len(ready)}")

    runner = VGGTRunner("weights/model.pt", device=f"cuda:{args.gpu}")

    # 按序列加载 GT
    gt_cache = {}
    t_all = time.time()
    for i, w in enumerate(ready):
        if w["seq"] not in gt_cache:
            gt_cache[w["seq"]] = get_gt_poses(w["seq"])
        gt_wc = gt_cache[w["seq"]]

        r = eval_window(w, runner, gt_wc)
        if r is not None:
            results.append(r)
        # 每成功一窗就保存 (原子改名)
        tmp = out_file + ".tmp"
        json.dump(results, open(tmp, "w"), indent=2, allow_nan=False)
        os.replace(tmp, out_file)
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_all
            print(f"  [{i+1}/{len(ready)}] 用时 {elapsed:.0f}s, 已完成 {len(results)}", flush=True)

    print(f"\n完成: {len(results)} 窗口, 输出 {out_file}")
    print(f"总用时 {(time.time()-t_all)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
