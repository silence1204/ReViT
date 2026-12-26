"""
scripts/w1_multi_seq_eval.py — 多序列批量 VGGT 推理 + 信号计算

读窗口清单, 对每个窗口:
  1. VGGT 推理 (复用 VGGTRunner, 仅首次缓存未命中时加载模型)
  2. 计算所有信号: depth_conf, world_conf, valid_ratio, depth_consistency
  3. 按窗口缓存输出 (--no-cache 可关闭)
  4. 计算 GT 对齐 ATE/RPE

输出:
  multi_seq_results.json   正式汇总, 仅在全部窗口完成后原子发布
  *.progress.json          逐窗进度, 与正式汇总分离
  --resume 只复用身份与 provenance 完全一致的旧结果; 推理复用始终走逐窗缓存

用法:
  python3 scripts/w1_multi_seq_eval.py --manifest ... --output-dir ...
  python3 scripts/w1_multi_seq_eval.py --max-windows 20 --output-dir /tmp/试跑
  python3 scripts/w1_multi_seq_eval.py --migrate-legacy-cache
"""
import os, sys, json, argparse, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infer.vggt_runner import VGGTRunner
from infer import cache as window_cache
from infer.cache import make_clip_id, make_window_id, save_window_cache, load_window_cache
from geometry.pose import to_4x4, inv_se3
from geometry.boreas_gt import load_camera_poses, relative_to_start, umeyama_align
from eval.pose_metrics import compute_ate, compute_rpe
from signals.photometric import window_consistency
from signals.depth_consistency import window_depth_consistency
from signals.confidence_stats import variation_coefficient

MANIFEST = "/var/tmp/ljq2/data/boreas/window_manifest.json"
CACHE_DIR = "/var/tmp/ljq2/experiments/multi_seq_v2"
SEQ_DIR = "/var/tmp/ljq2/data/boreas"

REQUIRED_RESULT_KEYS = ("seq", "group", "stride", "frame_idxs", "ate")

_GT_DIGEST_CACHE = {}


def confidence_stats(pred, key, n_frames):
    """指南01项: 按真实字段读取置信度, 带形状/有限值校验。"""
    x = np.asarray(pred[key], dtype=np.float64)
    if x.ndim < 2 or x.shape[0] != n_frames or x.size == 0:
        raise ValueError(f"{key} shape={x.shape}, expected {n_frames} frames")
    if not np.isfinite(x).all():
        raise ValueError(f"non-finite {key}")
    frame_mean = x.reshape(n_frames, -1).mean(axis=1)
    return float(frame_mean.mean()), frame_mean.tolist()


def gt_csv_path(seq):
    return f"{SEQ_DIR}/{seq}/applanix/camera_poses.csv"


def get_gt_poses(seq):
    """加载序列 GT 相机位姿, 返回 T_wc [N,4,4]"""
    times, T_wc = load_camera_poses(gt_csv_path(seq))
    return T_wc


def gt_provenance(seq):
    """GT 版本标识: 文件路径 + 内容摘要, 用于判定结果是否同源。"""
    if seq in _GT_DIGEST_CACHE:
        return _GT_DIGEST_CACHE[seq]
    path = gt_csv_path(seq)
    info = {
        "path": os.path.abspath(path),
        "sha256": window_cache.file_sha256(path),
    }
    _GT_DIGEST_CACHE[seq] = info
    return info


def build_window_keys(w):
    """从清单行推 clip_id / window_id。
    clip_id.base_idx = frame_idxs[0] - offset * stride (反推同一 clip 的公共 base)
    window_id.offset = offset (B 组清单有此字段, 普通清单默认 0)
    """
    seq = w["seq"]
    stride = w["stride"]
    offset = int(w.get("offset", 0))
    base = int(w.get("base_idx", w["frame_idxs"][0] - offset * stride))
    clip_id = make_clip_id(seq, base, stride)
    wid = make_window_id(clip_id, offset, w["timestamps"])
    return clip_id, wid


def _finite_or_none(value):
    """None/非数值/非有限值统一返回 None, 禁止用 0 代替未知量。"""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _optional_score(scores, key, missing):
    value = _finite_or_none(scores.get(key))
    if value is None and key not in scores:
        missing.append(key)
    return value


def eval_window(w, get_runner, gt_wc, run_dir=None, use_cache=True, provenance=None):
    """对单个窗口跑推理 + 信号 + 指标。

    get_runner: 无参工厂, 仅在首次缓存未命中时被调用 (实现模型惰性加载)。
    """
    paths = w["paths"]
    if not (len(paths) == len(w["frame_idxs"]) == len(w["timestamps"]) == 8):
        raise ValueError(f"窗口必须为完整八帧: {w.get('seq')}, {w.get('frame_idxs')}")
    if not all(os.path.exists(p) for p in paths):
        return None

    clip_id, wid = build_window_keys(w)

    hit = None
    if run_dir is not None and use_cache:
        hit = load_window_cache(run_dir, clip_id, wid, expected=w)
    from_cache = hit is not None

    if from_cache:
        T_wc_pred = np.asarray(hit["poses"]["T_wc"], dtype=np.float64)
        depth_conf_pf = np.asarray(hit["poses"]["depth_conf_pf"], dtype=np.float64).tolist()
        world_conf_pf = np.asarray(hit["poses"]["world_conf_pf"], dtype=np.float64).tolist()
        depth_conf_mean = float(np.mean(depth_conf_pf))
        world_conf_mean = float(np.mean(world_conf_pf))
        infer_time = hit["meta"].get("infer_time", 0.0)
        scores = dict(hit["scores"])
    else:
        t0 = time.time()
        pred = get_runner().predict(paths)
        infer_time = time.time() - t0

        T_cw = to_4x4(pred["T_cw"])      # [S,4,4]
        T_wc_pred = inv_se3(T_cw)        # [S,4,4]

        depth_conf_mean, depth_conf_pf = confidence_stats(pred, "depth_conf", len(paths))
        world_conf_mean, world_conf_pf = confidence_stats(pred, "world_conf", len(paths))

        phot = window_consistency(pred)
        dc = window_depth_consistency(pred)
        scores = {
            "mean_valid_ratio": float(phot["mean_valid_ratio"]),
            "min_valid_ratio": float(phot["min_valid_ratio"]),
            "mean_depth_consistency_error": float(dc["mean_depth_consistency_error"]),
            "mean_valid_depth_ratio": float(dc["mean_valid_depth_ratio"]),
            "depth_cv": variation_coefficient(depth_conf_pf),
            "world_cv": variation_coefficient(world_conf_pf),
        }

        if run_dir is not None:
            save_window_cache(
                run_dir, clip_id, wid,
                frame_idxs=w["frame_idxs"],
                timestamps=w["timestamps"],
                paths=paths,
                T_wc=T_wc_pred,
                K=pred["K"] if "K" in pred else np.tile(np.eye(3), (len(paths), 1, 1)),
                depth_conf_pf=depth_conf_pf,
                world_conf_pf=world_conf_pf,
                scores=scores,
                infer_time=infer_time,
            )

    # CV 只依赖已校验的八帧置信度，旧缓存缺该字段时在此补算
    scores["depth_cv"] = variation_coefficient(depth_conf_pf)
    scores["world_cv"] = variation_coefficient(world_conf_pf)

    frame_idxs = w["frame_idxs"]
    T_wc_gt = np.stack([gt_wc[i] for i in frame_idxs])
    T_wc_gt_rel = relative_to_start(T_wc_gt)
    T_wc_pred_rel = relative_to_start(T_wc_pred)

    ate_val, (R, t, s), pred_aligned = compute_ate(
        T_wc_pred_rel[:, :3, 3], T_wc_gt_rel[:, :3, 3], umeyama_align
    )
    rpe_rot, rpe_trans, rpe_dir = compute_rpe(T_wc_pred_rel, T_wc_gt_rel, s)

    missing_scores = []
    result = {
        "seq": w["seq"],
        "group": w["group"],
        "stride": w["stride"],
        "base_idx": int(clip_id[1]),
        "offset": int(wid["offset"]),
        "frame_idxs": frame_idxs,
        "timestamps": [int(t) for t in w["timestamps"]],
        "window_id": {
            "clip_id": list(clip_id),
            "offset": int(wid["offset"]),
            "timestamps": [float(t) for t in wid["timestamps"]],
        },
        "ate": _finite_or_none(ate_val),
        "rpe_rot_mean": _finite_or_none(np.mean(rpe_rot)) if rpe_rot.size else None,
        "rpe_trans_mean": _finite_or_none(np.mean(rpe_trans)) if rpe_trans.size else None,
        "rpe_dir_mean": (_finite_or_none(np.nanmean(rpe_dir))
                         if rpe_dir.size and np.isfinite(rpe_dir).any() else None),
        "depth_conf": _finite_or_none(depth_conf_mean),
        "depth_conf_per_frame": [_finite_or_none(v) for v in depth_conf_pf],
        "world_conf": _finite_or_none(world_conf_mean),
        "world_conf_per_frame": [_finite_or_none(v) for v in world_conf_pf],
        "depth_cv": _finite_or_none(scores.get("depth_cv")),
        "world_cv": _finite_or_none(scores.get("world_cv")),
        "mean_valid_ratio": _optional_score(scores, "mean_valid_ratio", missing_scores),
        "min_valid_ratio": _optional_score(scores, "min_valid_ratio", missing_scores),
        "mean_depth_consistency_error": _optional_score(
            scores, "mean_depth_consistency_error", missing_scores),
        "mean_valid_depth_ratio": _optional_score(
            scores, "mean_valid_depth_ratio", missing_scores),
        "missing_scores": sorted(set(missing_scores)),
        "infer_time": infer_time,
        "from_cache": from_cache,
    }
    if provenance is not None:
        result["provenance"] = {
            "model_weights_sha256": provenance.get("model_weights_sha256"),
            "preprocess_version": provenance.get("preprocess_version"),
            "model_cache_version": provenance.get("model_cache_version"),
            "signal_version": provenance.get("signal_version"),
            "gt": provenance.get("gt", {}).get(w["seq"]),
            "run_id": provenance.get("run_id"),
        }
    return result


def window_identity(w):
    """完整帧序列是历史结果与清单唯一关联的键，不能只用片段键。"""
    return (w["seq"], int(w["stride"]), tuple(int(i) for i in w["frame_idxs"]))


def _same_provenance(old, new):
    """旧结果只在模型/预处理/信号/GT 全部同源时才允许复用。"""
    if not new:
        return False
    old_prov = old.get("provenance")
    if not isinstance(old_prov, dict):
        return False
    for key in ("model_weights_sha256", "preprocess_version",
                "model_cache_version", "signal_version", "gt"):
        old_value = old_prov.get(key)
        new_value = new.get(key)
        if isinstance(new_value, dict) and isinstance(old_value, dict):
            if old_value.get("sha256") != new_value.get("sha256"):
                return False
        elif old_value != new_value:
            return False
    return True


def run_windows(windows, runner, gt_loader, run_dir=None, out_file=None,
                use_cache=True, progress_file=None, provenance=None,
                resume_results=None):
    """遍历目标清单，逐窗验证缓存并重建结果；旧汇总不参与跳过决策。

    runner 可为已建实例，也可为无参工厂 (实现模型惰性加载)。
    out_file 只在全部窗口处理完后原子发布；过程进度写 progress_file。
    """
    seen = set()
    for w in windows:
        key = window_identity(w)
        if key in seen:
            raise ValueError(f"清单存在重复窗口: {key}")
        seen.add(key)

    if hasattr(runner, "predict"):
        _instance = runner

        def get_runner():
            return _instance
    else:
        _holder = {}

        def get_runner():
            if "r" not in _holder:
                _holder["r"] = runner()
            return _holder["r"]

    prior = {}
    for old in resume_results or []:
        try:
            prior[window_identity(old)] = old
        except (KeyError, TypeError, ValueError):
            continue

    results = []
    n_cache_hit = 0
    n_reused = 0
    gt_cache = {}
    t_all = time.time()
    for i, w in enumerate(windows):
        key = window_identity(w)
        old = prior.get(key)
        if old is not None and _same_provenance(old, provenance):
            results.append(old)
            n_reused += 1
            continue

        if w["seq"] not in gt_cache:
            gt_cache[w["seq"]] = gt_loader(w["seq"])
        r = eval_window(w, get_runner, gt_cache[w["seq"]], run_dir=run_dir,
                        use_cache=use_cache, provenance=provenance)
        if r is None:
            continue
        results.append(r)
        if r["from_cache"]:
            n_cache_hit += 1

        if progress_file is not None:
            tmp = progress_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(results, f, indent=2, allow_nan=False)
            os.replace(tmp, progress_file)
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_all
            print(f"  [{i+1}/{len(windows)}] 用时 {elapsed:.0f}s, "
                  f"已完成 {len(results)} (缓存命中 {n_cache_hit}, "
                  f"复用 {n_reused})", flush=True)

    if out_file is not None:
        tmp = out_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2, allow_nan=False)
        os.replace(tmp, out_file)
    return results, n_cache_hit, time.time() - t_all


def _select_ready(manifest, max_windows=0):
    """先筛图片齐全的窗口，再按 max_windows 截断。"""
    ready = [w for w in manifest
             if w.get("ready", True) and all(os.path.exists(p) for p in w["paths"])]
    if max_windows > 0:
        ready = ready[:max_windows]
    return ready


def _build_provenance():
    try:
        weights = window_cache.weights_summary()
    except OSError:
        weights = None
    return {
        "model_weights_sha256": weights,
        "preprocess_version": window_cache.PREPROCESS_VERSION,
        "model_cache_version": window_cache.MODEL_CACHE_VERSION,
        "signal_version": window_cache.SIGNAL_VERSION,
        "run_id": time.strftime("%Y%m%dT%H%M%S"),
        "gt": {},
    }


def _migrate_legacy(ready, out_dir):
    ok = 0
    skipped = 0
    for w in ready:
        clip_id, wid = build_window_keys(w)
        if window_cache.migrate_legacy_cache(out_dir, clip_id, wid, expected=w) is None:
            skipped += 1
        else:
            ok += 1
    print(f"旧缓存迁移: 成功 {ok}, 跳过 {skipped} (已是新版或无法核对)")


def main():
    global SEQ_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dir", default=SEQ_DIR, help="Boreas root containing GT for the manifest")
    ap.add_argument("--manifest", type=str, default=MANIFEST, help="窗口清单 JSON 路径")
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--output-dir", type=str, default=None,
                    help="输出目录 (同时是逐窗缓存根); 试跑必须指定独立目录")
    ap.add_argument("--resume", action="store_true",
                    help="复用身份与 provenance 完全一致的旧结果; 推理复用始终走逐窗缓存")
    ap.add_argument("--no-cache", action="store_true", help="禁用逐窗缓存读写")
    ap.add_argument("--migrate-legacy-cache", action="store_true",
                    help="为无 commit 块的旧缓存补写摘要后退出")
    args = ap.parse_args()
    SEQ_DIR = args.seq_dir

    out_dir = args.output_dir or CACHE_DIR
    formal_dir = os.path.abspath(CACHE_DIR)
    if args.max_windows > 0 and os.path.abspath(out_dir) == formal_dir:
        raise SystemExit("试跑必须用 --output-dir 指定独立目录，禁止覆盖正式汇总")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "multi_seq_results.json")
    progress_file = os.path.join(out_dir, "multi_seq_results.progress.json")

    with open(args.manifest) as f:
        manifest = json.load(f)

    ready = _select_ready(manifest, args.max_windows)
    print(f"清单窗口 {len(manifest)}, 图片齐全 {len(ready)}, 输出 {out_file}")
    print(f"逐窗缓存: {'关闭' if args.no_cache else '启用'}")
    if not ready:
        raise SystemExit("没有可运行的窗口：请检查清单路径、ready 标记与图片文件")

    if args.migrate_legacy_cache:
        _migrate_legacy(ready, out_dir)
        return

    provenance = _build_provenance()
    for seq in sorted({w["seq"] for w in ready}):
        provenance["gt"][seq] = gt_provenance(seq)

    resume_results = None
    if args.resume and os.path.exists(out_file):
        with open(out_file) as f:
            resume_results = json.load(f)
        print(f"断点续跑: 旧汇总 {len(resume_results)} 行, "
              f"仅复用 provenance 完全一致的结果")

    # 模型惰性加载: 仅首次缓存未命中时才加载权重
    def runner_factory():
        print("加载 VGGT 模型 ...", flush=True)
        return VGGTRunner("weights/model.pt", device=f"cuda:{args.gpu}")

    results, n_cache_hit, elapsed = run_windows(
        ready, runner_factory, get_gt_poses, out_dir,
        out_file=out_file, use_cache=not args.no_cache,
        progress_file=progress_file, provenance=provenance,
        resume_results=resume_results,
    )

    if not results:
        raise SystemExit("未产生任何结果，正式汇总未更新")
    print(f"\n完成: {len(results)}/{len(ready)} 窗口, 输出 {out_file}")
    print(f"缓存命中 {n_cache_hit}, 总用时 {elapsed/60:.1f} 分钟")


if __name__ == "__main__":
    main()
