"""
scripts/w3_bgroup_pair_observations.py — B 组滑窗后处理 (T6)

对逐窗推理结果:
  1. 以完整物理帧序列双向唯一匹配清单与结果, 重复/冲突立即报错
  2. 逐窗从缓存重算信号与 GT 指标 (不信任结果文件里的标签)
  3. 按严格协议 (double={0,1}, triple={0,2,4}, 参考窗固定) 生成主表
  4. 不完整/缺失片段进入诊断表, 并保留在覆盖率分母

输出:
  clip_summary.json                  严格完整片段主表
  pair_observations.csv              主表片段的共享物理帧对
  paired_stats.json                  主表配对统计 (总体 + 分步长)
  clip_diagnostics.json              不完整/缺失片段及原因
  pair_observations_incomplete.csv   不完整片段的补充诊断帧对
  coverage.json                      计划/就绪/推理/缓存/完整/可比较计数
"""
import os, sys, json, argparse, csv, math
from collections import defaultdict
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from signals.multiview_consistency import all_pairs_consistency
from geometry.window_scale import sync_window_scale
from geometry.boreas_gt import load_camera_poses, relative_to_start, umeyama_align
from eval.pose_metrics import compute_ate, compute_rpe

SEQ_DIR = "/var/tmp/ljq2/data/boreas"
MIN_OVERLAP = 2
LABEL_REL_TOL = 1e-6

# protocol -> (要求的偏移集合, 参考窗偏移)
PROTOCOLS = {
    "double": (frozenset({0, 1}), 0),
    "triple": (frozenset({0, 2, 4}), 2),
}

REQUIRED_WINDOW_FIELDS = ("seq", "stride", "frame_idxs", "timestamps", "paths")


def _finite(value):
    if value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _finite_mean_count(values):
    """返回 (均值或 None, 参与均值的样本数), 不用 0 填补缺失。"""
    valid = [float(v) for v in values if _finite(v)]
    return (float(np.mean(valid)) if valid else None), len(valid)


def paired_spearman(records, x_key, y_key):
    """只在同一原始行的两个字段都有限时配对，禁止分别过滤后按位置拼接。"""
    pairs = [(float(r[x_key]), float(r[y_key])) for r in records
             if _finite(r.get(x_key)) and _finite(r.get(y_key))]
    result = {"n": len(pairs), "spearman": None}
    if len(pairs) < 3:
        return result
    from scipy.stats import spearmanr
    rho = float(spearmanr([p[0] for p in pairs], [p[1] for p in pairs])[0])
    if math.isfinite(rho):
        result["spearman"] = rho
    return result


def build_paired_stats(clip_summary):
    """总体与分步长统计；无有效样本的步长保留 n=0、spearman=null。"""
    def scope_stats(rows):
        return {
            "n_clips": len(rows),
            "n_comparable": sum(_finite(r.get("mean_rot_consistency")) for r in rows),
            "rot_vs_rpe": paired_spearman(rows, "mean_rot_consistency", "avg_rpe_rot"),
            "rot_vs_ate": paired_spearman(rows, "mean_rot_consistency", "avg_ate"),
        }

    stats = {
        "n_clips": len(clip_summary),
        "n_comparable": sum(_finite(r.get("mean_rot_consistency")) for r in clip_summary),
        "overall": scope_stats(clip_summary),
        "by_stride": {},
    }
    for stride in sorted({int(r["stride"]) for r in clip_summary}):
        rows = [r for r in clip_summary if int(r["stride"]) == stride]
        stats["by_stride"][str(stride)] = scope_stats(rows)
    return stats


def print_paired_stats(stats):
    def fmt(cell):
        rho = cell["spearman"]
        return f"{rho:+.4f} (n={cell['n']})" if rho is not None else f"NA (n={cell['n']})"

    print(f"配对统计: 可评价 {stats['n_comparable']}/{stats['n_clips']} 个片段")
    print(f"  合并: 旋转分歧↔RPE {fmt(stats['overall']['rot_vs_rpe'])}, "
          f"旋转分歧↔ATE {fmt(stats['overall']['rot_vs_ate'])}")
    for stride, row in stats["by_stride"].items():
        print(f"  stride {stride}: RPE {fmt(row['rot_vs_rpe'])}, "
              f"ATE {fmt(row['rot_vs_ate'])}")


def _json_safe(value):
    """递归把 NaN/Inf 转为 null，并转换 numpy 标量，允许 allow_nan=False。"""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_json_safe(data), f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def window_identity(seq, stride, frame_idxs):
    return (str(seq), int(stride), tuple(int(i) for i in frame_idxs))


def clip_identity(mw):
    return (mw["seq"], int(mw["group"]), int(mw["stride"]), int(mw["base_idx"]))


def expected_shared_pairs(frame_sets, min_overlap=MIN_OVERLAP):
    """从计划帧集合推导应有共享帧对数，用于判定配对是否完整。"""
    counts = defaultdict(int)
    for frames in frame_sets:
        for pair in combinations(sorted(int(f) for f in frames), 2):
            counts[pair] += 1
    return sum(1 for c in counts.values() if c >= min_overlap)


def build_plan(manifest):
    """按片段整理计划清单，并保证窗口身份全局唯一。"""
    plan = {}
    seen = {}
    for mw in manifest:
        for key in REQUIRED_WINDOW_FIELDS:
            if key not in mw:
                raise ValueError(f"清单行缺字段 {key}: {mw.get('seq')}")
        if "base_idx" not in mw:
            raise ValueError(f"清单行缺 base_idx: {mw['seq']} {mw['frame_idxs']}")
        key = window_identity(mw["seq"], mw["stride"], mw["frame_idxs"])
        if key in seen:
            raise ValueError(f"清单存在重复窗口身份: {key}")
        seen[key] = mw
        ckey = clip_identity(mw)
        offsets = plan.setdefault(ckey, {})
        offset = int(mw["offset"])
        if offset in offsets:
            raise ValueError(f"片段 {ckey} 的 offset {offset} 重复")
        offsets[offset] = mw
    return plan, seen


def index_results(results, manifest_by_identity):
    """结果必须唯一归属清单一行；重复或越界立即报错。"""
    indexed = {}
    for r in results:
        if "frame_idxs" not in r or "seq" not in r or "stride" not in r:
            raise ValueError(f"结果缺身份字段: {r.get('seq')}")
        key = window_identity(r["seq"], r["stride"], r["frame_idxs"])
        if key in indexed:
            raise ValueError(f"结果重复: {key}")
        if key not in manifest_by_identity:
            raise ValueError(f"结果不在当前清单中: {key}")
        indexed[key] = r
    return indexed


def validate_result_identity(r, mw, allow_legacy):
    """新版结果必须与清单逐字段一致；旧结果仅在显式兼容模式下接受。"""
    problems = []
    if int(r.get("group", mw["group"])) != int(mw["group"]):
        problems.append("group")
    if "base_idx" in r and int(r["base_idx"]) != int(mw["base_idx"]):
        problems.append("base_idx")
    if "offset" in r and int(r["offset"]) != int(mw["offset"]):
        problems.append("offset")
    if "timestamps" in r and [int(t) for t in r["timestamps"]] != [int(t) for t in mw["timestamps"]]:
        problems.append("timestamps")
    wid = r.get("window_id")
    if isinstance(wid, dict):
        if int(wid.get("offset", mw["offset"])) != int(mw["offset"]):
            problems.append("window_id.offset")
        if list(wid.get("clip_id", [mw["seq"], mw["base_idx"], mw["stride"]])) != \
                [mw["seq"], int(mw["base_idx"]), int(mw["stride"])]:
            problems.append("window_id.clip_id")
        if [float(t) for t in wid.get("timestamps", mw["timestamps"])] != \
                [float(t) for t in mw["timestamps"]]:
            problems.append("window_id.timestamps")
    if problems:
        raise ValueError(
            f"结果身份与清单冲突: {window_identity(mw['seq'], mw['stride'], mw['frame_idxs'])} "
            f"字段={problems}"
        )

    missing = [k for k in ("base_idx", "offset", "window_id") if k not in r]
    if missing and not allow_legacy:
        raise ValueError(
            f"结果缺身份字段 {missing}, 需显式 --allow-legacy-results 才接受: "
            f"{window_identity(mw['seq'], mw['stride'], mw['frame_idxs'])}"
        )
    return "legacy" if missing else "declared"


def load_gt(seq, cache):
    if seq not in cache:
        path = f"{SEQ_DIR}/{seq}/applanix/camera_poses.csv"
        if not os.path.exists(path):
            cache[seq] = None
        else:
            _, T_wc = load_camera_poses(path)
            cache[seq] = T_wc
    return cache[seq]


def resolve_labels(seq, mw, T_wc_pred, reported, gt_cache):
    """优先用缓存位姿 + 同版 GT 重算标签；无 GT 时退回结果文件并标注来源。"""
    gt_wc = load_gt(seq, gt_cache)
    if gt_wc is None:
        return {
            "ate": reported.get("ate"),
            "rpe_rot": reported.get("rpe_rot_mean"),
            "rpe_trans": reported.get("rpe_trans_mean"),
            "rpe_dir": reported.get("rpe_dir_mean"),
            "source": "reported-no-gt",
            "mismatch": [],
        }

    frame_idxs = [int(i) for i in mw["frame_idxs"]]
    T_gt = np.stack([gt_wc[i] for i in frame_idxs])
    gt_rel = relative_to_start(T_gt)
    pred_rel = relative_to_start(np.asarray(T_wc_pred, dtype=np.float64))
    # compute_ate 返回 (ate, (R, t, s), pred_aligned)，尺度 s 在第二个返回值里
    ate, (R, t, s), _ = compute_ate(pred_rel[:, :3, 3], gt_rel[:, :3, 3], umeyama_align)
    s = float(np.asarray(s, dtype=np.float64).reshape(-1)[0])
    rpe_rot, rpe_trans, rpe_dir = compute_rpe(pred_rel, gt_rel, s)

    recomputed = {
        "ate": float(ate),
        "rpe_rot": float(np.mean(rpe_rot)) if rpe_rot.size else None,
        "rpe_trans": float(np.mean(rpe_trans)) if rpe_trans.size else None,
        "rpe_dir": (float(np.nanmean(rpe_dir))
                    if rpe_dir.size and np.isfinite(rpe_dir).any() else None),
    }
    reported_map = {
        "ate": reported.get("ate"),
        "rpe_rot": reported.get("rpe_rot_mean"),
        "rpe_trans": reported.get("rpe_trans_mean"),
        "rpe_dir": reported.get("rpe_dir_mean"),
    }
    mismatch = []
    for key, value in recomputed.items():
        old = reported_map[key]
        if value is None:
            # 重算不出该标签, 视为不可复现, 需要人工关注
            mismatch.append(key)
            continue
        if not _finite(old):
            # 旧结果本就没有该标签, 不属于冲突
            continue
        scale = max(abs(float(value)), abs(float(old)), 1e-12)
        if abs(float(value) - float(old)) / scale > LABEL_REL_TOL:
            mismatch.append(key)
    recomputed.update({"source": "recomputed", "mismatch": mismatch,
                       "reported": reported_map})
    return recomputed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-only", type=str, default=None,
                    help="只读已有 clip_summary.json 并复算配对统计，不写任何文件")
    ap.add_argument("--results", type=str,
                    default="/var/tmp/ljq2/experiments/bgroup_t6/multi_seq_results.json")
    ap.add_argument("--manifest", type=str,
                    default="/var/tmp/ljq2/experiments/bgroup_t6/bgroup_manifest.json")
    ap.add_argument("--out-dir", type=str,
                    default="/var/tmp/ljq2/experiments/bgroup_t6")
    ap.add_argument("--cache-dir", type=str, default=None,
                    help="逐窗缓存根目录, 默认与 --out-dir 相同")
    ap.add_argument("--allow-legacy-results", action="store_true",
                    help="显式允许缺少 base_idx/offset/window_id 的旧结果")
    args = ap.parse_args()

    if args.summary_only:
        with open(args.summary_only) as f:
            stats = build_paired_stats(json.load(f))
        print_paired_stats(stats)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    cache_dir = args.cache_dir or args.out_dir

    with open(args.manifest) as f:
        manifest = json.load(f)
    with open(args.results) as f:
        results = json.load(f)

    from infer.cache import load_window_cache, make_clip_id, make_window_id
    from signals.confidence_stats import variation_coefficient

    plan, manifest_by_identity = build_plan(manifest)
    indexed = index_results(results, manifest_by_identity)

    # 1) 逐窗解析: 身份校验 + 缓存加载 + 标签重算
    gt_cache = {}
    resolved = defaultdict(dict)
    n_cache_ok = 0
    n_cache_fail = 0
    label_mismatches = []
    legacy_results = 0

    for key, r in indexed.items():
        mw = manifest_by_identity[key]
        source = validate_result_identity(r, mw, args.allow_legacy_results)
        if source == "legacy":
            legacy_results += 1
        ckey = clip_identity(mw)
        offset = int(mw["offset"])
        clip_id = make_clip_id(mw["seq"], int(mw["base_idx"]), mw["stride"])
        wid = make_window_id(clip_id, offset, mw["timestamps"])
        hit = load_window_cache(cache_dir, clip_id, wid, expected=mw)
        if hit is None:
            n_cache_fail += 1
            resolved[ckey][offset] = {"mw": mw, "result": r, "cache": None}
            continue
        n_cache_ok += 1
        depth_pf = np.asarray(hit["poses"]["depth_conf_pf"], dtype=np.float64)
        world_pf = np.asarray(hit["poses"]["world_conf_pf"], dtype=np.float64)
        T_wc = np.asarray(hit["poses"]["T_wc"], dtype=np.float64)
        labels = resolve_labels(mw["seq"], mw, T_wc, r, gt_cache)
        if labels["source"] == "recomputed" and labels["mismatch"]:
            label_mismatches.append({
                "identity": list(key),
                "fields": labels["mismatch"],
                "reported": labels.get("reported"),
            })
        resolved[ckey][offset] = {
            "mw": mw,
            "result": r,
            "cache": hit,
            "T_wc": T_wc,
            "labels": labels,
            "depth_cv": variation_coefficient(depth_pf),
            "world_cv": variation_coefficient(world_pf),
            "dc": hit["scores"].get("mean_depth_consistency_error"),
            "identity_source": source,
        }

    # 2) 逐片段判定协议与完整性; 主表只收严格完整片段
    pair_rows = []
    incomplete_pair_rows = []
    clip_summary = []
    diagnostics = []
    counts = defaultdict(int)

    for ckey in sorted(plan.keys()):
        seq, group, stride, base = ckey
        planned_offsets = sorted(plan[ckey].keys())
        windows = resolved.get(ckey, {})
        actual_offsets = sorted(windows.keys())
        ready_offsets = [o for o in planned_offsets if plan[ckey][o].get("ready", True)]
        cache_ok_offsets = [o for o in actual_offsets if windows[o]["cache"] is not None]
        missing_offsets = [o for o in planned_offsets if o not in windows]
        cache_failed = [o for o in actual_offsets if windows[o]["cache"] is None]

        protocol = None
        for name, (required, ref) in PROTOCOLS.items():
            if frozenset(planned_offsets) == required:
                protocol, ref_offset = name, ref
                break

        is_complete = (protocol is not None
                       and not missing_offsets
                       and not cache_failed
                       and set(actual_offsets) == set(planned_offsets))

        base_diag = {
            "seq": seq, "group": group, "stride": stride, "base": base,
            "planned_offsets": planned_offsets,
            "ready_offsets": ready_offsets,
            "inferred_offsets": actual_offsets,
            "cache_ok_offsets": cache_ok_offsets,
            "missing_offsets": missing_offsets,
            "cache_failed_offsets": cache_failed,
            "in_coverage_denominator": True,
        }

        if not is_complete:
            reason = ("unsupported_offsets" if protocol is None
                      else "missing_windows" if missing_offsets
                      else "cache_failed")
            counts["incomplete_clips"] += 1
            if not actual_offsets:
                counts["never_inferred_clips"] += 1
            base_diag["reason"] = reason
            diagnostics.append(base_diag)
            # 补充诊断: 已推理窗口两两一致性, 明确标注实际偏移
            avail = [windows[o] for o in actual_offsets if windows[o]["cache"] is not None]
            if len(avail) >= 2:
                cons = all_pairs_consistency(
                    [{"offset": w["mw"]["offset"], "frame_idxs": w["mw"]["frame_idxs"],
                      "T_wc": w["T_wc"]} for w in avail],
                    min_overlap=MIN_OVERLAP,
                )
                for pair_key, info in cons["per_pair"].items():
                    incomplete_pair_rows.append({
                        "seq": seq, "group": group, "stride": stride, "base": base,
                        "pair": pair_key,
                        "rot_consistency": info["rot"],
                        "trans_dir_consistency": info["trans"],
                        "n_windows": info["n"],
                        "actual_offsets": "|".join(str(o) for o in actual_offsets),
                        "reason": reason,
                    })
            continue

        ordered = [windows[o] for o in planned_offsets]
        wins_sorted = [{"offset": w["mw"]["offset"],
                        "frame_idxs": w["mw"]["frame_idxs"],
                        "T_wc": w["T_wc"]} for w in ordered]
        cons = all_pairs_consistency(wins_sorted, min_overlap=MIN_OVERLAP)
        scale = sync_window_scale(wins_sorted, ref_offset=ref_offset)

        exp_pairs = expected_shared_pairs(
            [w["mw"]["frame_idxs"] for w in ordered], MIN_OVERLAP)
        pairs_complete = (cons["n_pairs_used"] == exp_pairs)
        scale_ok = all(scale["scale_valid"].get(o, False)
                       for o in planned_offsets if o != ref_offset)
        rot_comparable = _finite(cons["mean_rot_consistency"])
        optimizable = bool(pairs_complete and scale_ok and rot_comparable)

        for pair_key, info in cons["per_pair"].items():
            pair_rows.append({
                "seq": seq, "group": group, "stride": stride, "base": base,
                "pair": pair_key,
                "rot_consistency": info["rot"],
                "trans_dir_consistency": info["trans"],
                "n_windows": info["n"],
                "actual_offsets": "|".join(str(o) for o in planned_offsets),
            })

        ate_mean, n_ate = _finite_mean_count([w["labels"]["ate"] for w in ordered])
        rpe_rot_mean, n_rpe_rot = _finite_mean_count([w["labels"]["rpe_rot"] for w in ordered])
        rpe_trans_mean, n_rpe_trans = _finite_mean_count([w["labels"]["rpe_trans"] for w in ordered])
        rpe_dir_mean, n_rpe_dir = _finite_mean_count([w["labels"]["rpe_dir"] for w in ordered])
        dcv_mean, n_dcv = _finite_mean_count([w["depth_cv"] for w in ordered])
        wcv_mean, n_wcv = _finite_mean_count([w["world_cv"] for w in ordered])
        dc_mean, n_dc = _finite_mean_count([w["dc"] for w in ordered])

        counts["complete_clips"] += 1
        if rot_comparable:
            counts["comparable_clips"] += 1
        if optimizable:
            counts["optimizable_clips"] += 1

        clip_summary.append({
            "protocol": protocol,
            "seq": seq, "group": group, "stride": stride, "base": base,
            "offsets": planned_offsets,
            "ref_offset": ref_offset,
            "n_windows": len(ordered),
            "identity_sources": sorted({w["identity_source"] for w in ordered}),
            "label_sources": sorted({w["labels"]["source"] for w in ordered}),
            "mean_rot_consistency": cons["mean_rot_consistency"],
            "mean_trans_dir_consistency": cons["mean_trans_dir_consistency"],
            "n_shared_pairs": cons["n_pairs_used"],
            "expected_shared_pairs": exp_pairs,
            "pairs_complete": pairs_complete,
            "scale": scale["scale"],
            "scale_valid": scale["scale_valid"],
            "n_valid_ratios": scale["n_valid_ratios"],
            "ratio_iqr": scale["ratio_iqr"],
            "rot_comparable": rot_comparable,
            "scale_ok": scale_ok,
            "optimizable": optimizable,
            "avg_ate": ate_mean, "n_ate": n_ate,
            "avg_rpe_rot": rpe_rot_mean, "n_rpe_rot": n_rpe_rot,
            "avg_rpe_trans": rpe_trans_mean, "n_rpe_trans": n_rpe_trans,
            "avg_rpe_dir": rpe_dir_mean, "n_rpe_dir": n_rpe_dir,
            "avg_depth_cv": dcv_mean, "n_depth_cv": n_dcv,
            "avg_world_cv": wcv_mean, "n_world_cv": n_wcv,
            "avg_depth_consistency": dc_mean, "n_depth_consistency": n_dc,
        })

    # 3) 覆盖率: 分母来自计划清单, 不随结果缺失而收缩
    coverage = {
        "protocols": {name: sorted(required) for name, (required, _) in PROTOCOLS.items()},
        "planned_clips": len(plan),
        "planned_windows": len(manifest),
        "ready_windows": sum(1 for mw in manifest if mw.get("ready", True)),
        "inferred_windows": len(indexed),
        "cache_ok_windows": n_cache_ok,
        "cache_failed_windows": n_cache_fail,
        "legacy_result_windows": legacy_results,
        "complete_clips": counts["complete_clips"],
        "comparable_clips": counts["comparable_clips"],
        "optimizable_clips": counts["optimizable_clips"],
        "incomplete_clips": counts["incomplete_clips"],
        "never_inferred_clips": counts["never_inferred_clips"],
        "label_mismatch_windows": len(label_mismatches),
    }

    # 4) 原子写出全部产物
    csv_fields = ["seq", "group", "stride", "base", "pair", "rot_consistency",
                  "trans_dir_consistency", "n_windows", "actual_offsets"]
    csv_path = os.path.join(args.out_dir, "pair_observations.csv")
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(pair_rows)
    os.replace(tmp, csv_path)

    inc_path = os.path.join(args.out_dir, "pair_observations_incomplete.csv")
    tmp = inc_path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields + ["reason"])
        writer.writeheader()
        writer.writerows(incomplete_pair_rows)
    os.replace(tmp, inc_path)

    summary_path = os.path.join(args.out_dir, "clip_summary.json")
    _write_json(summary_path, clip_summary)
    stats = build_paired_stats(clip_summary)
    stats_path = os.path.join(args.out_dir, "paired_stats.json")
    _write_json(stats_path, stats)
    diag_path = os.path.join(args.out_dir, "clip_diagnostics.json")
    _write_json(diag_path, diagnostics)
    cov_path = os.path.join(args.out_dir, "coverage.json")
    _write_json(cov_path, coverage)
    if label_mismatches:
        _write_json(os.path.join(args.out_dir, "label_mismatches.json"), label_mismatches)

    print("B 组后处理完成:")
    print(f"  片段: 计划 {coverage['planned_clips']}, 严格完整 {coverage['complete_clips']}, "
          f"可比较 {coverage['comparable_clips']}, 可优化 {coverage['optimizable_clips']}, "
          f"不完整 {coverage['incomplete_clips']}")
    print(f"  窗口: 计划 {coverage['planned_windows']}, 推理 {coverage['inferred_windows']}, "
          f"缓存通过 {n_cache_ok}, 缓存失败 {n_cache_fail}")
    if label_mismatches:
        print(f"  标签不一致(已改用重算值): {len(label_mismatches)} 窗")
    print(f"  主表帧对 {len(pair_rows)} 行, 诊断帧对 {len(incomplete_pair_rows)} 行")
    print(f"  输出: {csv_path}, {summary_path}, {stats_path}, {diag_path}, {cov_path}")

    if pair_rows:
        rot_vals = [float(r["rot_consistency"]) for r in pair_rows
                    if _finite(r["rot_consistency"])]
        trans_vals = [float(r["trans_dir_consistency"]) for r in pair_rows
                      if _finite(r["trans_dir_consistency"])]
        if rot_vals:
            print(f"  旋转一致性 (median/mean): {np.median(rot_vals):.4f} / "
                  f"{np.mean(rot_vals):.4f}° (n={len(rot_vals)})")
        if trans_vals:
            print(f"  平移方向一致性 (median/mean): {np.median(trans_vals):.4f} / "
                  f"{np.mean(trans_vals):.4f}° (n={len(trans_vals)})")
    print_paired_stats(stats)


if __name__ == "__main__":
    main()
