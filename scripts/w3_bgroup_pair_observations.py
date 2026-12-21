"""
scripts/w3_bgroup_pair_observations.py — B 组滑窗后处理 (T6)

对 T6 75 窗推理结果:
  1. 按 clip_id 分组 (同一 clip 的 W0/W1 落一起)
  2. 对每个 clip 调 all_pairs_consistency → 共享物理帧对的旋转/平移方向一致性
  3. 调 sync_window_scale → W0/W1 的尺度系数
  4. 输出:
       pair_observations.csv  每行 (clip, pair_phys_idx, rot_err, trans_err, n_windows)
       clip_summary.json      每 clip 一致性分数 + 尺度系数
"""
import os, json, argparse, csv, math
from collections import defaultdict

import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from signals.multiview_consistency import all_pairs_consistency
from geometry.window_scale import sync_window_scale


def _finite(value):
    if value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _finite_mean(values):
    valid = [float(v) for v in values if _finite(v)]
    return float(np.mean(valid)) if valid else float("nan")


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
    if isinstance(value, (list, tuple)):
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
    args = ap.parse_args()

    if args.summary_only:
        with open(args.summary_only) as f:
            stats = build_paired_stats(json.load(f))
        print_paired_stats(stats)
        return

    os.makedirs(args.out_dir, exist_ok=True)

    results = json.load(open(args.results))
    manifest = json.load(open(args.manifest))

    # 以完整帧序列、步长和序列唯一关联结果与清单，禁止缺省时把 offset 当 0。
    manifest_by_identity = defaultdict(list)
    for mw in manifest:
        key = (mw["seq"], int(mw["stride"]), tuple(int(i) for i in mw["frame_idxs"]))
        manifest_by_identity[key].append(mw)

    from infer.cache import load_window_cache, make_clip_id, make_window_id
    from signals.confidence_stats import variation_coefficient

    clips = defaultdict(list)
    for r in results:
        key = (r["seq"], int(r["stride"]), tuple(int(i) for i in r["frame_idxs"]))
        matches = manifest_by_identity.get(key, [])
        if len(matches) != 1:
            raise ValueError(f"结果无法唯一关联清单: {key}, 匹配数={len(matches)}")
        mw = matches[0]
        offset = int(mw["offset"])
        base = int(mw.get("base_idx", mw["frame_idxs"][0] - offset * mw["stride"]))
        cid = make_clip_id(mw["seq"], base, mw["stride"])
        wid = make_window_id(cid, offset, mw["timestamps"])
        hit = load_window_cache(args.out_dir, cid, wid, expected=mw)
        if hit is None:
            raise RuntimeError(f"缓存缺失或身份校验失败: {cid}, offset={offset}")
        depth_pf = np.asarray(hit["poses"]["depth_conf_pf"], dtype=np.float64)
        world_pf = np.asarray(hit["poses"]["world_conf_pf"], dtype=np.float64)
        clips[(mw["seq"], base, int(mw["stride"]), int(mw["group"]))].append({
            "offset": offset,
            "frame_idxs": mw["frame_idxs"],
            "T_wc": np.asarray(hit["poses"]["T_wc"], dtype=np.float64),
            "ate": r["ate"],
            "rpe_rot": r["rpe_rot_mean"],
            "rpe_trans": r["rpe_trans_mean"],
            "rpe_dir": r["rpe_dir_mean"],
            "depth_cv": variation_coefficient(depth_pf),
            "world_cv": variation_coefficient(world_pf),
            "dc": hit["scores"].get("mean_depth_consistency_error"),
        })

    # 处理每个 clip
    pair_rows = []
    clip_summary = []

    for (seq, base, stride, group), wins in sorted(clips.items()):
        # 按 offset 排序
        wins_sorted = sorted(wins, key=lambda w: w["offset"])

        # 1) 全帧对一致性
        cons = all_pairs_consistency(wins_sorted, min_overlap=2)

        # 2) 尺度同步：双窗以 offset 0 为参考，正式三窗以中间 offset 2 为参考。
        if len(wins_sorted) >= 2:
            offsets = {w["offset"] for w in wins_sorted}
            ref_offset = 2 if 2 in offsets else 0
            scale = sync_window_scale(wins_sorted, ref_offset=ref_offset)
        else:
            scale = {"scale": {}, "shared_pairs": []}

        # 3) 收集共享物理对的明细
        for pair_key, info in cons["per_pair"].items():
            pair_rows.append({
                "seq": seq,
                "group": group,
                "stride": stride,
                "base": base,
                "pair": pair_key,
                "rot_consistency": info["rot"],
                "trans_dir_consistency": info["trans"],
                "n_windows": info["n"],
            })

        clip_summary.append({
            "seq": seq,
            "group": group,
            "stride": stride,
            "base": base,
            "n_windows": len(wins_sorted),
            "mean_rot_consistency": cons["mean_rot_consistency"],
            "mean_trans_dir_consistency": cons["mean_trans_dir_consistency"],
            "n_shared_pairs": cons["n_pairs_used"],
            "scale": scale["scale"],
            "scale_valid": scale.get("scale_valid", {}),
            "n_valid_ratios": scale.get("n_valid_ratios", {}),
            "ratio_iqr": scale.get("ratio_iqr", {}),
            "ref_offset": scale.get("ref_offset"),
            "avg_ate": _finite_mean([w["ate"] for w in wins_sorted]),
            "avg_rpe_rot": _finite_mean([w["rpe_rot"] for w in wins_sorted]),
            "avg_rpe_trans": _finite_mean([w["rpe_trans"] for w in wins_sorted]),
            "avg_rpe_dir": _finite_mean([w["rpe_dir"] for w in wins_sorted]),
            "avg_depth_cv": _finite_mean([w["depth_cv"] for w in wins_sorted]),
            "avg_world_cv": _finite_mean([w["world_cv"] for w in wins_sorted]),
            "avg_depth_consistency": _finite_mean([w["dc"] for w in wins_sorted]),
        })

    # 写 pair_observations.csv、clip_summary.json 和配对统计（均原子替换）
    csv_path = os.path.join(args.out_dir, "pair_observations.csv")
    csv_tmp = csv_path + ".tmp"
    with open(csv_tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()) if pair_rows else [
            "seq", "group", "stride", "base", "pair",
            "rot_consistency", "trans_dir_consistency", "n_windows",
        ])
        writer.writeheader()
        writer.writerows(pair_rows)
    os.replace(csv_tmp, csv_path)

    summary_path = os.path.join(args.out_dir, "clip_summary.json")
    _write_json(summary_path, clip_summary)
    stats = build_paired_stats(clip_summary)
    stats_path = os.path.join(args.out_dir, "paired_stats.json")
    _write_json(stats_path, stats)

    print(f"B 组后处理完成:")
    print(f"  clips: {len(clip_summary)}")
    print(f"  pair rows: {len(pair_rows)}")
    print(f"  输出: {csv_path}, {summary_path}, {stats_path}")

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
