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
import os, json, argparse
from collections import defaultdict

import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from signals.multiview_consistency import all_pairs_consistency
from geometry.window_scale import sync_window_scale

# 从 manifest 反推 clip_id
def clip_key(r):
    seq = r["seq"]
    stride = r["stride"]
    offset = int(r.get("offset", 0))
    base = r["frame_idxs"][0] - offset * stride
    return (seq, r["group"], stride, base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=str,
                    default="/var/tmp/ljq2/experiments/bgroup_t6/multi_seq_results.json")
    ap.add_argument("--manifest", type=str,
                    default="/var/tmp/ljq2/experiments/bgroup_t6/bgroup_manifest.json")
    ap.add_argument("--out-dir", type=str,
                    default="/var/tmp/ljq2/experiments/bgroup_t6")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    results = json.load(open(args.results))
    manifest = json.load(open(args.manifest))

    # 建立 (seq, frame_idxs_first, stride) -> offset 的映射 (from manifest)
    frame_key = lambda seq, idxs, stride: (seq, idxs[0], stride)
    offset_map = {frame_key(mw["seq"], mw["frame_idxs"], mw["stride"]): mw["offset"]
                  for mw in manifest}

    # 读 manifest 拿到真实 T_wc (从缓存加载, 路径 = run_dir/clip_dir/offX/)
    from infer.cache import make_clip_id, clip_dirname, window_dirname

    # 按 clip 分组
    clips = defaultdict(list)
    for r in results:
        seq = r["seq"]
        stride = r["stride"]
        # 从 manifest 反查 offset
        key = frame_key(seq, r["frame_idxs"], stride)
        offset = int(offset_map.get(key, 0))
        base = r["frame_idxs"][0] - offset * stride
        cid = make_clip_id(seq, base, stride)

        cdir = clip_dirname(cid)
        wdir = window_dirname({"offset": offset})
        npz_path = os.path.join(args.out_dir, cdir, wdir, "poses.npz")
        if not os.path.exists(npz_path):
            print(f"  警告: 缓存缺失 {cdir}/{wdir}")
            continue
        npz = np.load(npz_path)
        T_wc = np.asarray(npz["T_wc"], dtype=np.float64)
        clips[(seq, base, stride, r["group"])].append({
            "offset": offset,
            "frame_idxs": r["frame_idxs"],
            "T_wc": T_wc,
            "ate": r["ate"],
            "rpe_rot": r["rpe_rot_mean"],
        })

    # 处理每个 clip
    pair_rows = []
    clip_summary = []

    for (seq, base, stride, group), wins in sorted(clips.items()):
        # 按 offset 排序
        wins_sorted = sorted(wins, key=lambda w: w["offset"])

        # 1) 全帧对一致性
        cons = all_pairs_consistency(wins_sorted, min_overlap=2)

        # 2) 尺度同步 (要求 2 窗以上)
        if len(wins_sorted) >= 2:
            scale = sync_window_scale(wins_sorted, ref_offset=0)
        else:
            scale = {"scale": {}, "shared_pairs": []}

        # 3) 收集共享物理对的明细
        n_shared_phys_pairs = 0
        for pair_key, info in cons["per_pair"].items():
            n_shared_phys_pairs += 1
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
            "avg_ate": float(np.mean([w["ate"] for w in wins_sorted])),
            "avg_rpe_rot": float(np.mean([w["rpe_rot"] for w in wins_sorted])),
        })

    # 写 pair_observations.csv
    csv_path = os.path.join(args.out_dir, "pair_observations.csv")
    import csv
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()) if pair_rows else [
            "seq", "group", "stride", "base", "pair",
            "rot_consistency", "trans_dir_consistency", "n_windows",
        ])
        writer.writeheader()
        writer.writerows(pair_rows)

    # 写 clip_summary.json
    summary_path = os.path.join(args.out_dir, "clip_summary.json")
    json.dump(clip_summary, open(summary_path, "w"), indent=2)

    # 打印统计
    print(f"B 组后处理完成:")
    print(f"  clips: {len(clip_summary)}")
    print(f"  pair rows: {len(pair_rows)}")
    print(f"  输出: {csv_path}, {summary_path}")

    # 关键统计
    if pair_rows:
        rot_vals = [r["rot_consistency"] for r in pair_rows
                    if r["rot_consistency"] is not None and not np.isnan(r["rot_consistency"])]
        trans_vals = [r["trans_dir_consistency"] for r in pair_rows
                      if r["trans_dir_consistency"] is not None and not np.isnan(r["trans_dir_consistency"])]
        print(f"  旋转一致性 (median/mean): {np.median(rot_vals):.2f} / {np.mean(rot_vals):.2f}° (n={len(rot_vals)})")
        print(f"  平移方向一致性 (median/mean): {np.median(trans_vals):.2f} / {np.mean(trans_vals):.2f}° (n={len(trans_vals)})")

    if clip_summary:
        # 一致性分数与难度指标的 Spearman
        rot_conc = [c["mean_rot_consistency"] for c in clip_summary
                    if c["mean_rot_consistency"] is not None and not np.isnan(c["mean_rot_consistency"])]
        rpe = [c["avg_rpe_rot"] for c in clip_summary
               if c["avg_rpe_rot"] is not None and not np.isnan(c["avg_rpe_rot"])]
        ate = [c["avg_ate"] for c in clip_summary
               if c["avg_ate"] is not None and not np.isnan(c["avg_ate"])]
        print(f"\n  clip Spearman: rot_consistency ↔ RPE_rot = {spearman(rot_conc, rpe):.4f}")
        print(f"                 rot_consistency ↔ ATE     = {spearman(rot_conc, ate):.4f}")


def spearman(x, y):
    from scipy.stats import spearmanr
    mask = [i for i, (a, b) in enumerate(zip(x, y))
            if not (np.isnan(a) if isinstance(a, float) else False)
            and not (np.isnan(b) if isinstance(b, float) else False)]
    if len(mask) < 3:
        return float("nan")
    x = [x[i] for i in mask]
    y = [y[i] for i in mask]
    r, _ = spearmanr(x, y)
    return float(r)


if __name__ == "__main__":
    main()
