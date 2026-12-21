"""
scripts/w4_edge_scoring.py — 阶段 2: 同一帧对多来源的离线评分与选优评估

回答的问题:
  同一对图像在不同窗口里得到多组相对位姿, 看不到 GT 时能否选出误差更小的一组?

流程:
  1. 读三窗口缓存, 以 offset=2 为参考做尺度同步 (sync_window_scale, 不用 GT)
  2. 展开每条相邻边在每个来源窗口中的相对位姿 Z_ij = inv(T_wc_i) @ T_wc_j
  3. 计算窗口特征 (D_CV/DC/1-VR) 与来源分歧 (E_rot/E_dir)
  4. 用开发集经验百分位把特征映射到 0-1, 合成旋转风险 S_R 与平移风险 S_t
  5. 评分完成后才关联 GT, 评估 Top-1 命中率与平均误差 (随机 / 评分 / Oracle)

输出:
  edge_candidates.csv   每个 (边, 来源) 一行, 含特征、分歧、风险与 GT 误差
  stage2_summary.json   四项任务的主表 + 分步长 + 三来源窗口特征对照
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infer.cache import load_window_cache, make_clip_id, make_window_id
from geometry.boreas_gt import load_camera_poses
from geometry.pose import relative_pose
from geometry.window_scale import sync_window_scale
from eval.pose_metrics import rot_deg
from signals.confidence_stats import variation_coefficient

SEQ_DIR = "/var/tmp/ljq2/data/boreas"
REF_OFFSET = 2
DIR_EPS = 1e-9          # 平移长度低于此值方向无定义
TIE_TOL = 1e-9

WINDOW_FEATURES = ("d_cv", "dc", "inv_vr")
DIVERGENCE_FEATURES = ("e_rot", "e_dir")


def _finite(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def fit_percentile(values):
    """开发集经验百分位 (mid-rank), 返回把新值映射到 0-1 的函数。"""
    clean = np.array([float(v) for v in values if _finite(v)], dtype=np.float64)
    clean.sort()

    def pct(x):
        if not _finite(x) or clean.size == 0:
            return None
        lo = int(np.searchsorted(clean, float(x), side="left"))
        hi = int(np.searchsorted(clean, float(x), side="right"))
        return float((lo + hi) / 2.0 / clean.size)

    return pct


def _mean_finite(values):
    valid = [float(v) for v in values if _finite(v)]
    return float(np.mean(valid)) if valid else None


def _dir_angle(t_a, t_b):
    """两平移向量夹角(度), 任一近零则返回 None。"""
    na, nb = float(np.linalg.norm(t_a)), float(np.linalg.norm(t_b))
    if na < DIR_EPS or nb < DIR_EPS:
        return None
    cosang = float(np.clip(np.dot(t_a, t_b) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosang)))


def load_clip_windows(manifest, cache_dir):
    """按片段聚合已校验的缓存窗口。"""
    clips = defaultdict(dict)
    for mw in manifest:
        if not mw.get("ready", True):
            continue
        clip_id = make_clip_id(mw["seq"], mw["base_idx"], mw["stride"])
        wid = make_window_id(clip_id, mw["offset"], mw["timestamps"])
        hit = load_window_cache(cache_dir, clip_id, wid, expected=mw)
        if hit is None:
            continue
        keys = (mw["seq"], int(mw["group"]), int(mw["stride"]), int(mw["base_idx"]))
        scores = hit["scores"]
        d_cv = scores.get("depth_cv")
        if not _finite(d_cv):
            d_cv = variation_coefficient(hit["poses"]["depth_conf_pf"])
        clips[keys][int(mw["offset"])] = {
            "frame_idxs": [int(i) for i in mw["frame_idxs"]],
            "T_wc": np.asarray(hit["poses"]["T_wc"], dtype=np.float64),
            "d_cv": d_cv,
            "dc": scores.get("mean_depth_consistency_error"),
            "vr": scores.get("mean_valid_ratio"),
        }
    return clips


def build_candidates(clips, min_sources=2):
    """展开所有 (边, 来源)。min_sources=1 时也保留单来源边 (轨迹拼接需要)。"""
    rows = []
    skipped = defaultdict(int)
    for (seq, group, stride, base), windows in sorted(clips.items()):
        if REF_OFFSET not in windows or len(windows) < 2:
            skipped["no_ref_offset"] += 1
            continue
        ordered = [{"offset": o, "frame_idxs": w["frame_idxs"], "T_wc": w["T_wc"]}
                   for o, w in sorted(windows.items())]
        try:
            scale = sync_window_scale(ordered, ref_offset=REF_OFFSET)
        except ValueError:
            skipped["scale_failed"] += 1
            continue

        # 尺度同步后的位姿 (仅平移乘系数, 旋转不变)
        scaled = {o: scale["T_wc_scaled"][o] for o in windows}
        nodes = sorted({i for w in windows.values() for i in w["frame_idxs"]})
        edges = list(zip(nodes[:-1], nodes[1:]))

        # 每个来源对每条边的相对位姿
        z_by_edge = defaultdict(dict)
        for offset, w in windows.items():
            local = {int(f): k for k, f in enumerate(w["frame_idxs"])}
            T = scaled[offset]
            for i, j in edges:
                if i in local and j in local:
                    z_by_edge[(i, j)][offset] = relative_pose(T[local[i]], T[local[j]])

        for (i, j), zs in z_by_edge.items():
            if len(zs) < min_sources:
                continue
            for offset, Z in zs.items():
                others = [zo for o, zo in zs.items() if o != offset]
                e_rot = _mean_finite([rot_deg(Z[:3, :3], zo[:3, :3]) for zo in others])
                e_dir = _mean_finite([_dir_angle(Z[:3, 3], zo[:3, 3]) for zo in others])
                w = windows[offset]
                rows.append({
                    "seq": seq, "group": group, "stride": stride, "base": base,
                    "i": int(i), "j": int(j), "offset": int(offset),
                    "n_sources": len(zs),
                    "d_cv": w["d_cv"], "dc": w["dc"], "vr": w["vr"],
                    "inv_vr": (None if not _finite(w["vr"]) else 1.0 - float(w["vr"])),
                    "e_rot": e_rot, "e_dir": e_dir,
                    "scale_offset": scale["scale"].get(offset, 1.0),
                    "scale_valid": bool(scale["scale_valid"].get(offset, offset == REF_OFFSET)),
                    "_Z": Z,
                })
    return rows, skipped


def fit_scores(rows):
    """在给定候选集上拟合各特征的经验百分位函数。"""
    return {name: fit_percentile([r[name] for r in rows])
            for name in WINDOW_FEATURES + DIVERGENCE_FEATURES}


def apply_scores(rows, pct):
    """用已拟合的百分位合成风险分数。窗口特征由窗口继承, 双来源时去掉分歧项。"""
    for r in rows:
        for name, fn in pct.items():
            r[f"p_{name}"] = fn(r.get(name))

    def mean_of(values):
        valid = [v for v in values if _finite(v)]
        return float(np.mean(valid)) if valid else None

    for r in rows:
        three = r["n_sources"] >= 3
        if three:
            r["s_rot"] = mean_of([r["p_d_cv"], r["p_e_rot"]])
            r["s_trans"] = mean_of([r["p_dc"], r["p_inv_vr"], r["p_e_dir"]])
        else:
            # 双来源: 两边看到的分歧完全相同, 删去分歧项
            r["s_rot"] = r["p_d_cv"]
            r["s_trans"] = mean_of([r["p_dc"], r["p_inv_vr"]])
        # 三来源对照: 只用窗口特征, 量化第三个窗口带来多少信息
        if three:
            r["s_rot_win"] = r["p_d_cv"]
            r["s_trans_win"] = mean_of([r["p_dc"], r["p_inv_vr"]])
        else:
            r["s_rot_win"] = None
            r["s_trans_win"] = None
    return pct


def score_candidates(rows):
    """在候选集自身上拟合并打分。"""
    return apply_scores(rows, fit_scores(rows))


def attach_gt(rows):
    """评分完成后才关联 GT 误差。"""
    gt_cache = {}
    for r in rows:
        seq = r["seq"]
        if seq not in gt_cache:
            path = f"{SEQ_DIR}/{seq}/applanix/camera_poses.csv"
            gt_cache[seq] = load_camera_poses(path)[1] if os.path.exists(path) else None
        T_gt = gt_cache[seq]
        if T_gt is None:
            r["gt_rot_err_deg"] = None
            r["gt_dir_err_deg"] = None
            r["dir_valid"] = 0
            continue
        Z_gt = relative_pose(T_gt[r["i"]], T_gt[r["j"]])
        Zp = r["_Z"]
        r["gt_rot_err_deg"] = rot_deg(Zp[:3, :3], Z_gt[:3, :3])
        ang = _dir_angle(Zp[:3, 3], Z_gt[:3, 3])
        r["gt_dir_err_deg"] = ang
        r["dir_valid"] = 1 if ang is not None else 0


def evaluate(rows, score_key, err_key, n_sources=None):
    """按边聚合 Top-1 与误差；随机基线只在实际可评边上计算，并正确处理并列。"""
    grouped = defaultdict(list)
    missing_error = 0
    for r in rows:
        if n_sources is not None and r["n_sources"] != n_sources:
            continue
        key = (r["seq"], r["group"], r["stride"], r["i"], r["j"])
        grouped[key].append(r)
        if not _finite(r.get(err_key)):
            missing_error += 1

    hits = 0
    edges = 0
    skipped_edges = 0
    tie_edges = 0
    sel_err, rand_err, oracle_err, random_top1 = [], [], [], []
    for _, all_cands in grouped.items():
        cands = [c for c in all_cands if _finite(c.get(err_key))]
        if len(cands) < 2:
            skipped_edges += 1
            continue
        scored = [c for c in cands if _finite(c.get(score_key))]
        if not scored:
            skipped_edges += 1
            continue
        edges += 1
        errors = np.array([float(c[err_key]) for c in cands])
        best = float(errors.min())
        optimal = np.abs(errors - best) <= TIE_TOL
        n_optimal = int(optimal.sum())
        if n_optimal > 1:
            tie_edges += 1
        random_top1.append(n_optimal / len(cands))

        pick = min(scored, key=lambda c: (float(c[score_key]), c["offset"]))
        if abs(float(pick[err_key]) - best) <= TIE_TOL:
            hits += 1
        sel_err.append(float(pick[err_key]))
        rand_err.append(float(errors.mean()))
        oracle_err.append(best)

    result = {
        "n_edges": edges,
        "n_skipped_edges": skipped_edges,
        "n_missing_error_candidates": missing_error,
        "n_tie_edges": tie_edges,
        "top1_score": hits / edges if edges else None,
        "mean_selected": float(np.mean(sel_err)) if edges else None,
        "mean_random": float(np.mean(rand_err)) if edges else None,
        "mean_oracle": float(np.mean(oracle_err)) if edges else None,
        "expected_random_top1": float(np.mean(random_top1)) if edges else None,
    }
    return result


def summarize(rows, strides):
    tasks = [("rotation", "s_rot", "gt_rot_err_deg"),
             ("translation_dir", "s_trans", "gt_dir_err_deg")]
    main = []
    aggregate = []
    for task, score_key, err_key in tasks:
        for n_src in (2, 3):
            res = evaluate(rows, score_key, err_key, n_sources=n_src)
            res.update({"task": task, "score": score_key, "error": err_key,
                        "n_sources": n_src})
            main.append(res)
        mixed = evaluate(rows, score_key, err_key)
        mixed.update({"task": task, "score": score_key, "error": err_key,
                      "n_sources": "mixed"})
        aggregate.append(mixed)

    control = evaluate(rows, "s_rot_win", "gt_rot_err_deg", n_sources=3)
    control_trans = evaluate(rows, "s_trans_win", "gt_dir_err_deg", n_sources=3)
    by_stride = {}
    for stride in strides:
        subset = [r for r in rows if int(r["stride"]) == stride]
        by_stride[str(stride)] = {
            "rotation_two": evaluate(subset, "s_rot", "gt_rot_err_deg", 2),
            "rotation_three": evaluate(subset, "s_rot", "gt_rot_err_deg", 3),
            "translation_dir_two": evaluate(subset, "s_trans", "gt_dir_err_deg", 2),
            "translation_dir_three": evaluate(subset, "s_trans", "gt_dir_err_deg", 3),
        }
    by_seq = {}
    for seq in sorted({r["seq"] for r in rows}):
        subset = [r for r in rows if r["seq"] == seq]
        by_seq[seq] = {
            "rotation_two": evaluate(subset, "s_rot", "gt_rot_err_deg", 2),
            "rotation_three": evaluate(subset, "s_rot", "gt_rot_err_deg", 3),
            "translation_dir_two": evaluate(subset, "s_trans", "gt_dir_err_deg", 2),
            "translation_dir_three": evaluate(subset, "s_trans", "gt_dir_err_deg", 3),
        }
    return {
        "n_candidates": len(rows),
        "n_clips": len({(r["seq"], r["group"], r["stride"], r["base"]) for r in rows}),
        "by_task": main,
        "aggregate": aggregate,
        "window_only_control": {"rotation_three": control,
                                "translation_dir_three": control_trans},
        "by_stride": by_stride,
        "by_seq": by_seq,
    }


def _fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct_or_blank(value):
    return "" if not _finite(value) else f"{float(value):.6f}"


def write_csv(path, rows):
    fields = [
        "seq", "group", "stride", "base", "i", "j", "offset", "n_sources",
        "d_cv", "dc", "vr", "inv_vr", "e_rot", "e_dir",
        "p_d_cv", "p_dc", "p_inv_vr", "p_e_rot", "p_e_dir",
        "s_rot", "s_trans", "s_rot_win", "s_trans_win",
        "scale_offset", "scale_valid",
        "gt_rot_err_deg", "gt_dir_err_deg", "dir_valid",
    ]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            out = {}
            for key in fields:
                value = r.get(key)
                if isinstance(value, float):
                    out[key] = _pct_or_blank(value)
                elif value is None:
                    out[key] = ""
                else:
                    out[key] = value
            writer.writerow(out)
    os.replace(tmp, path)


def print_summary(summary):
    print("\n阶段 2 选优评估 (Top-1 越高越好, 误差越低越好)")
    header = (f"{'任务':<16}{'来源':>5}{'边数':>7}{'随机Top-1':>11}{'评分Top-1':>11}"
              f"{'随机误差':>11}{'评分误差':>11}{'Oracle':>10}")
    print(header)
    for row in summary["by_task"]:
        print(f"{row['task']:<16}{str(row['n_sources']):>5}{row['n_edges']:>7}"
              f"{_fmt(row['expected_random_top1']):>11}{_fmt(row['top1_score']):>11}"
              f"{_fmt(row['mean_random']):>11}{_fmt(row['mean_selected']):>11}"
              f"{_fmt(row['mean_oracle']):>10}")

    print("\n合并来源 (计划中的 42.86% 随机基线)")
    for row in summary["aggregate"]:
        print(f"  {row['task']:<16} 边数 {row['n_edges']}, "
              f"随机 {_fmt(row['expected_random_top1'])}, 评分 {_fmt(row['top1_score'])}, "
              f"误差 {_fmt(row['mean_random'])}→{_fmt(row['mean_selected'])}, "
              f"Oracle {_fmt(row['mean_oracle'])}")

    ctrl = summary["window_only_control"]
    print("\n三来源只用窗口特征的对照")
    for name, row in ctrl.items():
        print(f"  {name:<24} 边数 {row['n_edges']}, 评分Top-1 {_fmt(row['top1_score'])}, "
              f"评分误差 {_fmt(row['mean_selected'])}, Oracle {_fmt(row['mean_oracle'])}")

    print("\n分步长")
    for stride, blocks in summary["by_stride"].items():
        print(f"  stride {stride}: "
              f"旋转2源 Top-1 {_fmt(blocks['rotation_two']['top1_score'])} "
              f"误差 {_fmt(blocks['rotation_two']['mean_selected'])}/"
              f"{_fmt(blocks['rotation_two']['mean_oracle'])}; "
              f"旋转3源 {_fmt(blocks['rotation_three']['top1_score'])} "
              f"误差 {_fmt(blocks['rotation_three']['mean_selected'])}/"
              f"{_fmt(blocks['rotation_three']['mean_oracle'])}; "
              f"平移3源 {_fmt(blocks['translation_dir_three']['top1_score'])} "
              f"误差 {_fmt(blocks['translation_dir_three']['mean_selected'])}/"
              f"{_fmt(blocks['translation_dir_three']['mean_oracle'])}")

    print("\n分序列")
    for seq, blocks in summary["by_seq"].items():
        print(f"  {seq}: "
              f"旋转3源 Top-1 {_fmt(blocks['rotation_three']['top1_score'])} "
              f"误差 {_fmt(blocks['rotation_three']['mean_selected'])}/"
              f"{_fmt(blocks['rotation_three']['mean_oracle'])}; "
              f"平移3源 Top-1 {_fmt(blocks['translation_dir_three']['top1_score'])} "
              f"误差 {_fmt(blocks['translation_dir_three']['mean_selected'])}/"
              f"{_fmt(blocks['translation_dir_three']['mean_oracle'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    with open(args.manifest) as f:
        manifest = json.load(f)
    os.makedirs(args.out_dir, exist_ok=True)

    clips = load_clip_windows(manifest, args.cache_dir)
    rows, skipped = build_candidates(clips)
    if not rows:
        raise SystemExit("没有可用候选：请检查缓存目录与清单是否匹配")

    score_candidates(rows)      # 评分只依赖特征, 不使用 GT
    attach_gt(rows)             # 评分完成后再关联 GT 误差

    dir_valid = sum(1 for r in rows if r["dir_valid"] == 1)
    print(f"候选 {len(rows)} 行, 片段 {len(clips)}"
          + (f", 跳过 {dict(skipped)}" if skipped else ""))
    print(f"平移方向可评价 {dir_valid}/{len(rows)} (近零位移不计入方向统计)")

    strides = sorted({int(r["stride"]) for r in rows})
    summary = summarize(rows, strides)
    summary["skipped_clips"] = dict(skipped)
    summary["dir_valid_candidates"] = dir_valid

    csv_path = os.path.join(args.out_dir, "edge_candidates.csv")
    write_csv(csv_path, rows)
    json_path = os.path.join(args.out_dir, "stage2_summary.json")
    tmp = json_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    os.replace(tmp, json_path)

    print_summary(summary)
    print(f"\n输出: {csv_path}, {json_path}")


if __name__ == "__main__":
    main()
