"""P1 探索性对照：大步长（stride 20）末端补窗，A/B/C 三方案。

A = 原 B2（offset 0/2/4 等权）
B = 用三条锚定边重估原 offset 4 窗口到 offset 2 的尺度，只改末两条边
C = 新增一个 8 帧窗口（相对索引 120,140,160,180,190,200,210,220），同法定标，
    替换末两条边的旋转与平移

定标只用预测位姿，不读取 GT；GT 仅在评价阶段使用。
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from geometry.boreas_gt import load_camera_poses
from geometry.pose import relative_pose
from geometry.window_scale import sync_window_scale
import scripts.w4_edge_scoring as w4
import scripts.w5_trajectory_fusion as w5

SEQ_DIR = "/var/tmp/ljq2/data/boreas"
REF_OFFSET = 2
# 新增窗口相对片段起始帧 b 的索引：b+120..b+180 为锚定帧，b+190..b+220 为末端帧
TAIL_REL_IDXS = (120, 140, 160, 180, 190, 200, 210, 220)
# 锚定物理节点对 (6,7) (7,8) (8,9)，用于估计待定标窗口的尺度
ANCHOR_NODES = ((6, 7), (7, 8), (8, 9))
TAIL_NODES = ((9, 10), (10, 11))
METHODS = ("A_B2", "B_rescale", "C_tail_window")
METHOD_LABELS = {"A_B2": "A 原 B2", "B_rescale": "B 旧窗重定标",
                 "C_tail_window": "C 新增八帧窗"}


def node_local_map(frame_idxs, base, stride):
    """物理节点号 -> 窗口内局部下标；只收对齐到 base+stride*k 的帧。"""
    mapping = {}
    for local, frame in enumerate(frame_idxs):
        offset = int(frame) - int(base)
        if offset % stride:
            continue
        mapping[offset // stride] = local
    return mapping


def scaled_translation(T_wc, factor):
    """只缩放平移，旋转保持不变（尺度同步的既有约定）。"""
    out = np.array(T_wc, dtype=np.float64, copy=True)
    out[:, :3, 3] *= float(factor)
    return out


def anchor_factor(target_T, target_map, ref_T, ref_map):
    """用锚定边的位移长度比中位数估计 target 相对参考窗的尺度。"""
    ratios = []
    for i, j in ANCHOR_NODES:
        t_ref = ref_T[ref_map[i], :3, 3] - ref_T[ref_map[j], :3, 3]
        t_tgt = target_T[target_map[i], :3, 3] - target_T[target_map[j], :3, 3]
        n_ref = float(np.linalg.norm(t_ref))
        n_tgt = float(np.linalg.norm(t_tgt))
        if n_tgt > 1e-12 and n_ref > 1e-12:
            ratios.append(n_ref / n_tgt)
    if len(ratios) < len(ANCHOR_NODES):
        raise ValueError(f"锚定边有效比不足：{len(ratios)}/{len(ANCHOR_NODES)}")
    return float(np.median(ratios)), ratios


def edge_pose(T_wc, local_map, i, j):
    return relative_pose(T_wc[local_map[i]], T_wc[local_map[j]])


def build_chain(edges):
    """11 条相对位姿按物理顺序累乘，得到 12 个节点的 T_wc。"""
    traj = [np.eye(4)]
    T = np.eye(4)
    for Z in edges:
        T = T @ Z
        traj.append(T.copy())
    return np.stack(traj)


def tail_direction_errors(edges, gt_poses, nodes):
    """末两条边的平移方向误差（度），尺度不变。"""
    errors = []
    for idx, (i, j) in enumerate(TAIL_NODES):
        Z = edges[9 + idx]
        z_gt = relative_pose(gt_poses[nodes[i]], gt_poses[nodes[j]])
        t_pred = Z[:3, 3]
        t_gt = z_gt[:3, 3]
        n_pred = float(np.linalg.norm(t_pred))
        n_gt = float(np.linalg.norm(t_gt))
        if n_pred < 1e-12 or n_gt < 1e-12:
            errors.append(None)
            continue
        cos = float(np.clip(np.dot(t_pred, t_gt) / (n_pred * n_gt), -1.0, 1.0))
        errors.append(float(np.degrees(np.arccos(cos))))
    return errors


def infer_tail_window(paths, cache_path):
    """8 帧推理；已缓存则直接读取，避免重复占 GPU。"""
    if os.path.exists(cache_path):
        with np.load(cache_path) as data:
            return np.asarray(data["T_wc"], dtype=np.float64), 0.0
    from infer.vggt_runner import VGGTRunner
    from geometry.pose import inv_se3, to_4x4

    runner = VGGTRunner()
    start = time.time()
    pred = runner.predict(paths)
    T_wc = inv_se3(to_4x4(pred["T_cw"]))
    elapsed = time.time() - start
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = cache_path + ".tmp.npz"
    np.savez_compressed(tmp, T_wc=T_wc.astype(np.float64),
                        paths=np.asarray(paths, dtype=str))
    os.replace(tmp, cache_path)
    return np.asarray(T_wc, dtype=np.float64), elapsed


def run_clip(key, windows, tail_cache_dir):
    seq, group, stride, base = key
    nodes = [base + stride * k for k in range(12)]
    maps = {o: node_local_map(w["frame_idxs"], base, stride) for o, w in windows.items()}
    if REF_OFFSET not in windows or 4 not in windows:
        raise ValueError(f"{key} 缺少 offset 2/4 参考窗口")

    ordered = [{"offset": o, "frame_idxs": windows[o]["frame_idxs"], "T_wc": windows[o]["T_wc"]}
               for o in sorted(windows)]
    synced = sync_window_scale(ordered, ref_offset=REF_OFFSET)["T_wc_scaled"]
    ref_T = np.asarray(windows[REF_OFFSET]["T_wc"], dtype=np.float64)

    # A：三窗等权
    edges_a = []
    for k in range(11):
        i, j = k, k + 1
        cands = [{"offset": o, "_Z": edge_pose(synced[o], maps[o], i, j),
                  "s_rot": None, "s_trans": None}
                 for o in sorted(windows) if i in maps[o] and j in maps[o]]
        edges_a.append(w5.select_pose(cands, "B2_equal"))

    # B：原 offset 4 窗口按锚定边重定标，只替换末两条边
    factor_b, ratios_b = anchor_factor(windows[4]["T_wc"], maps[4], ref_T, maps[REF_OFFSET])
    off4_scaled = scaled_translation(windows[4]["T_wc"], factor_b)
    edges_b = edges_a[:9] + [edge_pose(off4_scaled, maps[4], i, j) for i, j in TAIL_NODES]

    # C：新增八帧窗口，同法定标后替换末两条边
    timeline = image_timeline(seq)
    tail_frames = [base + rel for rel in TAIL_REL_IDXS]
    if tail_frames[-1] >= len(timeline):
        raise IndexError(f"{seq} 尾部窗口末帧 {tail_frames[-1]} 超出 {len(timeline)}")
    paths = [os.path.join(SEQ_DIR, seq, "camera", f"{timeline[f]}.png") for f in tail_frames]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"{seq} 缺图 {len(missing)} 张：{missing[:3]}")
    tail_cache = os.path.join(tail_cache_dir, f"{seq}_g{group}_s{stride}_b{base}.npz")
    T_tail, infer_sec = infer_tail_window(paths, tail_cache)
    tail_map = node_local_map(tail_frames, base, stride)
    factor_c, ratios_c = anchor_factor(T_tail, tail_map, ref_T, maps[REF_OFFSET])
    tail_scaled = scaled_translation(T_tail, factor_c)
    edges_c = edges_a[:9] + [edge_pose(tail_scaled, tail_map, i, j) for i, j in TAIL_NODES]

    gt_poses = load_camera_poses(os.path.join(SEQ_DIR, seq, "applanix", "camera_poses.csv"))[1]
    rows = []
    for name, edges in (("A_B2", edges_a), ("B_rescale", edges_b), ("C_tail_window", edges_c)):
        traj = build_chain(edges)
        metrics = w5.clip_metrics(traj, gt_poses, nodes)
        dir_errors = tail_direction_errors(edges, gt_poses, nodes)
        valid = [value for value in dir_errors if value is not None]
        rows.append({
            "seq": seq, "group": group, "stride": stride, "base": base,
            "method": name, "method_label": METHOD_LABELS[name],
            "n_windows": 4 if name == "C_tail_window" else 3,
            "extra_frames": 8 if name == "C_tail_window" else 0,
            "ate": metrics["ate"], "rpe_rot": metrics["rpe_rot"],
            "rpe_trans": metrics["rpe_trans"], "sim3_scale": metrics["sim3_scale"],
            "dir_err_prev_edge_deg": dir_errors[0], "dir_err_last_edge_deg": dir_errors[1],
            "dir_err_tail_mean_deg": float(np.mean(valid)) if valid else None,
            "anchor_factor": factor_b if name == "B_rescale" else
                             (factor_c if name == "C_tail_window" else None),
            "infer_sec": infer_sec if name == "C_tail_window" else 0.0,
        })
    diagnostics = {"anchor_ratios_B": ratios_b, "anchor_ratios_C": ratios_c,
                   "factor_B": factor_b, "factor_C": factor_c,
                   "tail_frames": tail_frames}
    return rows, diagnostics


_TIMELINE_CACHE = {}


def image_timeline(seq):
    """完整相机时间戳索引（与 camera_poses.csv 行号一致），不按本地稀疏图片列表选帧。"""
    if seq not in _TIMELINE_CACHE:
        path = os.path.join(SEQ_DIR, seq, "applanix", "camera_poses.csv")
        with open(path, newline="") as f:
            _TIMELINE_CACHE[seq] = [int(row["GPSTime"]) for row in csv.DictReader(f)]
    return _TIMELINE_CACHE[seq]


def write_csv(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def summarize(rows):
    def agg(method, field):
        values = [float(r[field]) for r in rows
                  if r["method"] == method and r[field] is not None]
        return {"mean": float(np.mean(values)) if values else None,
                "median": float(np.median(values)) if values else None,
                "p90": float(np.percentile(values, 90)) if values else None,
                "n": len(values)}

    out = {"n_clips": len(rows) // len(METHODS), "methods": {}}
    base_ate = {r["seq"]: r["ate"] for r in rows if r["method"] == "A_B2"}
    for method in METHODS:
        entry = {field: agg(method, field)
                 for field in ("ate", "rpe_rot", "rpe_trans", "dir_err_tail_mean_deg")}
        ates = [r["ate"] for r in rows if r["method"] == method]
        entry["clips_better_than_A"] = int(sum(r["ate"] < base_ate[r["seq"]] for r in rows
                                              if r["method"] == method))
        entry["infer_sec_total"] = float(sum(r["infer_sec"] for r in rows if r["method"] == method))
        entry["extra_frames_total"] = int(sum(r["extra_frames"] for r in rows
                                              if r["method"] == method))
        entry["n_windows_per_clip"] = 4 if method == "C_tail_window" else 3
        out["methods"][method] = entry
    out["pairs_C_minus_A"] = {
        field: float(np.mean([r[field] for r in rows if r["method"] == "C_tail_window"
                              and r[field] is not None]) -
                     np.mean([r[field] for r in rows if r["method"] == "A_B2"
                              and r[field] is not None]))
        for field in ("ate", "rpe_rot", "rpe_trans", "dir_err_tail_mean_deg")
    }
    per_seq = {}
    for seq in sorted({r["seq"] for r in rows}):
        entry = {}
        for method in METHODS:
            selected = [r for r in rows if r["seq"] == seq and r["method"] == method]
            entry[method] = {field: (float(selected[0][field]) if selected[0][field] is not None
                                     else None)
                             for field in ("ate", "rpe_rot", "rpe_trans",
                                           "dir_err_tail_mean_deg")}
        entry["C_minus_A"] = {field: entry["C_tail_window"][field] - entry["A_B2"][field]
                              for field in ("ate", "rpe_rot", "rpe_trans",
                                            "dir_err_tail_mean_deg")}
        per_seq[seq] = entry
    out["per_date"] = per_seq
    a = out["methods"]["A_B2"]
    c = out["methods"]["C_tail_window"]
    out["stop_condition_3clips"] = {
        "rule": "C 在这 3 段的末端方向误差与平移 RPE 均值都优于 A 才继续扩到 15 段",
        "c_dir_better": bool(c["dir_err_tail_mean_deg"]["mean"] < a["dir_err_tail_mean_deg"]["mean"]),
        "c_rpe_trans_better": bool(c["rpe_trans"]["mean"] < a["rpe_trans"]["mean"]),
        "passed": bool(c["dir_err_tail_mean_deg"]["mean"] < a["dir_err_tail_mean_deg"]["mean"]
                       and c["rpe_trans"]["mean"] < a["rpe_trans"]["mean"]),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", required=True, help="含 offset 0/2/4 三窗的缓存目录")
    ap.add_argument("--tail-cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seqs", nargs="+", default=None, help="默认取清单中 group 0、stride 20")
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    clips = w4.load_clip_windows(manifest, args.cache_dir)
    keys = [k for k in sorted(clips) if k[1] == 0 and k[2] == 20
            and (args.seqs is None or k[0] in args.seqs)]
    if not keys:
        raise ValueError("清单中没有匹配的 group 0 / stride 20 片段")

    os.makedirs(args.out_dir, exist_ok=True)
    rows, diags = [], {}
    for key in keys:
        clip_rows, clip_diag = run_clip(key, clips[key], args.tail_cache_dir)
        rows.extend(clip_rows)
        diags[f"{key[0]}_g{key[1]}_s{key[2]}"] = clip_diag
        for row in clip_rows:
            print(f"{key[0]} g{key[1]} s{key[2]} {row['method_label']}: "
                  f"ATE {row['ate']:.4f} rpe_trans {row['rpe_trans']:.4f} "
                  f"末端方向 {row['dir_err_tail_mean_deg']:.2f}°", flush=True)

    summary = summarize(rows)
    summary["diagnostics"] = diags
    write_csv(os.path.join(args.out_dir, "tail_per_clip.csv"), rows)
    tmp = os.path.join(args.out_dir, "tail_summary.json.tmp")
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    os.replace(tmp, os.path.join(args.out_dir, "tail_summary.json"))
    print(json.dumps(summary["stop_condition_3clips"], ensure_ascii=False))
    print(f"输出 {args.out_dir}/tail_per_clip.csv, tail_summary.json")


if __name__ == "__main__":
    main()
