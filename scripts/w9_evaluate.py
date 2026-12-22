"""W9 独立真值评价：读取已组装预测，生成动作、逐边、特征与收益表。"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geometry.boreas_gt import load_camera_poses
from geometry.pose import relative_pose
import scripts.w5_trajectory_fusion as w5
from scripts.w9_action_manifest import ACTION_SPECS, atomic_json
from scripts.w9_local_actions import ACTIONS, atomic_csv, build_chain, clip_name, direction_deg

ACTION_FIELDS = (
    "seq", "group", "stride", "base", "batch_id", "date", "action", "status",
    "rpe_trans", "rpe_rot", "ate", "target_dir_deg", "target_dir_first_deg",
    "target_dir_last_deg", "target_dir_invalid", "fixed_scale_target_err",
    "scale", "sim3_scale", "extra_windows", "time_ms", "cache_hit", "error",
)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def prediction_key(row):
    return (row["seq"], int(row["group"]), int(row["stride"]), int(row["base"]))


def assign_batch_ids(keys):
    """每条路线按时间顺序划分不重叠的五段批次，编号从零开始。"""
    by_seq = defaultdict(list)
    for key in keys:
        by_seq[key[0]].append(key)
    batch_ids = {}
    for seq, items in by_seq.items():
        ordered = sorted(items, key=lambda key: (key[3], key[1], key[2]))
        if len(ordered) % 5:
            raise ValueError(f"{seq} 的片段数 {len(ordered)} 不是五段批次的整数倍")
        for index, key in enumerate(ordered):
            batch_ids[key] = index // 5
    return batch_ids


def ht_training_labels(signed):
    """付费动作只在 H/T 间择优，允许放弃时才加入免费对照 A。"""
    best_ht = "H" if signed["H"] >= signed["T"] else "T"
    return {
        "best_ht": best_ht,
        "gain_best_ht": signed[best_ht],
        "best_ht_or_A": best_ht if signed[best_ht] > 0 else "A",
    }


def load_predictions(predictions_dir):
    with open(Path(predictions_dir) / "predictions.json") as f:
        index = json.load(f)
    grouped = defaultdict(dict)
    for row in index:
        key = prediction_key(row)
        action = row["action"]
        if action not in ACTIONS or action in grouped[key]:
            raise ValueError(f"预测动作重复或未知：{key} {action}")
        path = Path(predictions_dir) / row["path"]
        with np.load(path, allow_pickle=False) as data:
            edges = np.asarray(data["edges"], dtype=np.float64)
            nodes = np.asarray(data["nodes"], dtype=np.int64)
            scale = float(data["scale"])
            record = dict(row)
            record.update({
                "edges": edges, "nodes": nodes,
                "scale": None if not np.isfinite(scale) else scale,
                "anchor_ratios": np.asarray(data["anchor_ratios"], dtype=np.float64).tolist(),
            })
        expected_nodes = np.asarray([key[3] + key[2] * i for i in range(12)])
        if edges.shape != (11, 4, 4) or not np.isfinite(edges).all():
            raise ValueError(f"预测边形状或数值无效：{key} {action}")
        if not np.array_equal(nodes, expected_nodes):
            raise ValueError(f"预测节点与原 12 节点不符：{key} {action}")
        grouped[key][action] = record
    for key, records in grouped.items():
        if set(records) != set(ACTIONS):
            raise ValueError(f"片段缺少动作输出：{key}，实际 {sorted(records)}")
    return dict(grouped)


def edge_diagnostics(edges, gt_poses, nodes, own_scale, fixed_scale):
    rows = []
    for edge in range(11):
        z_pred = edges[edge]
        z_gt = relative_pose(gt_poses[int(nodes[edge])], gt_poses[int(nodes[edge + 1])])
        rows.append({
            "edge": edge,
            "dir_err_deg": direction_deg(z_pred[:3, 3], z_gt[:3, 3]),
            "trans_err": float(np.linalg.norm(own_scale * z_pred[:3, 3] - z_gt[:3, 3])),
            "fixed_scale_trans_err": float(np.linalg.norm(
                fixed_scale * z_pred[:3, 3] - z_gt[:3, 3])),
        })
    return rows


def aggregate(rows, field):
    values = [float(r[field]) for r in rows if r.get(field) not in (None, "")]
    if not values:
        return {"mean": None, "p90": None, "n": 0}
    return {"mean": float(np.mean(values)), "p90": float(np.percentile(values, 90)),
            "n": len(values)}


def summarize(actions, baseline_check):
    summary = {
        "n_clips": len({prediction_key(r) for r in actions}),
        "baseline_reproduction": baseline_check,
        "actions": {},
        "per_date": {},
    }
    for action in ACTIONS:
        rows = [r for r in actions if r["action"] == action]
        entry = {field: aggregate(rows, field) for field in
                 ("rpe_trans", "rpe_rot", "ate", "target_dir_deg", "fixed_scale_target_err")}
        entry["n_execution_failed"] = sum(r["status"] != "ok" for r in rows)
        entry["execution_failure_rate"] = (entry["n_execution_failed"] / len(rows)) if rows else None
        entry["extra_windows"] = int(sum(int(r["extra_windows"]) for r in rows))
        entry["time_ms_total"] = float(sum(float(r["time_ms"]) for r in rows))
        summary["actions"][action] = entry
    base = {prediction_key(r): r for r in actions if r["action"] == "A"}
    for action in ACTIONS[1:]:
        rows = [r for r in actions if r["action"] == action]
        harms = [r["rpe_trans"] > base[prediction_key(r)]["rpe_trans"] for r in rows]
        summary["actions"][action]["full_clip_harm_rate"] = float(np.mean(harms)) if harms else None
    for date in sorted({r["date"] for r in actions}):
        date_rows = [r for r in actions if r["date"] == date]
        summary["per_date"][date] = {}
        for action in ACTIONS:
            rows = [r for r in date_rows if r["action"] == action]
            summary["per_date"][date][action] = {
                field: aggregate(rows, field) for field in ("rpe_trans", "rpe_rot", "ate")
            }
    ht = [r for r in actions if r["action"] in ("H", "T") and r["status"] == "ok"]
    summary["single_window_timing"] = {
        "n": len(ht), "mean_ms": float(np.mean([r["time_ms"] for r in ht])) if ht else None,
        "total_ms": float(sum(float(r["time_ms"]) for r in ht)),
        "note": "单窗 runner.predict 调用耗时，含图片预处理与结果传回 CPU；缓存命中沿用首次实测值，不含模型加载、离线枚举或选择耗时",
    }
    summary["target_dir_invalid_total"] = int(sum(int(r["target_dir_invalid"]) for r in actions))
    return summary


def check_against_paired(actions, paired_path):
    if not paired_path:
        return {"checked": False}
    paired = {}
    for row in read_csv(paired_path):
        if row.get("dataset") != "dev" or int(row["stride"]) != 20:
            continue
        key = (row["seq"], int(row["group"]), int(row["stride"]), int(row["base"]))
        paired[key] = row
    rows = [r for r in actions if r["action"] == "A"]
    missing = [prediction_key(r) for r in rows if prediction_key(r) not in paired]
    if missing:
        raise ValueError(f"配对表缺少开发集基线：{missing}")
    differences = {}
    for metric, column in (("ate", "B2_ate"), ("rpe_rot", "B2_rpe_rot"),
                           ("rpe_trans", "B2_rpe_trans")):
        differences[metric] = max(abs(float(r[metric]) - float(paired[prediction_key(r)][column]))
                                  for r in rows)
    if max(differences.values()) >= 1e-6:
        raise AssertionError(f"A/B2 逐段复现超过 1e-6：{differences}")
    return {"checked": True, "n_clips": len(rows), "max_abs_diff": differences,
            "tolerance": 1e-6,
            "mean_rpe_trans": float(np.mean([r["rpe_trans"] for r in rows]))}


def evaluate(predictions_dir, boreas_root, paired_path, out_dir):
    predictions = load_predictions(predictions_dir)
    batch_ids = assign_batch_ids(predictions)
    for key, records in predictions.items():
        explicit = {int(r["batch_id"]) for r in records.values()
                    if r.get("batch_id") not in (None, "")}
        if len(explicit) > 1:
            raise ValueError(f"预测索引的同段 batch_id 不一致：{key} {sorted(explicit)}")
        if explicit:
            batch_ids[key] = explicit.pop()
    actions, edges, gains = [], [], []
    for key in sorted(predictions):
        seq, group, stride, base = key
        records = predictions[key]
        gt_path = Path(boreas_root) / seq / "applanix" / "camera_poses.csv"
        gt_poses = load_camera_poses(str(gt_path))[1]
        base_scale = None
        clip_edge_rows = {}
        for action in ACTIONS:
            record = records[action]
            trajectory = build_chain(record["edges"])
            nodes = [int(v) for v in record["nodes"]]
            metrics = w5.clip_metrics(trajectory, gt_poses, nodes)
            # 所有动作的目标边诊断统一复用 A 的一次整段 Sim(3) 尺度。
            if action == "A":
                base_scale = metrics["sim3_scale"]
            diag = edge_diagnostics(record["edges"], gt_poses, record["nodes"],
                                    metrics["sim3_scale"], base_scale)
            clip_edge_rows[action] = diag
            side = action[-1] if action != "A" else None
            target_edges = list(ACTION_SPECS[side]["replace_edges"]) if side in ACTION_SPECS else []
            target = [diag[e] for e in target_edges]
            valid_dir = [r["dir_err_deg"] for r in target if r["dir_err_deg"] is not None]
            row = {
                "seq": seq, "group": group, "stride": stride, "base": base,
                "batch_id": batch_ids[key], "date": seq,
                "action": action, "status": record["status"], **metrics,
                "target_dir_deg": float(np.mean(valid_dir)) if valid_dir else None,
                "target_dir_first_deg": target[0]["dir_err_deg"] if target else None,
                "target_dir_last_deg": target[-1]["dir_err_deg"] if target else None,
                "target_dir_invalid": sum(r["dir_err_deg"] is None for r in target),
                "fixed_scale_target_err": (float(np.mean([r["fixed_scale_trans_err"] for r in target]))
                                           if target else None),
                "scale": record["scale"], "extra_windows": int(record["extra_windows"]),
                "time_ms": float(record["time_ms"]),
                "cache_hit": int(record.get("cache_hit", False)), "error": record.get("error"),
            }
            actions.append(row)
            for edge_row in diag:
                edge = edge_row["edge"]
                is_target = edge in target_edges
                is_anchor = bool(side in ACTION_SPECS and edge in ACTION_SPECS[side]["anchor_edges"])
                replaced = bool(is_target and record["status"] == "ok" and action != "A")
                edges.append({
                    "clip": clip_name(key), "seq": seq, "group": group, "stride": stride,
                    "base": base, "action": action, "edge": edge,
                    "is_target": int(is_target), "is_replaced": int(replaced),
                    "is_anchor": int(is_anchor), **edge_row,
                })
        baseline = next(r for r in actions if prediction_key(r) == key and r["action"] == "A")
        action_lookup = {r["action"]: r for r in actions if prediction_key(r) == key}
        signed = {action: baseline["rpe_trans"] - action_lookup[action]["rpe_trans"]
                  for action in ACTIONS[1:]}
        best_action = max(ACTIONS[1:], key=lambda a: (signed[a], -ACTIONS.index(a)))
        best_gain = signed[best_action]
        gain_row = {
            "seq": seq, "group": group, "stride": stride, "base": base,
            "batch_id": batch_ids[key], "date": seq,
            "baseline_rpe_trans": baseline["rpe_trans"],
            "risk_H": float(np.mean([clip_edge_rows["A"][e]["trans_err"] for e in (0, 1)])),
            "risk_T": float(np.mean([clip_edge_rows["A"][e]["trans_err"] for e in (9, 10)])),
            "best_action": best_action, "best_gain": best_gain,
            "best_action_with_A": best_action if best_gain > 0 else "A",
            "best_gain_with_A": max(0.0, best_gain),
            **ht_training_labels(signed),
        }
        for action in ACTIONS[1:]:
            gain_row[f"gain_{action}"] = signed[action]
            gain_row[f"worse_{action}"] = int(signed[action] < 0)
        gains.append(gain_row)

    # 固定 A 尺度下，所有未替换边必须与 A 完全一致。
    edge_lookup = {(r["clip"], r["action"], r["edge"]): r for r in edges}
    for row in edges:
        if row["is_replaced"]:
            continue
        base_row = edge_lookup[(row["clip"], "A", row["edge"])]
        if abs(row["fixed_scale_trans_err"] - base_row["fixed_scale_trans_err"]) > 1e-10:
            raise AssertionError(f"未替换边固定尺度误差不一致：{row['clip']} {row['action']} {row['edge']}")

    baseline_check = check_against_paired(actions, paired_path)
    out = Path(out_dir)
    atomic_csv(out / "actions.csv", actions, ACTION_FIELDS)
    atomic_csv(out / "edges.csv", edges)
    atomic_csv(out / "gains.csv", gains)
    feature_rows = read_csv(Path(predictions_dir) / "features.csv")
    for row in feature_rows:
        row["batch_id"] = batch_ids[prediction_key(row)]
    atomic_csv(out / "features.csv", feature_rows)
    summary = summarize(actions, baseline_check)
    summary["n_batches"] = len({(r["seq"], r["batch_id"]) for r in gains})
    summary["training_label_counts"] = {
        field: {value: sum(r[field] == value for r in gains)
                for value in sorted({r[field] for r in gains})}
        for field in ("best_ht", "best_ht_or_A")
    }
    run_summary_path = Path(predictions_dir) / "run_summary.json"
    if run_summary_path.is_file():
        with run_summary_path.open() as f:
            summary["inference_run"] = json.load(f)
    atomic_json(out / "evaluation_summary.json", summary)
    print(f"评价完成：{len(gains)} 段，A 平移 RPE 均值 "
          f"{baseline_check.get('mean_rpe_trans')}，输出 {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions-dir", required=True)
    ap.add_argument("--boreas-root", default="/var/tmp/ljq2/data/boreas")
    ap.add_argument("--paired", default=str(ROOT / "report/pg/pg_paired.csv"))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    evaluate(args.predictions_dir, args.boreas_root, args.paired, args.out_dir)


if __name__ == "__main__":
    main()
