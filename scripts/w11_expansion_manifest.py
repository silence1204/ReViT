"""W11 冻结扩样：预登记三条开发路线后续不重叠的 6 批、30 个片段。"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.w9_action_manifest import (
    ACTION_SPECS, DEV_SEQS, GROUPS, REF_OFFSET, STRIDE,
    atomic_json, atomic_lines, image_timeline,
)

NEW_BASES = tuple(6500 + 300 * i for i in range(10))
OLD_BASES = tuple(1000 + 300 * group for group in GROUPS)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_plan(clips):
    if len(clips) != 30:
        raise ValueError(f"扩样必须恰好 30 段，实际 {len(clips)}")
    for seq in DEV_SEQS:
        items = sorted((c for c in clips if c["seq"] == seq),
                       key=lambda c: c["base_idx"])
        if len(items) != 10:
            raise ValueError(f"{seq} 应有 10 个新片段")
        intervals = [(base, base + 11 * STRIDE, "old") for base in OLD_BASES]
        intervals += [(c["base_idx"], c["base_idx"] + 11 * STRIDE, "new") for c in items]
        intervals.sort()
        for previous, current in zip(intervals, intervals[1:]):
            if current[0] <= previous[1]:
                raise ValueError(f"{seq} 时间轴重叠：{previous} / {current}")
        for batch_id in (1, 2):
            batch = [c for c in items if c["batch_id"] == batch_id]
            if len(batch) != 5 or batch != sorted(batch, key=lambda c: c["base_idx"]):
                raise ValueError(f"{seq} batch {batch_id} 不是按时间排列的五段批次")
            if batch[-1]["base_idx"] + 11 * STRIDE >= batch[0]["base_idx"] + 300 * 5:
                raise ValueError(f"{seq} batch {batch_id} 的片段时间轴重叠")


def build_expansion_plan(boreas_root):
    clips, source, actions = [], [], []
    for seq in DEV_SEQS:
        timeline = image_timeline(boreas_root, seq)
        for index, base in enumerate(NEW_BASES):
            batch_id = 1 + index // 5
            group = GROUPS[index % 5]
            node_idxs = [base + k * STRIDE for k in range(12)]
            if node_idxs[-1] >= len(timeline):
                raise IndexError(f"{seq} base={base} 末帧超出完整时间轴")
            timestamps = [timeline[i] for i in node_idxs]
            clips.append({
                "seq": seq, "batch_id": batch_id, "group": group,
                "stride": STRIDE, "base_idx": base,
                "frame_idxs": node_idxs, "timestamps": timestamps,
            })
            source.append({
                "seq": seq, "group": group, "stride": STRIDE,
                "frame_idxs": node_idxs[:8],
            })
            for action, spec in ACTION_SPECS.items():
                frame_idxs = [base + rel for rel in spec["rel_idxs"]]
                action_ts = [timeline[i] for i in frame_idxs]
                actions.append({
                    "seq": seq, "batch_id": batch_id, "group": group,
                    "stride": STRIDE, "base_idx": base, "action": action,
                    "stage": "expand", "frame_idxs": frame_idxs,
                    "timestamps": action_ts,
                    "paths_rel": [f"{seq}/camera/{ts}.png" for ts in action_ts],
                    "replace_edges": list(spec["replace_edges"]),
                    "anchor_edges": list(spec["anchor_edges"]),
                    "target_nodes": list(spec["target_nodes"]),
                    "source_offset": spec["source_offset"], "ref_offset": REF_OFFSET,
                })
    validate_plan(clips)
    if len(source) != 30 or len(actions) != 60:
        raise AssertionError("扩样源窗口或候选动作数量异常")
    return clips, source, actions


def baseline_paths(clips):
    return sorted({
        f"{clip['seq']}/camera/{timestamp}.png"
        for clip in clips for offset in (0, 2, 4)
        for frame, timestamp in zip(
            [clip["base_idx"] + offset * STRIDE + k * STRIDE for k in range(8)],
            clip["timestamps"][offset:offset + 8],
        )
    })


def missing(paths, boreas_root):
    root = Path(boreas_root)
    return [path for path in paths if not (root / path).is_file()]


def availability(clips, actions, boreas_root):
    action_paths = sorted({path for row in actions for path in row["paths_rel"]})
    base_paths = baseline_paths(clips)
    return {
        "baseline_windows": 90, "candidate_windows": 60, "total_windows": 150,
        "policy_extra_windows": 18,
        "baseline_unique_images": len(base_paths),
        "action_unique_images": len(action_paths),
        "missing_baseline_images": len(missing(base_paths, boreas_root)),
        "missing_action_images": len(missing(action_paths, boreas_root)),
    }, base_paths, action_paths


def preregistration(out_dir):
    files = ("clips.json", "source_windows.json", "actions.json")
    return {
        "task": "W11_frozen_development_expansion_6_batches_30_clips",
        "preregistered_date": "2026-12-23",
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dataset_role": "development_expansion_not_final_test",
        "selection_input": "仅使用预登记帧号与 GPSTime；未读取新片段位姿、预测、收益或误差",
        "seqs": list(DEV_SEQS), "new_bases_per_seq": list(NEW_BASES),
        "old_bases_per_seq": list(OLD_BASES), "stride": STRIDE,
        "batch_rule": "每条路线按 base 时间顺序，每五段一批；原三批 batch_id=0，新六批 batch_id=1/2",
        "budget": {"K_per_batch": 3, "segments_per_batch": 5,
                   "baseline_windows": 90, "candidate_windows": 60,
                   "policy_extra_windows": 18},
        "frozen_policies": {
            "geometry_risk": "段内 geometry_risk_deg 较大侧为动作，H 优先破并列；按 max(H,T) 降序选三段，片段时间键破并列",
            "low_confidence": "段内 depth_conf_mean 较小侧为动作，H 优先破并列；按 min(H,T) 升序选三段",
            "random": "每批均匀选三段，选中段 H/T 各半；均值精确枚举",
        },
        "primary_metrics": {
            "mean": "30 段平移 RPE 均值及相对同段 A 的变化",
            "per_batch": "逐批均值、获益/受损数与输赢",
            "random_p90": "并列报告逐段边际期望 P90 与每次完整 30 段分配 P90 的期望",
        },
        "secondary_analyses": [
            "删除全局最大真实收益段，固定原选择不补位",
            "几何选段与选侧的随机侧、事后较好侧、固定侧真值择优对照",
            "相同几何选段与选侧的 S-H/S-T 免费重定标对照",
            "全部有害 H/T 失败样本",
        ],
        "training_rule": "只有新批次仍存在明显选择空间才训练；本协议不训练、不改 VGGT 权重",
        "holdout_rule": "不使用原 2021-01-15、2021-02-02、2021-03-02 旧留出集；最终测试需另留未查看路线",
        "plan_sha256": {name: sha256(Path(out_dir) / name) for name in files},
        "code_sha256": {
            name: sha256(ROOT / "scripts" / name)
            for name in ("w2_bgroup_manifest.py", "w9_action_manifest.py",
                         "w9_local_actions.py", "w10_budget_replay.py",
                         "w11_expansion_manifest.py")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boreas-root", default="/var/tmp/ljq2/data/boreas")
    parser.add_argument("--out-dir", default=str(ROOT / "report/w11_frozen30"))
    parser.add_argument("--fetch", action="store_true", help="下载并校验缺失 PNG")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clips, source, actions = build_expansion_plan(args.boreas_root)
    for name, rows in (("clips.json", clips), ("source_windows.json", source),
                       ("actions.json", actions)):
        atomic_json(out / name, rows)
    atomic_json(out / "preregistration.json", preregistration(out))

    available, base_paths, action_paths = availability(clips, actions, args.boreas_root)
    all_paths = sorted(set(base_paths + action_paths))
    if args.fetch:
        from ReViT_prepare_holdout import download
        absent = missing(all_paths, args.boreas_root)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for index, _ in enumerate(pool.map(
                    lambda key: download(key, root=args.boreas_root), absent), 1):
                if index % 30 == 0 or index == len(absent):
                    print(f"已核查下载 {index}/{len(absent)}", flush=True)
        available, base_paths, action_paths = availability(clips, actions, args.boreas_root)
    atomic_json(out / "availability.json", available)
    atomic_lines(out / "missing_baseline_images.txt", missing(base_paths, args.boreas_root))
    atomic_lines(out / "missing_action_images.txt", missing(action_paths, args.boreas_root))
    print(json.dumps(available, ensure_ascii=False, indent=2))
    print(f"冻结扩样清单：{out}")


if __name__ == "__main__":
    main()
