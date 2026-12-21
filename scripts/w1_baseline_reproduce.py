"""
scripts/w1_baseline_reproduce.py — 用旧 297 结果复现指南第 5 节基准

按指南 5.0-5.2:
  - 全局混排 297 窗口
  - 联合分组: 3序列 × 5stride = 15 组, 每组独立排序, 选 4 个
  - 对比各信号 Spearman / AUSE / 命中数 / Recall
"""
import os, sys, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.reliability import reliability_metrics

RESULTS = "/home/member/ljq2/revit_backup_UODAfTJy/multi_seq_results.json"


def check_signal(df, groups, name, scores, target):
    scores = np.asarray(scores, dtype=float)
    errors = df[target].to_numpy(dtype=float)
    rows = [reliability_metrics(scores[g], errors[g]) for g in groups]
    hits = sum(row["hits"] for row in rows)
    budget = sum(row["k"] for row in rows)
    recall = np.mean([row["recall"] for row in rows])
    return hits, budget, recall


def main():
    df = pd.DataFrame(json.load(open(RESULTS)))
    assert len(df) == 297
    assert not df.duplicated(["seq", "group", "stride"]).any()
    groups = list(df.groupby(["seq", "stride"]).indices.values())
    assert len(groups) == 15
    print(f"总窗口 {len(df)}, 分组 {len(groups)} (每组 {[len(g) for g in groups][:5]}...)")

    # 信号方向 (指南 03 节): 取负 = 低值=高风险
    signals = {
        "mean_valid_ratio": -1,
        "min_valid_ratio": -1,
        "mean_depth_consistency_error": 1,
        "mean_valid_depth_ratio": -1,
        "stride": 1,
    }

    print("\n" + "=" * 80)
    print("【5.1 全局混排】Spearman / AUSE / 命中 (297 窗口一次排序)")
    print("=" * 80)
    print(f"{'信号':<35} {'Spearman':<10} {'AUSE':<10} {'命中':<10} {'Recall':<10}")
    for name, sign in signals.items():
        scores = sign * df[name].to_numpy(dtype=float)
        for target in ("rpe_rot_mean",):
            r = reliability_metrics(scores, df[target].to_numpy(dtype=float))
            print(f"{name:<35} {str(r['rho']):<10} {str(r['ause']):<10} {r['hits']:<10} {r['recall']:<10.4f}")

    print("\n" + "=" * 80)
    print("【5.2 联合分组】15 组独立排序, 每组选 4 个, 合计 60 个")
    print("=" * 80)
    print(f"{'信号':<35} {'旋转RPE':<15} {'ATE':<15} {'平移RPE':<15}")
    for name, sign in signals.items():
        scores = sign * df[name].to_numpy(dtype=float)
        row_str = f"{name:<35}"
        for target in ("rpe_rot_mean", "ate", "rpe_trans_mean"):
            hits, budget, recall = check_signal(df, groups, name, scores, target)
            row_str += f"{hits:.0f}/{budget:.0f} ({recall:.2%})  "
        print(row_str)

    print("\n随机期望: 0.2021")


if __name__ == "__main__":
    main()
