"""
scripts/w1_v2_report.py — v2 结果五信号对比表 (含补齐的原生置信度)

按指南口径 (统一 reliability_metrics, 风险方向见 03 节):
  - depth_conf, world_conf: 取负 (低置信=高风险)
  - mean_valid_ratio, min_valid_ratio: 取负
  - depth_consistency_error: 原值
  - valid_depth_ratio: 取负
  - stride: 原值

输出: 全局混排 + 联合分组 (15 组独立排序)
"""
import os, sys, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.reliability import reliability_metrics
from scripts.w1_ridge_loo import ridge_loo_risk

RESULTS = "/var/tmp/ljq2/experiments/multi_seq_v2/multi_seq_results.json"

# 信号方向 (指南 03 节): sign 用于构造 risk = sign * signal
SIGNALS = {
    "depth_conf": -1,
    "world_conf": -1,
    "mean_valid_ratio": -1,
    "min_valid_ratio": -1,
    "mean_depth_consistency_error": 1,
    "mean_valid_depth_ratio": -1,
    "stride": 1,
}


def check_grouped(df, groups, risk, target):
    rows = [reliability_metrics(risk[g], df[target].to_numpy()[g]) for g in groups]
    hits = sum(r["hits"] for r in rows)
    budget = sum(r["k"] for r in rows)
    recall = np.mean([r["recall"] for r in rows])
    random = np.mean([r["random_recall"] for r in rows])
    return hits, budget, recall, random


def main():
    df = pd.DataFrame(json.load(open(RESULTS)))
    groups = list(df.groupby(["seq", "stride"]).indices.values())
    print(f"总窗口 {len(df)}, 分组 {len(groups)}")

    print("\n" + "=" * 100)
    print("【全局混排】Spearman / AUSE / 命中 (297 窗口一次排序), 目标=旋转RPE")
    print("=" * 100)
    print(f"{'信号':<32} {'Spearman':<10} {'AUSE':<10} {'命中':<10} {'Recall':<10} {'随机基线':<10}")
    for name, sign in SIGNALS.items():
        risk = sign * df[name].to_numpy(dtype=float)
        r = reliability_metrics(risk, df["rpe_rot_mean"].to_numpy(dtype=float))
        rho = f"{r['rho']:.4f}" if r['rho'] is not None else "None"
        au = f"{r['ause']:.4f}" if r['ause'] is not None else "None"
        print(f"{name:<32} {rho:<10} {au:<10} {r['hits']:<10.2f} "
              f"{r['recall']:<10.2%} {r['random_recall']:<10.2%}")

    print("\n" + "=" * 100)
    print("【联合分组】15组独立排序, 每组选4个, 合计60个")
    print("=" * 100)
    print(f"{'信号':<32} {'旋转RPE':<20} {'ATE':<20} {'平移RPE':<20}")
    for name, sign in SIGNALS.items():
        risk = sign * df[name].to_numpy(dtype=float)
        row_str = f"{name:<32}"
        for target in ("rpe_rot_mean", "ate", "rpe_trans_mean"):
            hits, budget, recall, _ = check_grouped(df, groups, risk, target)
            row_str += f"{hits:.2f}/{budget}({recall:.1%})   "
        print(row_str)

    # Ridge 融合
    print("-" * 100)
    row_str = f"{'Ridge四信号融合':<32}"
    for target in ("rpe_rot_mean", "ate", "rpe_trans_mean"):
        risk = ridge_loo_risk(df, target)
        hits, budget, recall, _ = check_grouped(df, groups, risk, target)
        row_str += f"{hits:.2f}/{budget}({recall:.1%})   "
    print(row_str)
    random_group = np.mean([
        check_grouped(df, groups, df["stride"].to_numpy(dtype=float), target)[3]
        for target in ("rpe_rot_mean", "ate", "rpe_trans_mean")])
    print(f"{'随机期望(各组 k/n 均值)':<32} {random_group:<20.2%} {random_group:<20.2%} "
          f"{random_group:<20.2%}")
    print("注：stride 在组内恒定，联合分组下该行为并列期望；全局混排的随机基线为 59/297。")


if __name__ == "__main__":
    main()
