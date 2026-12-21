"""
scripts/w1_reliability_eval.py — 原生置信度可靠性评估 (迁移到统一指标)

输入: experiments/geometry_sweep/sweep_results.json (40 窗口, 历史)
输出: AUSE / Spearman / Recall@K 表, 对比 depth_conf / world_conf / Random

已迁移: 旧 spearman_risk_vs_error/ause/recall_at_k 已移除, 改用统一 reliability_metrics()
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval.reliability import reliability_metrics

SWEEP = os.path.join(ROOT, "experiments", "geometry_sweep", "sweep_results.json")


def main():
    data = json.load(open(SWEEP))
    n = len(data)
    print(f"样本数: {n} (历史40窗, 仅作记录)")

    error = np.array([r["rpe_rot_mean"] for r in data])
    depth_conf = np.array([r["depth_conf"] for r in data])
    world_conf = np.array([r["world_conf"] for r in data])
    mean_valid_ratio = np.array([r.get("mean_valid_ratio", np.nan) for r in data])
    perm_drift = np.array([r.get("permutation_drift", np.nan) for r in data])

    # 风险方向: 越高越风险
    candidates = {
        "depth_conf (risk=-conf)": -depth_conf,
        "world_conf (risk=-conf)": -world_conf,
        "mean_valid_ratio (risk=-v)": -mean_valid_ratio,
        "permutation_drift (risk=+d)": perm_drift,
        "stride (几何退化)": np.array([r["stride"] for r in data]),
    }

    print("\n" + "=" * 78)
    print(f"{'排序方法':<28} {'Spearman':<12} {'AUSE':<12} {'Recall@20%':<10}")
    print("-" * 78)
    for name, risk in candidates.items():
        try:
            m = reliability_metrics(risk, error)
            rho = f"{m['rho']:+.3f}" if m['rho'] is not None else "None"
            au = f"{m['ause']:.3f}" if m['ause'] is not None else "None"
            print(f"{name:<28} {rho:<12} {au:<12} {m['recall']:<10.2f}")
        except Exception as e:
            print(f"{name:<28} 无效: {e}")

    # random 基准
    rng = np.random.default_rng(0)
    rand_risk = rng.permutation(error)
    m = reliability_metrics(rand_risk, error)
    rho = f"{m['rho']:+.3f}" if m['rho'] is not None else "None"
    au = f"{m['ause']:.3f}" if m['ause'] is not None else "None"
    print(f"{'Random (基准)':<28} {rho:<12} {au:<12} {m['recall']:<10.2f}")
    print("=" * 78)
    print("\n注: 历史40窗结论已被多序列v2修正, 此脚本仅验证统一指标入口可用。")


if __name__ == "__main__":
    main()
