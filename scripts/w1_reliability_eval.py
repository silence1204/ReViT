"""
scripts/w1_reliability_eval.py — 原生置信度可靠性评估

输入: experiments/geometry_sweep/sweep_results.json (40 窗口)
输出: AUSE / Spearman / Recall@K 表, 对比 depth_conf / world_conf / Random
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval.reliability import spearman_risk_vs_error, ause, recall_at_k

SWEEP = os.path.join(ROOT, "experiments", "geometry_sweep", "sweep_results.json")


def main():
    data = json.load(open(SWEEP))
    n = len(data)
    print(f"样本数: {n}")

    # 误差用 RPE 旋转 (度) 作为真实位姿误差
    error = np.array([r["rpe_rot_mean"] for r in data])
    depth_conf = np.array([r["depth_conf"] for r in data])
    world_conf = np.array([r["world_conf"] for r in data])

    # 置信度越高=越自信。若想"找风险", 用 -conf (越不自信=风险越高)
    # 但若置信度与误差不相关, -conf 排序也无效
    mean_valid_ratio = np.array([r.get("mean_valid_ratio", np.nan) for r in data])
    perm_drift = np.array([r.get("permutation_drift", np.nan) for r in data])
    candidates = {
        "depth_conf (risk=-conf)": -depth_conf,
        "world_conf (risk=-conf)": -world_conf,
        "mean_valid_ratio (risk=-v)": -mean_valid_ratio,  # 有效投影比例越低=重叠越少=风险越高
        "permutation_drift (risk=+d)": perm_drift,         # 位姿漂移越大=越不稳定=风险越高
        "stride (几何退化)": np.array([r["stride"] for r in data]),  # 已知失效源, 上界参考
    }

    print("\n" + "=" * 78)
    print(f"{'排序方法':<28} {'Spearman(风险vs误差)':<22} {'AUSE(越小越好)':<16} {'Recall@20%':<10}")
    print("-" * 78)
    for name, risk in candidates.items():
        rho, p = spearman_risk_vs_error(risk, error)
        ause_val, ause_rand = ause(risk, error)
        rec = recall_at_k(risk, error, k=0.2)
        print(f"{name:<28} {rho:+.3f} (p={p:.3f})     {ause_val:<16.3f} {rec:<10.2f}")
    # random 基准
    rng = np.random.default_rng(0)
    rand_risk = rng.permutation(error)  # 随机排序
    rho_r, _ = spearman_risk_vs_error(rand_risk, error)
    ause_rv, ause_rand2 = ause(rand_risk, error)
    rec_r = recall_at_k(rand_risk, error, k=0.2)
    print(f"{'Random (基准)':<28} {rho_r:+.3f}                {ause_rand2:<16.3f} {rec_r:<10.2f}")
    print("=" * 78)

    # 解读
    print("\n解读:")
    print("- Spearman 越接近 +1: 风险越高误差越大(排序有效)")
    print("- AUSE 越接近 0: 风险排序接近 oracle; 接近 random(基准) = 排序失效")
    print("- Recall@20%: 取风险最高20%样本, 命中top20%高误差的比例; 随机期望=0.20")


if __name__ == "__main__":
    main()
