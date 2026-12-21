"""
scripts/w1_ridge_loo.py — Ridge 留一序列验证 (指南 09 项)

四信号 (mean_valid_ratio, min_valid_ratio, depth_consistency_error, valid_depth_ratio)
做特征, 留一序列训练 Ridge, 在测试序列上预测 log(error), 再按联合分组排序。

复现指南 5.2 基准: 四信号 Ridge 平移 RPE 命中 30/60 (50%)。
"""
import os, sys, json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.reliability import reliability_metrics

RESULTS = "/home/member/ljq2/revit_backup_UODAfTJy/multi_seq_results.json"


def ridge_loo_risk(df, target):
    """留一序列 Ridge: 用另两条序列训练, 预测测试序列的 log(error)。"""
    X = np.column_stack([
        -df["mean_valid_ratio"], -df["min_valid_ratio"],
        df["mean_depth_consistency_error"], -df["mean_valid_depth_ratio"],
    ])
    y = df[target].to_numpy(dtype=float)
    seq = df["seq"].to_numpy()
    assert np.isfinite(X).all() and np.isfinite(y).all() and (y > 0).all()

    risk = np.full(len(y), np.nan)
    for held_out in np.unique(seq):
        test = seq == held_out
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(X[~test], np.log(y[~test]))
        risk[test] = model.predict(X[test])
    return risk


def main():
    df = pd.DataFrame(json.load(open(RESULTS)))
    groups = list(df.groupby(["seq", "stride"]).indices.values())

    print("=" * 80)
    print("【Ridge 留一序列验证】四信号融合 risk, 联合分组排序")
    print("=" * 80)
    print(f"{'目标':<20} {'命中':<15} {'Recall':<10}")
    for target in ("rpe_rot_mean", "ate", "rpe_trans_mean"):
        risk = ridge_loo_risk(df, target)
        rows = [reliability_metrics(risk[g], df[target].to_numpy()[g]) for g in groups]
        hits = sum(r["hits"] for r in rows)
        budget = sum(r["k"] for r in rows)
        recall = np.mean([r["recall"] for r in rows])
        print(f"{target:<20} {hits:.0f}/{budget:.0f}       {recall:.2%}")

    print("\n指南基准: 旋转 11/60(18.33%), ATE 24/60(40.00%), 平移 30/60(50.00%)")


if __name__ == "__main__":
    main()
