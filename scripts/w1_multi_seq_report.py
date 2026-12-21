"""
scripts/w1_multi_seq_report.py — 多序列可靠性对比表

GPT 路线图核心产出:
  - 分序列、分 stride 统计
  - 单信号 Spearman / AUSE / Recall@20% 对比
  - 留一序列交叉验证
"""
import os, sys, json, math
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESULTS = "/var/tmp/ljq2/experiments/multi_seq_cache/multi_seq_results.json"
OUT_DIR = "/var/tmp/ljq2/experiments/multi_seq_cache"


def spearman(x, y):
    """Spearman 秩相关, 忽略 NaN"""
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 5:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    denom = math.sqrt((rx**2).sum() * (ry**2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def ause(signal, error, ascending=True):
    """AUSE: 排序后保留最小误差 k 个, 计算平均误差曲线下面积。
    ascending=True: signal 越小越不可靠(valid_ratio); False: signal 越大越不可靠(depth_conf)"""
    mask = np.isfinite(signal) & np.isfinite(error)
    s, e = signal[mask], error[mask]
    if len(e) < 10:
        return float("nan")
    order = np.argsort(s if ascending else -s)
    e_sorted = e[order]
    ks = [round(len(e) * f) for f in [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]]
    ks = [k for k in ks if k >= 1]
    errs = [e_sorted[:k].mean() for k in ks]
    # AUSE = sum(errs) / len(errs) - 整体均值 (越低越好)
    return float(np.mean(errs) - e.mean())


def recall_at_k(signal, error, k_ratio=0.20, ascending=True):
    """Recall@20%: 取 signal 排序后最不可靠的 20% 窗口, 命中高误差(后20%)的比例"""
    mask = np.isfinite(signal) & np.isfinite(error)
    s, e = signal[mask], error[mask]
    if len(e) < 10:
        return float("nan")
    n = len(e)
    k = max(1, round(n * k_ratio))
    # 高误差集合: error 最大的 k 个
    high_err = set(np.argsort(-e)[:k])
    # 最不可靠窗口: signal 排序后指定端的 k 个
    if ascending:
        worst = set(np.argsort(s)[:k])  # valid_ratio 最小
    else:
        worst = set(np.argsort(-s)[:k])  # conf 最大
    return len(worst & high_err) / k


def analyze(results, label="全部"):
    """对一组 results 算单信号对比表"""
    e_rot = np.array([r["rpe_rot_mean"] for r in results])
    e_ate = np.array([r["ate"] for r in results])

    signals = {
        "depth_conf": (np.array([r["depth_conf"] for r in results]), False),
        "world_conf": (np.array([r["world_conf"] for r in results]), False),
        "mean_valid_ratio": (np.array([r["mean_valid_ratio"] for r in results]), True),
        "min_valid_ratio": (np.array([r["min_valid_ratio"] for r in results]), True),
        "dc_error": (np.array([r["mean_depth_consistency_error"] for r in results]), False),
        "valid_depth_ratio": (np.array([r["mean_valid_depth_ratio"] for r in results]), True),
    }

    table = []
    for name, (sig, asc) in signals.items():
        sp_rot = spearman(sig, e_rot)
        sp_ate = spearman(sig, e_ate)
        au = ause(sig, e_rot, ascending=asc)
        rc = recall_at_k(sig, e_rot, 0.20, ascending=asc)
        table.append({
            "signal": name,
            "spearman_rot": sp_rot,
            "spearman_ate": sp_ate,
            "ause": au,
            "recall@20": rc,
        })
    return table


def main():
    results = json.load(open(RESULTS))
    # 过滤掉 depth_conf/world_conf 全 NaN 的窗口
    n_nan_conf = sum(1 for r in results if math.isnan(r["depth_conf"]))
    print(f"总窗口 {len(results)}, depth_conf 为 NaN 的有 {n_nan_conf}")

    # === 1. 整体对比表 ===
    print("\n" + "=" * 70)
    print("【整体】单信号可靠性对比 (误差指标 = RPE 旋转角)")
    print("=" * 70)
    table = analyze(results)
    print(f"{'信号':<22} {'Spearman(rot)':<16} {'Spearman(ate)':<16} {'AUSE':<10} {'Recall@20%':<10}")
    for t in table:
        print(f"{t['signal']:<22} {t['spearman_rot']:<16.3f} {t['spearman_ate']:<16.3f} {t['ause']:<10.4f} {t['recall@20']:<10.2f}")

    # === 2. 分序列 ===
    print("\n" + "=" * 70)
    print("【分序列】Spearman(rot) 对比")
    print("=" * 70)
    by_seq = defaultdict(list)
    for r in results:
        by_seq[r["seq"]].append(r)
    print(f"{'序列':<35} {'depth_conf':<12} {'world_conf':<12} {'valid_ratio':<12} {'dc_error':<12}")
    for seq, rs in by_seq.items():
        t = analyze(rs)
        row = {x["signal"]: x["spearman_rot"] for x in t}
        print(f"{seq:<35} {row['depth_conf']:<12.3f} {row['world_conf']:<12.3f} {row['mean_valid_ratio']:<12.3f} {row['dc_error']:<12.3f}")

    # === 3. 分 stride ===
    print("\n" + "=" * 70)
    print("【分 stride】Spearman(rot) 对比 (同 stride 内)")
    print("=" * 70)
    by_stride = defaultdict(list)
    for r in results:
        by_stride[r["stride"]].append(r)
    print(f"{'stride':<8} {'n':<6} {'depth_conf':<12} {'world_conf':<12} {'valid_ratio':<12} {'dc_error':<12}")
    for st in sorted(by_stride):
        rs = by_stride[st]
        t = analyze(rs)
        row = {x["signal"]: x["spearman_rot"] for x in t}
        print(f"{st:<8} {len(rs):<6} {row['depth_conf']:<12.3f} {row['world_conf']:<12.3f} {row['mean_valid_ratio']:<12.3f} {row['dc_error']:<12.3f}")

    # === 4. 留一序列交叉验证 ===
    print("\n" + "=" * 70)
    print("【留一序列交叉验证】Recall@20% (valid_ratio)")
    print("=" * 70)
    seqs = list(by_seq.keys())
    print(f"{'训练序列(留一)':<35} {'valid_ratio Recall@20%':<25}")
    for held_out in seqs:
        train = [r for r in results if r["seq"] != held_out]
        test = [r for r in results if r["seq"] == held_out]
        # 用 valid_ratio 在 test 上评
        sig = np.array([r["mean_valid_ratio"] for r in test])
        err = np.array([r["rpe_rot_mean"] for r in test])
        rc = recall_at_k(sig, err, 0.20, ascending=True)
        print(f"{held_out:<35} {rc:<25.2f}")

    # 保存
    out = {
        "overall": table,
        "by_seq": {seq: analyze(rs) for seq, rs in by_seq.items()},
        "by_stride": {str(st): analyze(rs) for st, rs in by_stride.items()},
    }
    json.dump(out, open(os.path.join(OUT_DIR, "reliability_table.json"), "w"), indent=2)
    print(f"\n结果已保存: {OUT_DIR}/reliability_table.json")


if __name__ == "__main__":
    main()
