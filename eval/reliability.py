"""
eval/reliability.py — 统一可靠性评估指标

按《ReViT 代码修改与验收指南》第 4 节参考实现统一口径:
  - reliability_metrics(risk, error): 返回 n/k/hits/recall/random_recall/rho/ause
  - risk 越大 = 风险越高 (调用方需自行按信号方向取正负, 见指南 03 节)
  - error >= 0, 非负
  - Spearman 使用平均秩 (rankdata), 常量输入返回 None
  - AUSE 归一化, 与 Oracle 曲线梯形积分, 全零误差返回 None
  - Recall@20% 使用 top_weights 处理同分跨越阈值
"""
import numpy as np
from scipy.stats import rankdata


def top_weights(x, k):
    """x 中风险最高的 k 个样本的入选权重(处理同分跨越阈值)。"""
    x = np.asarray(x, dtype=float)
    cut = np.partition(x, len(x) - k)[len(x) - k]
    above, tied = x > cut, x == cut
    return above.astype(float) + tied * ((k - above.sum()) / tied.sum())


def reliability_metrics(risk, error):
    """
    统一可靠性指标。

    参数:
        risk: 1D array, 风险值, 越大越风险高
        error: 1D array, 真实误差, >= 0

    返回 dict:
        n, k, hits, recall, random_recall, rho (None if 常量), ause (None if 零误差)
    """
    r, e = np.asarray(risk, float), np.asarray(error, float)
    if r.ndim != 1 or e.shape != r.shape or len(r) < 5:
        raise ValueError("expected two 1D arrays with at least 5 samples")
    if not np.isfinite(r).all() or not np.isfinite(e).all() or (e < 0).any():
        raise ValueError("invalid risk or error")
    n = len(e)
    k = max(1, round(0.20 * n))
    hits = float(top_weights(r, k) @ top_weights(e, k))
    rho = None
    if np.ptp(r) > 0 and np.ptp(e) > 0:
        rho = float(np.corrcoef(rankdata(r), rankdata(e))[0, 1])
    area = None
    if e.mean() > 0:
        _, inv, counts = np.unique(r, return_inverse=True, return_counts=True)
        group_mean = np.bincount(inv.ravel(), weights=e) / counts
        ordered = np.repeat(group_mean, counts)
        keep = np.unique(np.rint(n * (1 - np.arange(10) / 10))
                         .astype(int).clip(1, n))[::-1]
        risk_curve = np.cumsum(ordered)[keep - 1] / keep
        oracle_curve = np.cumsum(np.sort(e))[keep - 1] / keep
        gap = (risk_curve - oracle_curve) / e.mean()
        area = float(np.sum((gap[1:] + gap[:-1]) * (-np.diff(keep) / n) / 2))
        if area < -1e-9:
            raise ArithmeticError("negative AUSE")
        area = max(0.0, area)
    return dict(n=n, k=k, hits=hits, recall=hits / k,
                random_recall=k / n, rho=rho, ause=area)
