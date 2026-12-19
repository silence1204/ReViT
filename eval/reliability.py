"""
eval/reliability.py — 可靠性评估指标（AUSE / Spearman / Recall@K）

目标：量化 VGGT 原生置信度能否"排序"位姿误差。
  - Spearman: 置信度(风险) vs 真实误差的秩相关
  - AUSE: 误差-排序曲线下面积（越接近0越好，随机基准=1）
  - Recall@K: 取置信度(风险)最高的 K% 样本，覆盖了多少比例的高误差样本

约定：
  置信度越高=模型越自信。但我们要找的是"风险"——置信度与误差的关系。
  若置信度与误差负相关（越自信越准），则 risk = -conf 能正确排序；
  若不相关/正相关，risk=-conf 排序失效，AUSE 接近随机基准。
"""
import numpy as np
from scipy.stats import spearmanr


def spearman_risk_vs_error(risk, error):
    """Spearman: risk 与 error 的秩相关。正=风险越高误差越大(好)。"""
    rho, p = spearmanr(risk, error)
    return float(rho), float(p)


def ause(risk, error):
    """
    AUSE (Area Under the Sparsification Error curve).
    逐步剔除"最高风险"样本，看剩余平均误差下降速度。
      - oracle: 剔除真实误差最大的样本（剩余最优）
      - risk-based: 剔除 risk 最大的样本
      - random: 随机剔除
    剔除 tau 比例后，保留 (1-tau) 中 risk/error 最小的样本。
    AUSE = ∫(errs_risk - errs_oracle) d(tau) / e0，非负，越小越好。
    """
    risk = np.asarray(risk)
    error = np.asarray(error)
    n = len(error)
    taus = np.linspace(0, 0.9, 10)   # 剔除比例
    # 升序: 保留前 k = 保留 risk/error 最小的 (1-tau) 比例
    order_err = np.argsort(error)    # oracle: 保留误差最小的
    order_risk = np.argsort(risk)     # risk-based: 保留 risk 最小的
    rng = np.random.default_rng(0)
    errs_risk, errs_oracle, errs_rand = [], [], []
    for tau in taus:
        # GPT P0 修复: 整数计算剔除数量 (避免浮点截断导致 k=[40,36,32,28,24,20,15,11,7,3])
        k = max(round(n * (1 - tau)), 1)
        errs_oracle.append(error[order_err[:k]].mean())
        errs_risk.append(error[order_risk[:k]].mean())
        rs = [error[rng.permutation(n)[:k]].mean() for _ in range(50)]
        errs_rand.append(np.mean(rs))
    e0 = error.mean()
    ause_val = np.trapz(np.array(errs_risk) - np.array(errs_oracle), taus) / e0
    ause_rand = np.trapz(np.array(errs_rand) - np.array(errs_oracle), taus) / e0
    return float(ause_val), float(ause_rand)


def recall_at_k(risk, error, k=0.2):
    """
    Recall@K: 取 risk 最高的 k 比例样本，覆盖了多少 top-k% 高误差样本。
    1.0=完美识别, 0.0=完全遗漏, 随机≈1.0(随机取k%覆盖k%高误差样本)。
    """
    n = len(error)
    k_n = max(int(n * k), 1)
    top_risk = set(np.argsort(-risk)[:k_n])
    top_err = set(np.argsort(-error)[:k_n])
    overlap = len(top_risk & top_err)
    return overlap / len(top_err)
