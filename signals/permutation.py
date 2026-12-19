"""
signals/permutation.py — 帧排列稳定性信号（W2 信号二）

GPT 信号二：对同一组帧输入 VGGT，仅改变帧排列顺序（或 K 个位置互换），
  若位姿输出剧烈变化 -> 模型对该序列不稳定（潜在失效）。

做法：
  - baseline: 正常顺序 [0,1,2,3,4,5,6,7]
  - K=2 permutations: 随机交换 K 对相邻帧，跑 N 次
  - 计算: 对每帧位姿 (在统一坐标系下) 的方差/漂移
  - stability = 位姿漂移越小越稳定；漂移越大=越不稳定

注意：VGGT 输出是相对首帧的 T_cw，不同排列下首帧不同，需对齐到共同参考系。
  简化：取同一帧（如中间帧 idx=3）在不同排列下的位姿，对比其在 baseline 坐标系下的一致性。
"""
import numpy as np
import torch
from geometry.pose import to_4x4, inv_se3
from geometry.boreas_gt import umeyama_align


def permutation_stability(runner, image_paths, K=2, n_trials=2, seed=0):
    """
    Args:
        runner: VGGTRunner
        image_paths: list[str] 正常顺序
        K: 交换对数
        n_trials: 随机排列次数
    Returns:
        dict: permutation_drift (位姿漂移), stability_score
    """
    rng = np.random.default_rng(seed)
    S = len(image_paths)

    # baseline
    base = runner.predict(image_paths)
    base_Twc = inv_se3(to_4x4(base["T_cw"]))  # [S,4,4] 相对首帧
    base_xyz = base_Twc[:, :3, 3]

    drifts = []
    for t in range(n_trials):
        # 随机交换 K 对相邻帧
        perm = list(range(S))
        for _ in range(K):
            i = int(rng.integers(0, S - 1))
            perm[i], perm[i + 1] = perm[i + 1], perm[i]
        perm_paths = [image_paths[i] for i in perm]

        pred = runner.predict(perm_paths)
        T_wc = inv_se3(to_4x4(pred["T_cw"]))

        # GPT P0 修复：恢复原始物理帧顺序。
        # VGGT 输出顺序 = perm_paths 顺序 = [perm[0], perm[1], ...]
        # T_wc[k] 对应物理帧 perm[k]。用 inv_perm=argsort(perm) 还原到 [0,1,...,S-1]。
        inv_perm = np.argsort(perm)
        T_wc = T_wc[inv_perm]

        # 相对旋转漂移 (度): baseline 与排列后各帧的旋转差异
        rot_drifts = []
        for k in range(S):
            Rb = base_Twc[k][:3, :3]
            Rp = T_wc[k][:3, :3]
            Rrel = Rb.T @ Rp
            cosang = np.clip((np.trace(Rrel) - 1) / 2, -1, 1)
            rot_drifts.append(float(np.degrees(np.arccos(cosang))))

        drift = float(np.mean(rot_drifts))
        drifts.append(drift)

    drift = float(np.mean(drifts))
    return {
        "permutation_drift": drift,           # 旋转漂移 (度), 已恢复原始物理帧顺序
        "stability_score": 1.0 / (1.0 + drift),  # 越大越稳定
    }
