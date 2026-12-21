"""
signals/confidence_stats.py — 置信度派生统计信号

按《ReViT 下一阶段开发与实验计划》第 4 节 (12/22) 与 5.2 节:
  - D_CV: 深度置信度变异系数, 旋转候选信号
        = std(depth_conf_per_frame, ddof=0) / mean(depth_conf_per_frame)
  - WC_CV: 世界点置信度变异系数 (对照)
  - DC / DVR: 复用既有深度一致性信号 (见 depth_consistency.py)

约定:
  - 输入为逐帧置信度均值列表 (长度=帧数, 通常=8)
  - 均值非正、非有限或缺帧时返回 NaN (无效, 不用 0 代替)
"""
import numpy as np


def variation_coefficient(per_frame_conf):
    """
    变异系数 CV = std(ddof=0) / mean。

    参数:
        per_frame_conf: list[float] 或 1D array, 逐帧置信度均值
    返回:
        float: CV; 均值非正/非有限/缺帧时返回 NaN
    """
    x = np.asarray(per_frame_conf, dtype=np.float64)
    if x.size == 0 or not np.isfinite(x).all():
        return float("nan")
    m = x.mean()
    if not np.isfinite(m) or m <= 0:
        return float("nan")
    return float(x.std(ddof=0) / m)


def confidence_stats(depth_conf_per_frame, world_conf_per_frame):
    """
    窗口级置信度派生统计。

    返回 dict:
        depth_cv:  D_CV  (旋转候选)
        world_cv: WC_CV  (对照)
        depth_conf_mean: 窗口均值 (复核一致性)
        world_conf_mean: 窗口均值
        n_frames: 有效帧数
    """
    return {
        "depth_cv": variation_coefficient(depth_conf_per_frame),
        "world_cv": variation_coefficient(world_conf_per_frame),
        "depth_conf_mean": float(np.mean(depth_conf_per_frame))
        if len(depth_conf_per_frame) else float("nan"),
        "world_conf_mean": float(np.mean(world_conf_per_frame))
        if len(world_conf_per_frame) else float("nan"),
        "n_frames": int(len(depth_conf_per_frame)),
    }
