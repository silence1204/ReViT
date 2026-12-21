"""
tests/test_multiview_window_scale.py — T5 单元测试

验证:
  1. all_pairs_consistency 用 itertools.combinations 枚举全部 C(8,2)=28 对
     同一 clip 三窗共享 4/5/6/7 → 6 个共享物理对各出现 3 次
  2. window_scale.sync_window_scale 以 W1 为参考:
     - 人为把 W0 平移放大 2x, W2 平移放大 0.5x
     - 恢复后尺度系数应接近 0.5 (W0) 与 2.0 (W2)
     - 旋转部分不动
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from signals.multiview_consistency import all_pairs_consistency
from geometry.window_scale import sync_window_scale


def _make_window(offset, frame_start, stride=1, scale=1.0, rot_noise=0.0):
    """构造一个窗口: 沿 x 轴平移, scale 控制整体长度。"""
    n = 8
    frame_idxs = list(range(frame_start, frame_start + n * stride, stride))
    T_wc = np.zeros((n, 4, 4))
    T_wc[:, 0, 0] = T_wc[:, 1, 1] = T_wc[:, 2, 2] = 1.0
    T_wc[:, 3, 3] = 1.0
    # 沿 x 轴, 每帧前进 0.3*scale
    for k in range(n):
        T_wc[k, 0, 3] = k * 0.3 * scale
    return {
        "offset": offset,
        "frame_idxs": frame_idxs,
        "T_wc": T_wc,
    }


def test_all_pairs_enumeration():
    """三窗: W0(1000-1007), W1(1002-1009), W2(1004-1011)。
    - 共享帧 {1004,1005,1006,1007} → C(4,2)=6 对在 3 窗都出现
    - W0∩W1={1002,1003}, W1∩W2={1008,1009} 等 → 18 对在 2 窗出现
    物理对总数 = W0∪W1∪W2 全部 C(8,2) 对的并集 = 54
    min_overlap=2 时: 6+18=24 对被计入
    """
    w0 = _make_window(0, 1000)
    w1 = _make_window(2, 1002)
    w2 = _make_window(4, 1004)
    out = all_pairs_consistency([w0, w1, w2], min_overlap=2)

    # 总物理对 54, min_overlap=2 计入 24
    assert out["n_pairs_total"] == 54, f"总物理对应=54, 实际 {out['n_pairs_total']}"
    assert out["n_pairs_used"] == 24, f"min_overlap=2 应计入 24, 实际 {out['n_pairs_used']}"

    # 三窗都共享的 6 对 (1004-1005, 1005-1006, 1006-1007 + 跨对) 每对 n=3
    n3 = sum(1 for v in out["per_pair"].values() if v["n"] == 3)
    assert n3 == 6, f"3 窗共享对应=6, 实际 {n3}"

    # 因三窗共享沿 x 轴平移, 旋转一致性应 = 0 (都是单位旋转)
    assert out["mean_rot_consistency"] < 1e-6, f"旋转一致性应 ≈0, 实际 {out['mean_rot_consistency']}"
    print(f"test_all_pairs_enumeration 通过: total={out['n_pairs_total']}, "
          f"used={out['n_pairs_used']}, n3_shared={n3}, "
          f"rot_err={out['mean_rot_consistency']:.2e}")


def test_window_scale_basic():
    """W0 平移放大 2x, W2 平移放大 0.5x, W1=1x。
    期望: scale[0]≈0.5, scale[4]≈2.0 (ref=2 即 W1)。
    注意: 尺度同步只对齐相邻对长度比, 不同步原点 (原点对齐是位姿图优化的事)。
    """
    w0 = _make_window(0, 1000, scale=2.0)
    w1 = _make_window(2, 1002, scale=1.0)
    w2 = _make_window(4, 1004, scale=0.5)
    out = sync_window_scale([w0, w1, w2], ref_offset=2)

    s0 = out["scale"][0]
    s4 = out["scale"][4]
    # W0 平移是 W1 的 2 倍, 要乘 0.5 才能对齐 W1 尺度
    assert abs(s0 - 0.5) < 0.05, f"W0 尺度系数应≈0.5, 实际 {s0}"
    # W2 平移是 W1 的 0.5 倍, 要乘 2.0 才能对齐 W1 尺度
    assert abs(s4 - 2.0) < 0.05, f"W2 尺度系数应≈2.0, 实际 {s4}"
    assert out["scale_valid"][0] and out["scale_valid"][4]
    assert out["n_valid_ratios"][0] == 3
    assert out["ref_offset"] == 2

    # 相邻对长度比验证: 共享对 (1004,1005) 的 W0 长度 / W1 长度
    w0_scaled = out["T_wc_scaled"][0]
    w1_T = w1["T_wc"]
    w0_i = w0["frame_idxs"].index(1004)
    w0_j = w0["frame_idxs"].index(1005)
    w1_i = w1["frame_idxs"].index(1004)
    w1_j = w1["frame_idxs"].index(1005)
    len_w0 = np.linalg.norm(w0_scaled[w0_j, :3, 3] - w0_scaled[w0_i, :3, 3])
    len_w1 = np.linalg.norm(w1_T[w1_j, :3, 3] - w1_T[w1_i, :3, 3])
    # 同步后相邻对长度应一致 (都 ≈ 0.3)
    assert abs(len_w0 - len_w1) < 0.02, \
        f"同步后相邻对应一致: W0={len_w0:.3f}, W1={len_w1:.3f}"

    # 旋转部分不变: W0 原始与 scaled 旋转应相同
    np.testing.assert_allclose(out["T_wc_scaled"][0][:, :3, :3],
                                w0["T_wc"][:, :3, :3], atol=1e-9)
    print(f"test_window_scale_basic 通过: scale[0]={s0:.3f}, scale[4]={s4:.3f}, "
          f"相邻对长度 W0={len_w0:.3f} W1={len_w1:.3f}")


def test_window_scale_no_gt():
    """确认 sync_window_scale 不接受/不读 GT (签名里没有 gt 参数)。"""
    import inspect
    sig = inspect.signature(sync_window_scale)
    params = list(sig.parameters.keys())
    assert "gt" not in params, f"sync_window_scale 不应接受 gt 参数, 参数={params}"
    assert "T_wc_gt" not in params
    print("test_window_scale_no_gt 通过: 签名无 GT 参数")


def test_window_scale_insufficient_support_is_explicit():
    w0 = _make_window(0, 1000)
    w1 = _make_window(1, 2000)
    out = sync_window_scale([w0, w1], ref_offset=0)
    assert out["scale"][1] == 1.0
    assert out["scale_valid"][1] is False
    assert out["n_valid_ratios"][1] == 0
    assert out["ratio_iqr"][1] is None
    assert out["ref_offset"] == 0
    print("test_window_scale_insufficient_support_is_explicit 通过")


if __name__ == "__main__":
    test_all_pairs_enumeration()
    test_window_scale_basic()
    test_window_scale_no_gt()
    test_window_scale_insufficient_support_is_explicit()
    print("\ntests/test_multiview_window_scale.py 全部通过")
