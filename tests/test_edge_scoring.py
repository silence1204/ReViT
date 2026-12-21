"""阶段 2 评分逻辑回归: 百分位映射、双/三来源公式、Top-1 与误差口径。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.w4_edge_scoring as w4


def test_percentile_midrank_and_monotonic():
    pct = w4.fit_percentile([1.0, 2.0, 2.0, 3.0, float("nan")])
    assert pct(0.0) == 0.0
    assert abs(pct(2.0) - 0.5) < 1e-12      # 两个并列 -> 中位秩
    assert pct(3.0) == 7 / 8                # 中位秩最大值 (n=4)
    assert pct(float("nan")) is None
    values = [pct(x) for x in (-1.0, 1.0, 1.5, 2.0, 2.5, 3.0, 9.0)]
    assert all(b >= a for a, b in zip(values, values[1:])), values
    assert all(0.0 <= v <= 1.0 for v in values)
    print("test_percentile_midrank_and_monotonic 通过")


def _row(n_sources, offset, d_cv, dc, vr, e_rot, e_dir,
         rot_err, dir_err, stride=1, i=1000, j=1001):
    return {
        "seq": "s", "group": 0, "stride": stride, "base": 1000,
        "i": i, "j": j, "offset": offset, "n_sources": n_sources,
        "d_cv": d_cv, "dc": dc, "vr": vr, "inv_vr": 1.0 - vr,
        "e_rot": e_rot, "e_dir": e_dir,
        "gt_rot_err_deg": rot_err, "gt_dir_err_deg": dir_err, "dir_valid": 1,
        "_Z": np.eye(4),
    }


def test_two_source_drops_divergence():
    rows = [_row(2, 0, 1.0, 0.1, 0.9, 5.0, 5.0, 1.0, 1.0),
            _row(2, 1, 2.0, 0.2, 0.8, 5.0, 5.0, 2.0, 2.0)]
    w4.score_candidates(rows)
    for r in rows:
        # 双来源: 分歧项被删去, S_R 只剩 D_CV, S_t 为 DC 与 1-VR 的均值
        assert r["s_rot"] == r["p_d_cv"]
        expected = (r["p_dc"] + r["p_inv_vr"]) / 2.0
        assert abs(r["s_trans"] - expected) < 1e-12
        assert r["s_rot_win"] is None and r["s_trans_win"] is None
    print("test_two_source_drops_divergence 通过")


def test_three_source_uses_divergence_and_window_control():
    rows = [_row(3, 0, 1.0, 0.1, 0.9, 1.0, 1.0, 1.0, 1.0),
            _row(3, 2, 2.0, 0.2, 0.8, 2.0, 2.0, 2.0, 2.0),
            _row(3, 4, 3.0, 0.3, 0.7, 3.0, 3.0, 3.0, 3.0)]
    w4.score_candidates(rows)
    for r in rows:
        assert abs(r["s_rot"] - (r["p_d_cv"] + r["p_e_rot"]) / 2.0) < 1e-12
        assert abs(r["s_trans"] - (r["p_dc"] + r["p_inv_vr"] + r["p_e_dir"]) / 3.0) < 1e-12
        assert r["s_rot_win"] == r["p_d_cv"]
        assert abs(r["s_trans_win"] - (r["p_dc"] + r["p_inv_vr"]) / 2.0) < 1e-12
    print("test_three_source_uses_divergence_and_window_control 通过")


def test_evaluate_top1_and_means():
    # 一条边: 三个来源, GT 误差 1/2/3, 评分最低的是误差最小的来源
    rows = [_row(3, 0, 1.0, 0.1, 0.9, 1.0, 1.0, 1.0, 3.0),
            _row(3, 2, 2.0, 0.2, 0.8, 2.0, 2.0, 2.0, 4.0),
            _row(3, 4, 3.0, 0.3, 0.7, 3.0, 3.0, 3.0, 5.0)]
    w4.score_candidates(rows)
    res = w4.evaluate(rows, "s_rot", "gt_rot_err_deg")
    assert res["n_edges"] == 1
    assert res["top1_score"] == 1.0
    assert abs(res["mean_selected"] - 1.0) < 1e-12
    assert abs(res["mean_random"] - 2.0) < 1e-12
    assert abs(res["mean_oracle"] - 1.0) < 1e-12
    assert abs(res["expected_random_top1"] - 1 / 3) < 1e-12

    # 评分选错时 Top-1 = 0, 选中误差为最差来源
    rows2 = [_row(3, 0, 9.0, 0.9, 0.1, 9.0, 9.0, 1.0, 1.0),
             _row(3, 2, 1.0, 0.1, 0.9, 1.0, 1.0, 9.0, 9.0),
             _row(3, 4, 9.0, 0.9, 0.1, 9.0, 9.0, 5.0, 5.0)]
    w4.score_candidates(rows2)
    res2 = w4.evaluate(rows2, "s_rot", "gt_rot_err_deg")
    assert res2["top1_score"] == 0.0
    assert abs(res2["mean_selected"] - 9.0) < 1e-12   # 选中了最差来源
    assert abs(res2["mean_oracle"] - 1.0) < 1e-12
    print("test_evaluate_top1_and_means 通过")


def test_evaluate_random_baseline_with_ties_and_missing():
    rows = [
        _row(3, 0, 1.0, 0.1, 0.9, 1.0, 1.0, 1.0, 1.0, i=1000),
        _row(3, 2, 2.0, 0.2, 0.8, 2.0, 2.0, 1.0, 2.0, i=1000),
        _row(3, 4, 3.0, 0.3, 0.7, 3.0, 3.0, 2.0, 3.0, i=1000),
        _row(3, 0, 1.0, 0.1, 0.9, 1.0, 1.0, 1.0, 1.0, i=1002),
        _row(3, 2, 2.0, 0.2, 0.8, 2.0, 2.0, None, 2.0, i=1002),
        _row(3, 4, 3.0, 0.3, 0.7, 3.0, 3.0, 2.0, 3.0, i=1002),
        _row(3, 0, 1.0, 0.1, 0.9, 1.0, 1.0, None, 1.0, i=1004),
        _row(3, 2, 2.0, 0.2, 0.8, 2.0, 2.0, None, 2.0, i=1004),
        _row(3, 4, 3.0, 0.3, 0.7, 3.0, 3.0, None, 3.0, i=1004),
    ]
    w4.score_candidates(rows)
    res = w4.evaluate(rows, "s_rot", "gt_rot_err_deg")
    assert res["n_edges"] == 2
    assert res["n_skipped_edges"] == 1
    assert res["n_missing_error_candidates"] == 4
    assert res["n_tie_edges"] == 1
    # 第一条边 2/3 个候选并列最优，第二条边 1/2 个有效候选最优。
    assert abs(res["expected_random_top1"] - ((2 / 3 + 1 / 2) / 2)) < 1e-12
    print("test_evaluate_random_baseline_with_ties_and_missing 通过")


def test_direction_undefined_for_near_zero_translation():
    assert w4._dir_angle(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])) is None
    ang = w4._dir_angle(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    assert abs(ang - 90.0) < 1e-9
    print("test_direction_undefined_for_near_zero_translation 通过")


if __name__ == "__main__":
    test_percentile_midrank_and_monotonic()
    test_two_source_drops_divergence()
    test_three_source_uses_divergence_and_window_control()
    test_evaluate_top1_and_means()
    test_evaluate_random_baseline_with_ties_and_missing()
    test_direction_undefined_for_near_zero_translation()
    print("\ntests/test_edge_scoring.py 全部通过")
