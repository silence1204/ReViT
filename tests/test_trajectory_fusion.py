"""阶段 3 轨迹融合回归: 四元数/旋转均值、来源选择、轨迹累乘。"""
import os
import sys
import json
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.w5_trajectory_fusion as w5


def _rot_z(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0.0],
                     [np.sin(a), np.cos(a), 0.0],
                     [0.0, 0.0, 1.0]])


def _Z(rot_deg=0.0, tx=0.0):
    Z = np.eye(4)
    Z[:3, :3] = _rot_z(rot_deg)
    Z[:3, 3] = [tx, 0.0, 0.0]
    return Z


def _cand(offset, Z, s_rot=0.5, s_trans=0.5):
    return {"offset": offset, "_Z": Z, "s_rot": s_rot, "s_trans": s_trans}


def test_quat_roundtrip_and_rot_mean():
    R = _rot_z(37.0)
    q = w5._mat_to_quat(R)
    np.testing.assert_allclose(w5._quat_to_mat(q), R, atol=1e-12)

    mean = w5.rot_mean([R, R, R], np.ones(3) / 3)
    np.testing.assert_allclose(mean, R, atol=1e-10)

    # 对称的两个旋转, 等权均值应落在中间
    mid = w5.rot_mean([_rot_z(0.0), _rot_z(20.0)], np.array([0.5, 0.5]))
    np.testing.assert_allclose(mid, _rot_z(10.0), atol=1e-9)
    print("test_quat_roundtrip_and_rot_mean 通过")


def test_fixed_priority_prefers_offset_two():
    cands = [_cand(0, _Z(tx=1.0)), _cand(2, _Z(tx=10.0)), _cand(4, _Z(tx=100.0))]
    Z = w5.select_pose(cands, "B0_fixed")
    np.testing.assert_allclose(Z[:3, 3], [10.0, 0.0, 0.0])

    # 缺 offset 2 时退到 offset 0
    Z = w5.select_pose([_cand(0, _Z(tx=1.0)), _cand(4, _Z(tx=100.0))], "B0_fixed")
    np.testing.assert_allclose(Z[:3, 3], [1.0, 0.0, 0.0])
    print("test_fixed_priority_prefers_offset_two 通过")


def test_hard_selection_splits_branches():
    cands = [_cand(0, _Z(rot_deg=5.0, tx=1.0), s_rot=0.1, s_trans=0.9),
             _cand(2, _Z(rot_deg=50.0, tx=10.0), s_rot=0.9, s_trans=0.1)]
    Z = w5.select_pose(cands, "B3_select")
    np.testing.assert_allclose(Z[:3, 3], [10.0, 0.0, 0.0])      # 平移来自 offset 2
    np.testing.assert_allclose(Z[:3, :3], _rot_z(5.0), atol=1e-12)  # 旋转来自 offset 0
    print("test_hard_selection_splits_branches 通过")


def test_soft_and_equal_fusion_midpoint():
    cands = [_cand(0, _Z(tx=0.0), s_rot=0.3, s_trans=0.3),
             _cand(2, _Z(tx=2.0), s_rot=0.3, s_trans=0.3)]
    Z_eq = w5.select_pose(cands, "B2_equal")
    np.testing.assert_allclose(Z_eq[:3, 3], [1.0, 0.0, 0.0])
    Z_soft = w5.select_pose(cands, "B4_soft", tau=0.25)
    np.testing.assert_allclose(Z_soft[:3, 3], [1.0, 0.0, 0.0], atol=1e-12)
    print("test_soft_and_equal_fusion_midpoint 通过")


def test_trajectory_accumulation():
    edge_map = {}
    for k in range(3):
        i, j = 1000 + k, 1001 + k
        edge_map[(i, j)] = [_cand(2, _Z(tx=1.0))]
    traj, nodes = w5.build_trajectory(edge_map, "B0_fixed")
    assert nodes == [1000, 1001, 1002, 1003]
    np.testing.assert_allclose(traj[:, 0, 3], [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(traj[0], np.eye(4))
    print("test_trajectory_accumulation 通过")


def test_clip_metrics_perfect_trajectory():
    nodes = [1000 + k for k in range(4)]
    traj = np.stack([_Z(tx=float(k)) for k in range(4)])
    gt = {n: _Z(tx=float(k) * 3.0) for k, n in enumerate(nodes)}  # 仅尺度不同
    m = w5.clip_metrics(traj, gt, nodes)
    assert m["ate"] is not None and m["ate"] < 1e-9
    assert m["rpe_rot"] is not None and m["rpe_rot"] < 1e-9
    print("test_clip_metrics_perfect_trajectory 通过")


def test_oracle_selects_best_rotation_and_translation():
    gt_z = _Z(rot_deg=0.0, tx=1.0)
    cands = [_cand(0, _Z(rot_deg=10.0, tx=1.1)),
             _cand(2, _Z(rot_deg=1.0, tx=5.0))]
    Z = w5.select_oracle_pose(cands, gt_z, scale=1.0)
    np.testing.assert_allclose(Z[:3, :3], _rot_z(1.0), atol=1e-12)
    np.testing.assert_allclose(Z[:3, 3], [1.1, 0.0, 0.0])
    print("test_oracle_selects_best_rotation_and_translation 通过")


def test_oracle_trajectory_recovers_perfect_sources():
    edge_map = {}
    gt = {}
    for k in range(4):
        gt[1000 + k] = _Z(tx=float(k))
    for k in range(3):
        i, j = 1000 + k, 1001 + k
        edge_map[(i, j)] = [_cand(0, _Z(rot_deg=10.0, tx=1.0)),
                            _cand(2, _Z(rot_deg=0.0, tx=1.0))]
    traj, nodes = w5.build_oracle_trajectory(edge_map, gt)
    metrics = w5.clip_metrics(traj, gt, nodes)
    assert metrics["ate"] < 1e-9
    assert metrics["rpe_rot"] < 1e-9
    print("test_oracle_trajectory_recovers_perfect_sources 通过")


def test_rot_and_trans_branch_ablation():
    cands = [_cand(0, _Z(rot_deg=0.0, tx=0.0), s_rot=0.0, s_trans=0.0),
             _cand(2, _Z(rot_deg=20.0, tx=2.0), s_rot=1.0, s_trans=1.0)]
    z_r = w5.select_pose(cands, "R_rot", tau=0.01)
    np.testing.assert_allclose(z_r[:3, :3], _rot_z(0.0), atol=1e-10)
    np.testing.assert_allclose(z_r[:3, 3], [1.0, 0.0, 0.0])  # 平移仍等权
    z_t = w5.select_pose(cands, "T_trans", tau=0.01)
    np.testing.assert_allclose(z_t[:3, :3], _rot_z(10.0), atol=1e-9)  # 旋转仍等权
    np.testing.assert_allclose(z_t[:3, 3], [0.0, 0.0, 0.0], atol=1e-12)
    print("test_rot_and_trans_branch_ablation 通过")


def test_translation_error_decomposition():
    pred = np.array([2.0, 1.0, -0.5])
    gt = np.array([1.0, -2.0, 0.25])
    dec = w5.decompose_translation_error(pred, gt)
    assert dec["identity_abs_error_m2"] < 1e-12
    assert abs(dec["length_sq_m2"] + dec["direction_sq_m2"]
               - dec["vector_sq_m2"]) < 1e-12
    zero = w5.decompose_translation_error(np.zeros(3), np.zeros(3))
    assert zero["theta_deg"] is None and zero["vector_sq_m2"] == 0.0
    print("test_translation_error_decomposition 通过")


def test_b1_averages_per_clip_before_overall_stats():
    runs = [
        [{"seq": "s", "group": 0, "stride": 1, "base": 0, "method": "B1_random",
          "ate": 0.0, "rpe_rot": 0.0, "rpe_trans": 0.0},
         {"seq": "s", "group": 1, "stride": 1, "base": 0, "method": "B1_random",
          "ate": 10.0, "rpe_rot": 1.0, "rpe_trans": 1.0}],
        [{"seq": "s", "group": 0, "stride": 1, "base": 0, "method": "B1_random",
          "ate": 2.0, "rpe_rot": 2.0, "rpe_trans": 2.0},
         {"seq": "s", "group": 1, "stride": 1, "base": 0, "method": "B1_random",
          "ate": 20.0, "rpe_rot": 3.0, "rpe_trans": 3.0}],
    ]
    avg = w5.average_seed_runs(runs)
    assert [r["ate"] for r in avg] == [1.0, 15.0]
    summary = w5.summarize_method(avg)
    assert summary["n_clips"] == 2
    assert summary["ate"]["mean"] == 8.0
    assert summary["ate"]["median"] == 8.0  # 不是种子 0 的 5.0
    print("test_b1_averages_per_clip_before_overall_stats 通过")


def test_main_entry_propagates_tau():
    def make_rows():
        rows = []
        for k in range(11):
            for offset, rot, tx, good in ((0, 0.0, 1.0, True),
                                          (2, 20.0, 2.0, False)):
                rows.append({
                    "seq": "s", "group": 0, "stride": 1, "base": 0,
                    "i": k, "j": k + 1, "offset": offset, "n_sources": 2,
                    "d_cv": 0.1 if good else 10.0,
                    "dc": 0.1 if good else 10.0,
                    "vr": 0.9 if good else 0.1,
                    "inv_vr": 0.1 if good else 0.9,
                    "e_rot": 0.0, "e_dir": 0.0,
                    "_Z": _Z(rot_deg=rot, tx=tx),
                })
        return rows

    originals = (w5.w4.load_clip_windows, w5.w4.build_candidates,
                 w5.load_camera_poses, w5.B1_SEEDS, sys.argv)
    results = {}
    try:
        w5.w4.load_clip_windows = lambda manifest, cache_dir: {"synthetic": True}
        w5.w4.build_candidates = lambda clips, min_sources=2: (make_rows(), {})
        w5.load_camera_poses = lambda path: (
            None, {i: _Z(tx=float(i)) for i in range(12)})
        w5.B1_SEEDS = (0,)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = os.path.join(tmp, "manifest.json")
            with open(manifest, "w") as f:
                json.dump([], f)
            for tau in (0.05, 1.0):
                out_dir = os.path.join(tmp, str(tau))
                sys.argv = ["w5_trajectory_fusion.py", "--manifest", manifest,
                            "--cache-dir", tmp, "--out-dir", out_dir,
                            "--tau", str(tau)]
                w5.main()
                with open(os.path.join(out_dir, "trajectory_summary.json")) as f:
                    results[tau] = json.load(f)
    finally:
        (w5.w4.load_clip_windows, w5.w4.build_candidates,
         w5.load_camera_poses, w5.B1_SEEDS, sys.argv) = originals

    b2_low = results[0.05]["methods"]["B2_equal"]["ate"]["mean"]
    b2_high = results[1.0]["methods"]["B2_equal"]["ate"]["mean"]
    b4_low = results[0.05]["methods"]["B4_soft"]["ate"]["mean"]
    b4_high = results[1.0]["methods"]["B4_soft"]["ate"]["mean"]
    assert abs(b2_low - b2_high) < 1e-12
    assert abs(b4_low - b4_high) > 1e-6, (b4_low, b4_high)
    assert b4_low < b4_high
    assert results[0.05]["tau"] == 0.05 and results[1.0]["tau"] == 1.0
    print("test_main_entry_propagates_tau 通过")


if __name__ == "__main__":
    test_quat_roundtrip_and_rot_mean()
    test_fixed_priority_prefers_offset_two()
    test_hard_selection_splits_branches()
    test_soft_and_equal_fusion_midpoint()
    test_rot_and_trans_branch_ablation()
    test_translation_error_decomposition()
    test_b1_averages_per_clip_before_overall_stats()
    test_trajectory_accumulation()
    test_clip_metrics_perfect_trajectory()
    test_oracle_selects_best_rotation_and_translation()
    test_oracle_trajectory_recovers_perfect_sources()
    test_main_entry_propagates_tau()
    print("\ntests/test_trajectory_fusion.py 全部通过")
