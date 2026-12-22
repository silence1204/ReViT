import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.pose import relative_pose, se3_log, so3_log
from eval.pose_metrics import rot_deg
import scripts.w6_pose_graph as w6


def _rot_z(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0.0],
                     [np.sin(a), np.cos(a), 0.0],
                     [0.0, 0.0, 1.0]])


def _pose(x, yaw=0.0):
    T = np.eye(4)
    T[:3, :3] = _rot_z(yaw)
    T[:3, 3] = [x, 0.1 * np.sin(x), 0.02 * x]
    return T


def _window(offset, scale, left_yaw, origin):
    start = offset
    gt = [_pose(float(k), yaw=2.0 * k) for k in range(start, start + 8)]
    left = np.eye(4)
    left[:3, :3] = _rot_z(left_yaw)
    result = []
    for T in gt:
        W = np.eye(4)
        W[:3, :3] = left[:3, :3] @ T[:3, :3]
        W[:3, 3] = scale * (left[:3, :3] @ T[:3, 3]) + np.asarray(origin)
        result.append(W)
    return {"frame_idxs": list(range(start, start + 8)), "T_wc": np.stack(result)}


def _windows():
    return {
        0: _window(0, 2.0, 17.0, [4.0, -2.0, 1.0]),
        2: _window(2, 1.0, -8.0, [-1.0, 3.0, 2.0]),
        4: _window(4, 0.5, 31.0, [2.0, 5.0, -3.0]),
    }


def test_se3_exp_log_roundtrip():
    xi = np.array([0.02, -0.03, 0.04, 0.5, -0.2, 0.1])
    T = w6.se3_exp(xi)
    np.testing.assert_allclose(se3_log(T), xi, atol=1e-10)
    np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12)
    print("test_se3_exp_log_roundtrip 通过")


def test_graph_counts_weights_and_window_invariance():
    graph = w6.build_graph(_windows())
    assert len(graph["nodes"]) == 12
    assert len(graph["observations"]) == 39
    assert sum(o["kind"] == "adj" for o in graph["observations"]) == 21
    assert sum(o["kind"] == "skip" for o in graph["observations"]) == 18
    by_pair = {}
    for obs in graph["observations"]:
        by_pair.setdefault((obs["i"], obs["j"]), []).append(obs)
    assert len(by_pair) == 21
    for observations in by_pair.values():
        assert abs(sum(o["weight"] ** 2 for o in observations) - 1.0) < 1e-12
        reference = observations[0]["Z"]
        for obs in observations[1:]:
            np.testing.assert_allclose(obs["Z"], reference, atol=1e-9)
    result = w6.optimize_pose_graph(
        graph, {"rot_rad": 0.1, "trans_normalized": 0.1}, max_nfev=20)
    assert result["initial_cost"] < 1e-16
    assert result["cost"] < 1e-16
    np.testing.assert_allclose(result["trajectory"], graph["init"], atol=1e-8)
    print("test_graph_counts_weights_and_window_invariance 通过")


def test_cross_step_residual_is_not_derived_from_b2():
    graph = w6.build_graph(_windows())
    # 只扰动跨步来源，B2 相邻边初始化保持不变；跨步初始残差必须非零。
    for obs in graph["observations"]:
        if obs["kind"] == "skip" and obs["offset"] == 0:
            obs["Z"] = obs["Z"].copy()
            obs["Z"][:3, 3] += [0.08, -0.03, 0.02]
    result = w6.optimize_pose_graph(
        graph, {"rot_rad": 0.1, "trans_normalized": 0.1}, max_nfev=100)
    assert result["n_observations"] == 39
    assert result["initial_cost"] > 1e-6
    assert result["cost"] < result["initial_cost"] * 0.9
    np.testing.assert_allclose(result["trajectory"][0], graph["init"][0], atol=1e-12)
    assert np.linalg.norm(result["trajectory"] - graph["init"]) > 1e-5
    print("test_cross_step_residual_is_not_derived_from_b2 通过")


def test_pg_adj_uses_only_adjacent_observations():
    graph = w6.build_graph(_windows())
    for obs in graph["observations"]:
        if obs["kind"] == "skip":
            obs["Z"] = obs["Z"].copy()
            obs["Z"][:3, 3] += [10.0, 0.0, 0.0]
    result = w6.optimize_pose_graph(graph, {"rot_rad": 0.1, "trans_normalized": 0.1},
                                    adjacency_only=True, max_nfev=20)
    assert result["n_observations"] == 21
    assert result["initial_cost"] < 1e-16
    np.testing.assert_allclose(result["trajectory"], graph["init"], atol=1e-8)
    print("test_pg_adj_uses_only_adjacent_observations 通过")


def test_small_angle_rotation_metrics():
    for angle in (1.49e-8, 1e-4):
        R = np.array([[1.0, 0.0, 0.0],
                      [0.0, np.cos(angle), -np.sin(angle)],
                      [0.0, np.sin(angle), np.cos(angle)]])
        if angle == 1e-4:
            R = R.astype(np.float32).astype(np.float64)
        np.testing.assert_allclose(np.linalg.norm(so3_log(R)), angle, rtol=1e-5, atol=1e-12)
        measured = rot_deg(np.eye(3), R)
        np.testing.assert_allclose(measured, np.degrees(angle), rtol=1e-5, atol=1e-10)
        assert measured > 0.0
    print("test_small_angle_rotation_metrics 通过")


if __name__ == "__main__":
    test_se3_exp_log_roundtrip()
    test_graph_counts_weights_and_window_invariance()
    test_cross_step_residual_is_not_derived_from_b2()
    test_pg_adj_uses_only_adjacent_observations()
    test_small_angle_rotation_metrics()
    print("\ntests/test_pose_graph.py 全部通过")
