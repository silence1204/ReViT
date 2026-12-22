import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.w7_cloud_eval as w7


def _window(offset, depth_value):
    depth = np.full((8, 4, 4), depth_value, dtype=np.float64)
    K = np.tile(np.array([[4.0, 0.0, 1.5], [0.0, 4.0, 1.5], [0.0, 0.0, 1.0]]), (8, 1, 1))
    return {"offset": offset, "frame_idxs": list(range(offset, offset + 8)),
            "T_wc": np.tile(np.eye(4), (8, 1, 1)), "K": K,
            "depth": depth, "depth_conf": np.ones_like(depth),
            "rgb": np.ones((8, 4, 4, 3), dtype=np.float32)}


def _frames(size=32, depth_value=1.0, confidences=(5.0, 5.0), threshold=1.0):
    """32×32 恒等投影帧；返回 [源帧, 目标帧]，内参主点落在像素中心。"""
    focal = 30.0
    center = (size - 1) / 2.0
    depth = np.full((size, size), depth_value, dtype=np.float64)
    K = np.array([[focal, 0.0, center], [0.0, focal, center], [0.0, 0.0, 1.0]])
    frames = []
    for confidence in confidences:
        conf = np.full((size, size), confidence, dtype=np.float64)
        valid = (depth > 1e-6) & (conf >= threshold)
        v, u = np.nonzero(valid)
        z = depth[v, u]
        cam = np.stack(((u - K[0, 2]) * z / K[0, 0],
                        (v - K[1, 2]) * z / K[1, 1], z), axis=1)
        frames.append({"depth": depth, "K": K, "valid_mask": valid,
                       "cam": cam, "colors": np.ones((len(z), 3)),
                       "source_valid_n": int(valid.sum())})
    return frames


def test_source_priority_and_depth_scaling():
    windows = {offset: _window(offset, value)
               for offset, value in ((0, 2.0), (2, 3.0), (4, 4.0))}
    frames, offsets = w7.make_frames(windows, list(range(12)), {0: 2.0, 2: 1.0, 4: 0.5}, 1.0)
    assert offsets == [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4]
    assert np.all(frames[0]["depth"] == 4.0)
    assert np.all(frames[2]["depth"] == 3.0)
    assert np.all(frames[10]["depth"] == 4.0 * 0.5)
    assert all("valid_mask" in frame for frame in frames)
    print("test_source_priority_and_depth_scaling 通过")


def test_edge_pixels_counted_under_identity():
    frames = _frames()
    trajectories = {method: np.tile(np.eye(4), (2, 1, 1)) for method in w7.METHODS}
    row = w7.direction_metrics(frames, 0, 1, trajectories)
    assert row["source_valid_px"] == 1024
    assert row["common_valid_px"] == 1024, row["common_valid_px"]
    assert row["common_valid_ratio"] == 1.0
    for method in w7.METHODS:
        slug = w7.SLUG[method]
        assert row[f"{slug}_coverage"] == 1.0
        assert row[f"{slug}_depth_rel_error"] == 0.0
    print("test_edge_pixels_counted_under_identity 通过")


def test_target_confidence_mask_rejects_all():
    frames = _frames(confidences=(5.0, 0.0), threshold=1.0)
    trajectories = {method: np.tile(np.eye(4), (2, 1, 1)) for method in w7.METHODS}
    row = w7.direction_metrics(frames, 0, 1, trajectories)
    assert row["common_valid_px"] == 0
    assert row["common_valid_ratio"] == 0.0
    assert row["no_overlap"] == 1
    for method in w7.METHODS:
        slug = w7.SLUG[method]
        assert row[f"{slug}_coverage"] == 0.0
        assert row[f"{slug}_depth_rel_error"] is None
    print("test_target_confidence_mask_rejects_all 通过")


def test_unit_depth_pg0_shift_relative_error():
    frames = _frames()
    trajectories = {method: np.tile(np.eye(4), (2, 1, 1)) for method in w7.METHODS}
    trajectories["PG0"][0, 2, 3] = 0.1
    row = w7.direction_metrics(frames, 0, 1, trajectories)
    assert row["common_valid_px"] == 1024
    assert row["B2_depth_rel_error"] == 0.0
    assert abs(row["PG0_depth_rel_error"] - 0.1 / 1.1) < 1e-12
    print("test_unit_depth_pg0_shift_relative_error 通过")


def test_voxel_cloud_uses_fixed_crop():
    points = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0],
                       [0.2, 0.0, 0.0], [10.0, 0.0, 0.0]])
    colors = np.ones((4, 3))
    reduced, _ = w7.voxel_cloud(points, colors, np.zeros(3), np.ones(3), voxel_size=0.05)
    assert reduced.shape == (2, 3)
    np.testing.assert_allclose(reduced[:, 0], [0.005, 0.2])
    print("test_voxel_cloud_uses_fixed_crop 通过")


if __name__ == "__main__":
    test_source_priority_and_depth_scaling()
    test_edge_pixels_counted_under_identity()
    test_target_confidence_mask_rejects_all()
    test_unit_depth_pg0_shift_relative_error()
    test_voxel_cloud_uses_fixed_crop()
    print("\ntests/test_cloud_eval.py 全部通过")
