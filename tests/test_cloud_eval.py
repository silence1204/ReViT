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


def _single_frame():
    depth = np.ones((32, 32), dtype=np.float64)
    K = np.array([[30.0, 0.0, 15.5], [0.0, 30.0, 15.5], [0.0, 0.0, 1.0]])
    v, u = np.nonzero(depth > 0)
    z = depth[v, u]
    cam = np.stack(((u - K[0, 2]) * z / K[0, 0],
                    (v - K[1, 2]) * z / K[1, 1], z), axis=1)
    return {"depth": depth, "K": K, "cam": cam,
            "colors": np.ones((len(z), 3)), "source_valid_n": len(z)}


def test_source_priority_and_depth_scaling():
    windows = {offset: _window(offset, value)
               for offset, value in ((0, 2.0), (2, 3.0), (4, 4.0))}
    frames, offsets = w7.make_frames(windows, list(range(12)), {0: 2.0, 2: 1.0, 4: 0.5}, 1.0)
    assert offsets == [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4]
    assert np.all(frames[0]["depth"] == 4.0)
    assert np.all(frames[2]["depth"] == 3.0)
    assert np.all(frames[10]["depth"] == 4.0 * 0.5)
    print("test_source_priority_and_depth_scaling 通过")


def test_common_pixel_depth_consistency():
    frames = [_single_frame(), _single_frame()]
    trajectories = {method: np.tile(np.eye(4), (2, 1, 1)) for method in w7.METHODS}
    trajectories["PG0"][0, 2, 3] = 0.1
    row = w7.direction_metrics(frames, 0, 1, trajectories)
    assert row["common_valid_px"] == 900
    assert row["common_valid_ratio"] == 900 / 1024
    assert row["B0_depth_rel_error"] < 1e-12
    assert row["B2_depth_rel_error"] < 1e-12
    assert abs(row["PG0_depth_rel_error"] - 0.1 / 1.1) < 1e-12
    assert row["PG0_coverage"] == 1.0
    print("test_common_pixel_depth_consistency 通过")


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
    test_common_pixel_depth_consistency()
    test_voxel_cloud_uses_fixed_crop()
    print("\ntests/test_cloud_eval.py 全部通过")
