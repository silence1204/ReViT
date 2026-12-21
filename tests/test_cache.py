"""
tests/test_cache.py — 逐窗缓存体系单元测试

按计划 12/23 验收要求:
  - 同一 clip 的 W0/W1/W2 三个 window_id 互不冲突
  - 保存后加载返回相同位姿/分数
  - 输入时间戳/权重/预处理版本任一不符 → 返回 None (重新推理)
  - 无效分数写 null, 不用 0 代替
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infer.cache import (
    make_clip_id, make_window_id, save_window_cache, load_window_cache,
)


def _fake_window(seq, base, stride, offset, n=8):
    clip_id = make_clip_id(seq, base, stride)
    timestamps = [1e9 + (base + k * stride) * 0.05 for k in range(offset, offset + n)]
    wid = make_window_id(clip_id, offset, timestamps)
    T_wc = np.zeros((n, 4, 4))
    T_wc[:, 0, 0] = T_wc[:, 1, 1] = T_wc[:, 2, 2] = 1
    T_wc[:, :3, 3] = np.arange(n)[:, None] * 0.3
    K = np.tile(np.array([[1000, 0, 320], [0, 1000, 240], [0, 0, 1]]), (n, 1, 1))
    return clip_id, wid, T_wc, K, timestamps


def test_save_and_load_roundtrip():
    with tempfile.TemporaryDirectory() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        frame_idxs = list(range(1000, 1000 + 8 * 5, 5))
        save_window_cache(
            run_dir, clip_id, wid, frame_idxs, ts,
            [f"/img/{i}.png" for i in frame_idxs],
            T_wc, K,
            depth_conf_pf=[1.2] * 8, world_conf_pf=[1.3] * 8,
            scores={"depth_cv": 0.05, "dc_error": 0.08},
            infer_time=2.0,
        )
        hit = load_window_cache(run_dir, clip_id, wid)
        assert hit is not None
        np.testing.assert_allclose(hit["poses"]["T_wc"], T_wc)
        assert hit["scores"]["depth_cv"] == 0.05
        print("test_save_and_load_roundtrip 通过")


def test_three_windows_no_collision():
    """同一 clip 的 W0/W1/W2 三个 offset 互不冲突, 各自独立缓存。"""
    with tempfile.TemporaryDirectory() as run_dir:
        clip_id = make_clip_id("boreas-x", 1000, 5)
        for offset in (0, 2, 4):
            ts = [1e9 + (1000 + k * 5) * 0.05 for k in range(offset, offset + 8)]
            wid = make_window_id(clip_id, offset, ts)
            T_wc = np.zeros((8, 4, 4)); T_wc[:, 0, 0] = T_wc[:, 1, 1] = T_wc[:, 2, 2] = 1
            K = np.tile(np.eye(3) * 100, (8, 1, 1))
            save_window_cache(run_dir, clip_id, wid, list(range(8)), ts,
                              [f"/img/{offset}_{k}.png" for k in range(8)],
                              T_wc + offset, K, [1.0] * 8, [1.0] * 8,
                              {"offset": float(offset)}, 1.0)
        # 三个都能独立加载, 且分数互不混淆
        for offset in (0, 2, 4):
            ts = [1e9 + (1000 + k * 5) * 0.05 for k in range(offset, offset + 8)]
            wid = make_window_id(clip_id, offset, ts)
            hit = load_window_cache(run_dir, clip_id, wid)
            assert hit is not None
            assert hit["scores"]["offset"] == float(offset)
        print("test_three_windows_no_collision 通过")


def test_stale_timestamp_returns_none():
    """输入时间戳被改动 → 缓存视为失效 (防止错帧)。"""
    with tempfile.TemporaryDirectory() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        save_window_cache(run_dir, clip_id, wid, list(range(8)), ts,
                          ["/img/x.png"] * 8, T_wc, K,
                          [1.0] * 8, [1.0] * 8, {}, 1.0)
        # 同一 clip_id/window_id 但时间戳不同
        bad_ts = [t + 1.0 for t in ts]
        bad_wid = make_window_id(clip_id, 0, bad_ts)
        assert load_window_cache(run_dir, clip_id, bad_wid) is None
        print("test_stale_timestamp_returns_none 通过")


def test_invalid_score_is_null():
    """无效分数写 null, 不用 0 代替。"""
    with tempfile.TemporaryDirectory() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        save_window_cache(run_dir, clip_id, wid, list(range(8)), ts,
                          ["/img/x.png"] * 8, T_wc, K,
                          [1.0] * 8, [1.0] * 8,
                          {"depth_cv": float("nan"), "dc_error": 0.08}, 1.0)
        hit = load_window_cache(run_dir, clip_id, wid)
        assert hit["scores"]["depth_cv"] is None
        assert hit["scores"]["dc_error"] == 0.08
        print("test_invalid_score_is_null 通过")


def test_identity_and_array_shape_are_checked():
    """帧索引/路径不符或数组缺帧时，缓存不得命中。"""
    with tempfile.TemporaryDirectory() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        frame_idxs = list(range(1000, 1040, 5))
        paths = [f"/img/{i}.png" for i in frame_idxs]
        save_window_cache(run_dir, clip_id, wid, frame_idxs, ts, paths,
                          T_wc, K, [1.0] * 8, [1.0] * 8, {}, 1.0)
        bad = {"frame_idxs": frame_idxs.copy(), "timestamps": ts,
               "paths": paths.copy(), "offset": 0}
        bad["frame_idxs"][2] += 1
        assert load_window_cache(run_dir, clip_id, wid, expected=bad) is None
        bad["frame_idxs"] = frame_idxs.copy()
        bad["paths"][0] = "/img/other.png"
        assert load_window_cache(run_dir, clip_id, wid, expected=bad) is None

        from infer.cache import cache_files
        pose_path = cache_files(run_dir, clip_id, wid)["poses"]
        with open(pose_path, "wb") as f:
            np.savez_compressed(f, T_wc=T_wc, K=K,
                                depth_conf_pf=np.ones(7), world_conf_pf=np.ones(8))
        assert load_window_cache(run_dir, clip_id, wid) is None
        print("test_identity_and_array_shape_are_checked 通过")


if __name__ == "__main__":
    test_save_and_load_roundtrip()
    test_three_windows_no_collision()
    test_stale_timestamp_returns_none()
    test_invalid_score_is_null()
    test_identity_and_array_shape_are_checked()
    print("\ntests/test_cache.py 全部通过")
