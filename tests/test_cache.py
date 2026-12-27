"""
tests/test_cache.py — 逐窗缓存体系单元测试

覆盖:
  - 同一 clip 的 W0/W1/W2 三个 window_id 互不冲突
  - 保存后加载返回相同位姿/分数
  - 输入时间戳/权重/预处理/模型/信号版本任一不符 → 返回 None
  - 无效分数写 null, 不用 0 代替
  - 写盘中断(缺完成标记)与数据被篡改 → 不得命中
  - 旧缓存默认拒绝, 显式 allow_legacy / migrate 后才可用
"""
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infer.cache import (
    PREPROCESS_VERSION, MODEL_CACHE_VERSION, SIGNAL_VERSION,
    cache_files, make_clip_id, make_window_id, save_window_cache, load_window_cache,
    migrate_legacy_cache,
)

REQUIRED = {
    "mean_valid_ratio": 0.5,
    "min_valid_ratio": 0.4,
    "mean_depth_consistency_error": 0.1,
    "mean_valid_depth_ratio": 0.8,
}


@contextmanager
def _cache_dir():
    """Use a synthetic model identity like the other cache-only tests."""
    with tempfile.TemporaryDirectory() as folder, patch("infer.cache.weights_summary", return_value="test-weights"):
        yield folder


def _scores(**extra):
    scores = dict(REQUIRED)
    scores.update(extra)
    return scores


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
    with _cache_dir() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        frame_idxs = list(range(1000, 1000 + 8 * 5, 5))
        save_window_cache(
            run_dir, clip_id, wid, frame_idxs, ts,
            [f"/img/{i}.png" for i in frame_idxs],
            T_wc, K,
            depth_conf_pf=[1.2] * 8, world_conf_pf=[1.3] * 8,
            scores=_scores(depth_cv=0.05, dc_error=0.08),
            infer_time=2.0,
        )
        hit = load_window_cache(run_dir, clip_id, wid)
        assert hit is not None and hit["legacy"] is False
        with hit["poses"] as poses:
            np.testing.assert_allclose(poses["T_wc"], T_wc)
            assert hit["scores"]["depth_cv"] == 0.05
        print("test_save_and_load_roundtrip 通过")


def test_three_windows_no_collision():
    """同一 clip 的 W0/W1/W2 三个 offset 互不冲突, 各自独立缓存。"""
    with _cache_dir() as run_dir:
        clip_id = make_clip_id("boreas-x", 1000, 5)
        for offset in (0, 2, 4):
            ts = [1e9 + (1000 + k * 5) * 0.05 for k in range(offset, offset + 8)]
            wid = make_window_id(clip_id, offset, ts)
            T_wc = np.zeros((8, 4, 4)); T_wc[:, 0, 0] = T_wc[:, 1, 1] = T_wc[:, 2, 2] = 1
            K = np.tile(np.eye(3) * 100, (8, 1, 1))
            save_window_cache(run_dir, clip_id, wid, list(range(8)), ts,
                              [f"/img/{offset}_{k}.png" for k in range(8)],
                              T_wc + offset, K, [1.0] * 8, [1.0] * 8,
                              _scores(offset=float(offset)), 1.0)
        for offset in (0, 2, 4):
            ts = [1e9 + (1000 + k * 5) * 0.05 for k in range(offset, offset + 8)]
            wid = make_window_id(clip_id, offset, ts)
            hit = load_window_cache(run_dir, clip_id, wid)
            assert hit is not None
            with hit["poses"]:
                assert hit["scores"]["offset"] == float(offset)
        print("test_three_windows_no_collision 通过")


def test_stale_timestamp_returns_none():
    """输入时间戳被改动 → 缓存视为失效 (防止错帧)。"""
    with _cache_dir() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        save_window_cache(run_dir, clip_id, wid, list(range(8)), ts,
                          ["/img/x.png"] * 8, T_wc, K,
                          [1.0] * 8, [1.0] * 8, _scores(), 1.0)
        bad_ts = [t + 1.0 for t in ts]
        bad_wid = make_window_id(clip_id, 0, bad_ts)
        assert load_window_cache(run_dir, clip_id, bad_wid) is None
        print("test_stale_timestamp_returns_none 通过")


def test_invalid_score_is_null():
    """无效分数写 null, 不用 0 代替。"""
    with _cache_dir() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        save_window_cache(run_dir, clip_id, wid, list(range(8)), ts,
                          ["/img/x.png"] * 8, T_wc, K,
                          [1.0] * 8, [1.0] * 8,
                          _scores(depth_cv=float("nan"), dc_error=0.08), 1.0)
        hit = load_window_cache(run_dir, clip_id, wid)
        with hit["poses"]:
            assert hit["scores"]["depth_cv"] is None
            assert hit["scores"]["dc_error"] == 0.08
        print("test_invalid_score_is_null 通过")


def test_identity_and_array_shape_are_checked():
    """帧索引/路径不符或数组缺帧时，缓存不得命中。"""
    with _cache_dir() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        frame_idxs = list(range(1000, 1040, 5))
        paths = [f"/img/{i}.png" for i in frame_idxs]
        save_window_cache(run_dir, clip_id, wid, frame_idxs, ts, paths,
                          T_wc, K, [1.0] * 8, [1.0] * 8, _scores(), 1.0)
        bad = {"frame_idxs": frame_idxs.copy(), "timestamps": ts,
               "paths": paths.copy(), "offset": 0}
        bad["frame_idxs"][2] += 1
        assert load_window_cache(run_dir, clip_id, wid, expected=bad) is None
        bad["frame_idxs"] = frame_idxs.copy()
        bad["paths"][0] = "/img/other.png"
        assert load_window_cache(run_dir, clip_id, wid, expected=bad) is None

        pose_path = cache_files(run_dir, clip_id, wid)["poses"]
        with open(pose_path, "wb") as f:
            np.savez_compressed(f, T_wc=T_wc, K=K,
                                depth_conf_pf=np.ones(7), world_conf_pf=np.ones(8))
        assert load_window_cache(run_dir, clip_id, wid) is None
        print("test_identity_and_array_shape_are_checked 通过")


def test_interrupted_write_is_miss():
    """完成标记缺失(模拟中断)时不得命中, 避免新旧文件混用。"""
    with _cache_dir() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        save_window_cache(run_dir, clip_id, wid, list(range(8)), ts,
                          ["/img/x.png"] * 8, T_wc, K,
                          [1.0] * 8, [1.0] * 8, _scores(), 1.0)
        assert load_window_cache(run_dir, clip_id, wid) is not None

        files = cache_files(run_dir, clip_id, wid)
        os.remove(files["meta"])
        assert load_window_cache(run_dir, clip_id, wid, allow_legacy=True) is None
        print("test_interrupted_write_is_miss 通过")


def test_tampered_data_is_miss():
    """数据体被改写后摘要不符 → 不得命中。"""
    with _cache_dir() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        save_window_cache(run_dir, clip_id, wid, list(range(8)), ts,
                          ["/img/x.png"] * 8, T_wc, K,
                          [1.0] * 8, [1.0] * 8, _scores(), 1.0)
        files = cache_files(run_dir, clip_id, wid)
        with open(files["poses"], "ab") as f:
            f.write(b"tampered")
        assert load_window_cache(run_dir, clip_id, wid) is None
        print("test_tampered_data_is_miss 通过")


def test_version_bump_invalidates():
    """模型/信号/预处理版本变化都不得复用旧缓存。"""
    with _cache_dir() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        save_window_cache(run_dir, clip_id, wid, list(range(8)), ts,
                          ["/img/x.png"] * 8, T_wc, K,
                          [1.0] * 8, [1.0] * 8, _scores(), 1.0)
        files = cache_files(run_dir, clip_id, wid)
        for field, value in (("model_version", MODEL_CACHE_VERSION + "-x"),
                             ("signal_version", SIGNAL_VERSION + "-x")):
            meta = json.load(open(files["meta"]))
            original = meta["commit"][field]
            meta["commit"][field] = value
            json.dump(meta, open(files["meta"], "w"))
            assert load_window_cache(run_dir, clip_id, wid) is None
            meta["commit"][field] = original
            json.dump(meta, open(files["meta"], "w"))
            assert load_window_cache(run_dir, clip_id, wid) is not None

        meta = json.load(open(files["meta"]))
        meta["preprocess_version"] = PREPROCESS_VERSION + "-x"
        json.dump(meta, open(files["meta"], "w"))
        assert load_window_cache(run_dir, clip_id, wid) is None
        print("test_version_bump_invalidates 通过")


def test_legacy_cache_requires_opt_in_and_migrates():
    """无 commit 块的旧缓存默认拒绝, 显式允许后可迁移为带摘要格式。"""
    with _cache_dir() as run_dir:
        clip_id, wid, T_wc, K, ts = _fake_window("boreas-x", 1000, 5, 0)
        save_window_cache(run_dir, clip_id, wid, list(range(8)), ts,
                          ["/img/x.png"] * 8, T_wc, K,
                          [1.0] * 8, [1.0] * 8, _scores(), 1.0)
        files = cache_files(run_dir, clip_id, wid)
        meta = json.load(open(files["meta"]))
        meta.pop("commit")
        json.dump(meta, open(files["meta"], "w"))

        assert load_window_cache(run_dir, clip_id, wid) is None
        assert load_window_cache(run_dir, clip_id, wid, allow_legacy=True) is not None

        migrated = migrate_legacy_cache(run_dir, clip_id, wid)
        assert migrated is not None
        assert migrated["commit"]["migrated_from"] == "legacy-no-commit"
        assert load_window_cache(run_dir, clip_id, wid) is not None
        print("test_legacy_cache_requires_opt_in_and_migrates 通过")


if __name__ == "__main__":
    test_save_and_load_roundtrip()
    test_three_windows_no_collision()
    test_stale_timestamp_returns_none()
    test_invalid_score_is_null()
    test_identity_and_array_shape_are_checked()
    test_interrupted_write_is_miss()
    test_tampered_data_is_miss()
    test_version_bump_invalidates()
    test_legacy_cache_requires_opt_in_and_migrates()
    print("\ntests/test_cache.py 全部通过")
