"""断点恢复回归：1/45/75 个已完成窗口均重建 75 个唯一结果。"""
import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import infer.cache as cache
import scripts.w1_multi_seq_eval as w1


class FakeRunner:
    def __init__(self):
        self.calls = 0

    def predict(self, paths):
        self.calls += 1
        T_cw = np.zeros((8, 3, 4), dtype=np.float64)
        T_cw[:, 0, 0] = T_cw[:, 1, 1] = T_cw[:, 2, 2] = 1.0
        T_cw[:, 0, 3] = np.arange(8) * 0.01 + self.calls * 0.001
        return {
            "T_cw": T_cw,
            "depth_conf": np.full((8, 2, 2), 1.0 + self.calls * 0.01),
            "world_conf": np.full((8, 2, 2), 1.5 + self.calls * 0.01),
        }


def _manifest(tmp):
    paths = []
    for k in range(8):
        path = os.path.join(tmp, f"image_{k}.png")
        open(path, "wb").close()
        paths.append(path)
    windows = []
    for seq_i, seq in enumerate(("seq_a", "seq_b", "seq_c")):
        for group_i, group in enumerate((0, 4, 8, 12, 16)):
            base = 10 + group_i * 100
            for stride in (1, 5, 20):
                offsets = (0, 1) if stride in (1, 5) else (0,)
                for offset in offsets:
                    start = base + offset * stride
                    frame_idxs = [start + k * stride for k in range(8)]
                    timestamps = [1000000 * (seq_i + 1) + f * 100 for f in frame_idxs]
                    windows.append({
                        "seq": seq, "group": group, "stride": stride,
                        "offset": offset, "frame_idxs": frame_idxs,
                        "timestamps": timestamps, "paths": paths,
                    })
    assert len(windows) == 75
    return windows


def _gt(seq):
    T = np.tile(np.eye(4), (600, 1, 1))
    T[:, 0, 3] = np.arange(600) * 0.01
    return T


def _save_fake_cache(run_dir, w):
    cid, wid = w1.build_window_keys(w)
    T = np.tile(np.eye(4), (8, 1, 1))
    T[:, 0, 3] = np.arange(8) * 0.01
    K = np.tile(np.eye(3), (8, 1, 1))
    cache.save_window_cache(
        run_dir, cid, wid, w["frame_idxs"], w["timestamps"], w["paths"],
        T, K, [1.0] * 8, [1.5] * 8,
        {"mean_valid_ratio": 0.5, "min_valid_ratio": 0.4,
         "mean_depth_consistency_error": 0.1, "mean_valid_depth_ratio": 0.8},
        0.1,
    )


def _run_scenario(windows, completed):
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = os.path.join(tmp, "run")
        os.makedirs(run_dir)
        for w in windows[:completed]:
            _save_fake_cache(run_dir, w)
        runner = FakeRunner()
        with patch.object(w1, "window_consistency",
                          return_value={"mean_valid_ratio": 0.5, "min_valid_ratio": 0.4}), \
             patch.object(w1, "window_depth_consistency",
                          return_value={"mean_depth_consistency_error": 0.1,
                                        "mean_valid_depth_ratio": 0.8}):
            results, hits, _ = w1.run_windows(windows, runner, _gt, run_dir)
        assert len(results) == 75, (completed, len(results))
        identities = {(r["seq"], r["stride"], tuple(r["frame_idxs"])) for r in results}
        assert len(identities) == 75
        assert hits == completed, (completed, hits)
        assert runner.calls == 75 - completed, (completed, runner.calls)
        assert all(len(r["timestamps"]) == 8 and "window_id" in r for r in results)
    print(f"恢复场景 completed={completed}: 75/75, 新推理={runner.calls}")


def test_resume_scenarios():
    with tempfile.TemporaryDirectory() as tmp, \
         patch.object(cache, "weights_summary", return_value="test-weights"):
        windows = _manifest(tmp)
        for completed in (1, 45, 75):
            _run_scenario(windows, completed)


def test_bad_timestamp_reinfers():
    with tempfile.TemporaryDirectory() as tmp, \
         patch.object(cache, "weights_summary", return_value="test-weights"):
        w = _manifest(tmp)[0]
        _save_fake_cache(tmp, w)
        w["timestamps"][0] += 1
        runner = FakeRunner()
        with patch.object(w1, "window_consistency",
                          return_value={"mean_valid_ratio": 0.5, "min_valid_ratio": 0.4}), \
             patch.object(w1, "window_depth_consistency",
                          return_value={"mean_depth_consistency_error": 0.1,
                                        "mean_valid_depth_ratio": 0.8}):
            results, hits, _ = w1.run_windows([w], runner, _gt, tmp)
        assert len(results) == 1 and hits == 0 and runner.calls == 1
        assert results[0]["from_cache"] is False
    print("test_bad_timestamp_reinfers 通过")


if __name__ == "__main__":
    test_resume_scenarios()
    test_bad_timestamp_reinfers()
    print("\ntests/test_bgroup_resume.py 全部通过")
