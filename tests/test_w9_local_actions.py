"""W9 动作清单、锚定尺度与首尾边映射的合成回归测试。"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.w9_action_manifest import ACTION_SPECS
from scripts.w9_local_actions import (
    ACTIONS, anchor_scale, build_b2_edges, build_chain, replace_action_edges,
)


def trajectory(frame_idxs, scale=1.0):
    out = np.repeat(np.eye(4, dtype=np.float64)[None], len(frame_idxs), axis=0)
    out[:, 0, 3] = scale * np.asarray(frame_idxs, dtype=np.float64)
    return out


def original_windows(base=1000, stride=20, source_scale=1.0):
    windows = {}
    for offset in (0, 2, 4):
        frames = [base + offset * stride + k * stride for k in range(8)]
        scale = source_scale if offset in (0, 4) else 1.0
        windows[offset] = {"frame_idxs": frames, "T_wc": trajectory(frames, scale)}
    return windows


def assert_original_chain(edges, base=1000, stride=20):
    actual = build_chain(edges)
    expected = trajectory([base + stride * k for k in range(12)])
    expected[:, 0, 3] -= base  # 拼接轨迹首节点固定为单位位姿
    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_scaled_action_recovers_half_and_original_chain():
    base, stride = 1000, 20
    windows = original_windows(base, stride)
    edges_a, _ = build_b2_edges(windows, base, stride)
    assert_original_chain(edges_a, base, stride)
    for action in ("H", "T"):
        spec = ACTION_SPECS[action]
        frames = [base + rel for rel in spec["rel_idxs"]]
        T_action = trajectory(frames, scale=2.0)
        scale, ratios = anchor_scale(
            T_action, frames, windows[2]["T_wc"], windows[2]["frame_idxs"],
            base, stride, spec["anchor_edges"])
        assert abs(scale - 0.5) < 1e-12, (action, scale)
        np.testing.assert_allclose(ratios, [0.5, 0.5, 0.5], atol=1e-12)
        edges = replace_action_edges(edges_a, T_action, frames, base, stride, action, scale)
        assert_original_chain(edges, base, stride)
        for edge in range(11):
            if edge not in spec["replace_edges"]:
                np.testing.assert_allclose(edges[edge], edges_a[edge], atol=1e-12)
    print("test_scaled_action_recovers_half_and_original_chain 通过")


def test_rescale_controls_preserve_rotation_and_other_edges():
    base, stride = 1000, 20
    windows = original_windows(base, stride, source_scale=2.0)
    edges_a, _ = build_b2_edges(windows, base, stride)
    assert_original_chain(edges_a, base, stride)
    for side in ("H", "T"):
        spec = ACTION_SPECS[side]
        source = spec["source_offset"]
        scale, _ = anchor_scale(
            windows[source]["T_wc"], windows[source]["frame_idxs"],
            windows[2]["T_wc"], windows[2]["frame_idxs"],
            base, stride, spec["anchor_edges"])
        assert abs(scale - 0.5) < 1e-12
        edges = replace_action_edges(
            edges_a, windows[source]["T_wc"], windows[source]["frame_idxs"],
            base, stride, side, scale, rescale_only=True)
        assert_original_chain(edges, base, stride)
        for edge in spec["replace_edges"]:
            np.testing.assert_allclose(edges[edge][:3, :3], edges_a[edge][:3, :3], atol=1e-12)
    print("test_rescale_controls_preserve_rotation_and_other_edges 通过")


def test_committed_manifest_protocol():
    path = ROOT / "ReViT_W9_dev15_actions.json"
    rows = json.loads(path.read_text())
    assert len(rows) == 30
    assert sum(r["stage"] == "pilot" for r in rows) == 6
    assert len({p for r in rows for p, rel in zip(r["paths_rel"], ACTION_SPECS[r["action"]]["rel_idxs"])
                if rel % 20}) == 60
    assert set(ACTIONS) == {"A", "H", "T", "S-H", "S-T"}
    for row in rows:
        assert len(row["frame_idxs"]) == len(row["timestamps"]) == len(row["paths_rel"]) == 8
        assert all(type(ts) is int for ts in row["timestamps"])
        assert all(not os.path.isabs(p) for p in row["paths_rel"])
        for ts, rel_path in zip(row["timestamps"], row["paths_rel"]):
            assert Path(rel_path).name == f"{ts}.png"
    print("test_committed_manifest_protocol 通过")


if __name__ == "__main__":
    test_scaled_action_recovers_half_and_original_chain()
    test_rescale_controls_preserve_rotation_and_other_edges()
    test_committed_manifest_protocol()
    print("\ntests/test_w9_local_actions.py 全部通过")
