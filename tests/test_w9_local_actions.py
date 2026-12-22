"""W9 动作清单、锚定尺度与首尾边映射的合成回归测试。"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.w9_action_manifest import ACTION_SPECS
from scripts.w9_evaluate import assign_batch_ids, ht_training_labels
from scripts.w9_local_actions import (
    ACTIONS, anchor_scale, build_b2_edges, build_chain, load_actions, replace_action_edges,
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


def test_training_labels_exclude_free_rescale_controls():
    labels = ht_training_labels({"H": -1.0, "T": -2.0, "S-H": 3.0, "S-T": 2.0})
    assert labels == {"best_ht": "H", "gain_best_ht": -1.0, "best_ht_or_A": "A"}
    labels = ht_training_labels({"H": 1.0, "T": 1.0, "S-H": 3.0, "S-T": 2.0})
    assert labels == {"best_ht": "H", "gain_best_ht": 1.0, "best_ht_or_A": "H"}
    labels = ht_training_labels({"H": -1.0, "T": 2.0, "S-H": 3.0, "S-T": 4.0})
    assert labels == {"best_ht": "T", "gain_best_ht": 2.0, "best_ht_or_A": "T"}
    print("test_training_labels_exclude_free_rescale_controls 通过")


def test_batch_ids_follow_time_order():
    keys = [("seq", 0, 20, base) for base in (900, 0, 300, 1200, 600,
                                              1800, 2100, 2400, 2700, 1500)]
    batch_ids = assign_batch_ids(keys)
    assert [batch_ids[("seq", 0, 20, base)] for base in range(0, 2701, 300)] == [0] * 5 + [1] * 5
    print("test_batch_ids_follow_time_order 通过")


def test_committed_training_labels():
    path = ROOT / "report/w9_local_actions_review/gains.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 15
    assert all(row["best_ht"] in ("H", "T") for row in rows)
    assert all(row["best_ht_or_A"] in ("A", "H", "T") for row in rows)
    assert sum(row["best_ht_or_A"] == "A" for row in rows) == 5
    assert {row["batch_id"] for row in rows} == {"0"}
    for row in rows:
        best = "H" if float(row["gain_H"]) >= float(row["gain_T"]) else "T"
        assert row["best_ht"] == best
        assert float(row["gain_best_ht"]) == float(row[f"gain_{best}"])
    print("test_committed_training_labels 通过")


def test_committed_expansion_preregistration():
    root = ROOT / "report/w11_frozen30"
    clips = json.loads((root / "clips.json").read_text())
    source = json.loads((root / "source_windows.json").read_text())
    actions = load_actions(str(root / "actions.json"), "all")
    availability = json.loads((root / "availability.json").read_text())
    assert len(clips) == len(source) == 30 and len(actions) == 60
    assert availability["total_windows"] == 150
    assert availability["policy_extra_windows"] == 18
    assert {row["batch_id"] for row in clips} == {1, 2}
    assert {row["batch_id"] for row in actions} == {1, 2}
    assert all(row["seq"].startswith("boreas-2020-") for row in clips)
    for seq in {row["seq"] for row in clips}:
        items = sorted((row for row in clips if row["seq"] == seq),
                       key=lambda row: row["base_idx"])
        assert [row["base_idx"] for row in items] == [6500 + 300 * i for i in range(10)]
        for batch_id in (1, 2):
            assert sum(row["batch_id"] == batch_id for row in items) == 5
        for previous, current in zip(items, items[1:]):
            assert current["base_idx"] > previous["base_idx"] + 220
    print("test_committed_expansion_preregistration 通过")


def test_committed_expansion_results():
    root = ROOT / "report/w11_frozen30_results"
    with (root / "actions.csv").open(newline="") as f:
        actions = list(csv.DictReader(f))
    with (root / "gains.csv").open(newline="") as f:
        gains = list(csv.DictReader(f))
    summary = json.loads((root / "evaluation_summary.json").read_text())
    assert len(actions) == 150 and len(gains) == 30
    assert all(row["status"] == "ok" for row in actions)
    assert {row["batch_id"] for row in gains} == {"1", "2"}
    assert summary["n_batches"] == 6
    assert summary["training_label_counts"]["best_ht_or_A"] == {"A": 10, "H": 4, "T": 16}
    assert summary["inference_run"]["newly_inferred"] == 60
    print("test_committed_expansion_results 通过")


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
    test_training_labels_exclude_free_rescale_controls()
    test_batch_ids_follow_time_order()
    test_committed_training_labels()
    test_committed_expansion_preregistration()
    test_committed_expansion_results()
    test_committed_manifest_protocol()
    print("\ntests/test_w9_local_actions.py 全部通过")
