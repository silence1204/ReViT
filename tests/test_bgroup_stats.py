"""B 组片段统计回归：共同有效掩码、顺序无关与非有限值序列化。"""
import importlib.util
import json
import math
import os
import random
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = importlib.util.spec_from_file_location(
    "w3_bgroup_pair_observations",
    os.path.join(ROOT, "scripts", "w3_bgroup_pair_observations.py"),
)
w3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(w3)


def test_pairwise_complete_and_order_independent():
    rows = [
        {"id": "a", "mean_rot_consistency": 0.1, "avg_rpe_rot": 1.0},
        {"id": "b", "mean_rot_consistency": 0.2, "avg_rpe_rot": 2.0},
        {"id": "c", "mean_rot_consistency": 0.3, "avg_rpe_rot": 3.0},
        {"id": "missing_x", "mean_rot_consistency": None, "avg_rpe_rot": 100.0},
        {"id": "missing_y", "mean_rot_consistency": 0.9, "avg_rpe_rot": float("nan")},
        {"id": "d", "mean_rot_consistency": 0.4, "avg_rpe_rot": 4.0},
    ]
    original = w3.paired_spearman(rows, "mean_rot_consistency", "avg_rpe_rot")
    assert original["n"] == 4
    assert math.isclose(original["spearman"], 1.0)

    shuffled = rows.copy()
    random.Random(7).shuffle(shuffled)
    assert w3.paired_spearman(shuffled, "mean_rot_consistency", "avg_rpe_rot") == original
    print("test_pairwise_complete_and_order_independent 通过")


def test_by_stride_and_unavailable_stride():
    rows = []
    for stride in (1, 5, 20):
        for i in range(3):
            rows.append({
                "stride": stride,
                "mean_rot_consistency": None if stride == 20 else i + 1,
                "avg_rpe_rot": i + 1,
                "avg_ate": 3 - i,
            })
    stats = w3.build_paired_stats(rows)
    assert stats["n_clips"] == 9
    assert stats["n_comparable"] == 6
    assert stats["by_stride"]["20"]["rot_vs_rpe"] == {"n": 0, "spearman": None}
    assert math.isclose(stats["by_stride"]["1"]["rot_vs_rpe"]["spearman"], 1.0)
    assert math.isclose(stats["by_stride"]["1"]["rot_vs_ate"]["spearman"], -1.0)
    print("test_by_stride_and_unavailable_stride 通过")


def test_json_writes_null_for_nonfinite():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "summary.json")
        w3._write_json(path, [{"x": float("nan"), "y": float("inf"), "z": 1.0}])
        text = open(path).read()
        assert "NaN" not in text and "Infinity" not in text
        data = json.loads(text)
        assert data == [{"x": None, "y": None, "z": 1.0}]
    print("test_json_writes_null_for_nonfinite 通过")


if __name__ == "__main__":
    test_pairwise_complete_and_order_independent()
    test_by_stride_and_unavailable_stride()
    test_json_writes_null_for_nonfinite()
    print("\ntests/test_bgroup_stats.py 全部通过")
