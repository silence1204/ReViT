"""
tests/test_bgroup_integrity.py — df3e244 复核 P0 回归

覆盖:
  - 重复结果立即报错, 身份字段冲突立即报错
  - 不完整片段不进入主表, 但保留在覆盖率分母与诊断表
  - 完全未推理的片段仍计入分母
  - 标签以缓存位姿 + GT 重算为准, 不采信结果文件中的错误值
  - 预期共享帧对数量: 三窗 24, 双窗 21
  - 试跑先筛 ready 再截断, 空清单明确报错
"""
import json
import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import infer.cache as cache
import scripts.w2_bgroup_manifest as w2
import scripts.w3_bgroup_pair_observations as w3
import scripts.w1_multi_seq_eval as w1
from infer.cache import make_clip_id, make_window_id

REQUIRED_SCORES = {
    "mean_valid_ratio": 0.5,
    "min_valid_ratio": 0.4,
    "mean_depth_consistency_error": 0.1,
    "mean_valid_depth_ratio": 0.8,
}


def _gt(n=1200):
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 3] = np.arange(n) * 0.1
    return T


GT = _gt()


def _timestamps(idxs):
    return [int(i) * 100000 for i in idxs]


def _window(seq, group, stride, base, offset, offsets=None):
    start = base + offset * stride
    frame_idxs = [start + k * stride for k in range(8)]
    ts = _timestamps(frame_idxs)
    return {
        "seq": seq, "group": group, "stride": stride, "base_idx": base,
        "offset": offset, "protocol": "triple",
        "frame_idxs": frame_idxs, "timestamps": ts,
        "paths": [f"/img/{seq}_{i}.png" for i in frame_idxs],
        "ready": True,
    }


def _make_triple(seq="seq_t", group=0, stride=1, base=1000):
    return [_window(seq, group, stride, base, o) for o in (0, 2, 4)]


def _make_double(seq="seq_d", group=4, stride=5, base=200):
    return [_window(seq, group, stride, base, o) for o in (0, 1)]


def _save_cache(run_dir, mw, perturb=0.0):
    clip_id = make_clip_id(mw["seq"], mw["base_idx"], mw["stride"])
    wid = make_window_id(clip_id, mw["offset"], mw["timestamps"])
    T_wc = np.stack([GT[i] for i in mw["frame_idxs"]]).astype(np.float64)
    if perturb:
        T_wc[:, 0, 3] = T_wc[:, 0, 3] + perturb
    K = np.tile(np.eye(3), (8, 1, 1))
    cache.save_window_cache(
        run_dir, clip_id, wid, mw["frame_idxs"], mw["timestamps"], mw["paths"],
        T_wc, K, [1.0] * 8, [1.2] * 8, dict(REQUIRED_SCORES), 0.2,
    )


def _result(mw, ate=None, rpe_rot=1.0):
    clip_id = make_clip_id(mw["seq"], mw["base_idx"], mw["stride"])
    return {
        "seq": mw["seq"], "group": mw["group"], "stride": mw["stride"],
        "base_idx": mw["base_idx"], "offset": mw["offset"],
        "frame_idxs": mw["frame_idxs"], "timestamps": mw["timestamps"],
        "window_id": {"clip_id": list(clip_id), "offset": mw["offset"],
                      "timestamps": [float(t) for t in mw["timestamps"]]},
        "ate": ate, "rpe_rot_mean": rpe_rot, "rpe_trans_mean": 0.01,
        "rpe_dir_mean": 0.5,
    }


def test_same_group_different_base_is_distinct():
    with tempfile.TemporaryDirectory() as tmp:
        seq_dir = os.path.join(tmp, "seq", "applanix")
        os.makedirs(seq_dir)
        with open(os.path.join(seq_dir, "camera_poses.csv"), "w") as f:
            f.write("GPSTime\n" + "".join(f"{i}\n" for i in range(4000)))
        src = [{"seq": "seq", "group": 0, "stride": 20, "frame_idxs": [base]}
               for base in (1000, 2000)]
        with patch.object(w2, "_png_status", return_value=True):
            windows, clips = w2.expand_bgroup(src, seq_dir=tmp, offsets=(0, 2, 4),
                                              protocol="triple")
    assert len(windows) == 6 and len(clips) == 2
    assert [clip["base_idx"] for clip in clips] == [1000, 2000]
    print("test_same_group_different_base_is_distinct 通过")


def test_expected_shared_pairs():
    triple = [w["frame_idxs"] for w in _make_triple()]
    double = [w["frame_idxs"] for w in _make_double()]
    assert w3.expected_shared_pairs(triple) == 24
    assert w3.expected_shared_pairs(double) == 21
    print("test_expected_shared_pairs 通过")


def test_duplicate_result_rejected():
    manifest = _make_triple() + _make_double()
    plan, by_identity = w3.build_plan(manifest)
    assert len(plan) == 2
    results = [_result(manifest[0])] * 2
    try:
        w3.index_results(results, by_identity)
    except ValueError as exc:
        assert "重复" in str(exc)
    else:
        raise AssertionError("重复结果未被拒绝")
    print("test_duplicate_result_rejected 通过")


def test_identity_conflict_rejected():
    mw = _make_triple()[0]
    bad = _result(mw)
    bad["offset"] = 2
    try:
        w3.validate_result_identity(bad, mw, allow_legacy=False)
    except ValueError as exc:
        assert "冲突" in str(exc)
    else:
        raise AssertionError("身份冲突未被拒绝")

    legacy = _result(mw)
    for key in ("base_idx", "offset", "window_id"):
        legacy.pop(key)
    try:
        w3.validate_result_identity(legacy, mw, allow_legacy=False)
    except ValueError as exc:
        assert "allow-legacy-results" in str(exc)
    else:
        raise AssertionError("缺字段结果未被拒绝")
    assert w3.validate_result_identity(legacy, mw, allow_legacy=True) == "legacy"
    print("test_identity_conflict_rejected 通过")


def _run_main(tmp, manifest, results):
    manifest_path = os.path.join(tmp, "manifest.json")
    results_path = os.path.join(tmp, "results.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)
    with open(results_path, "w") as f:
        json.dump(results, f)
    argv = ["w3", "--manifest", manifest_path, "--results", results_path,
            "--out-dir", tmp, "--cache-dir", tmp]
    with patch.object(sys, "argv", argv), patch.object(w3, "load_gt", lambda s, c: GT):
        w3.main()
    with open(os.path.join(tmp, "coverage.json")) as f:
        coverage = json.load(f)
    with open(os.path.join(tmp, "clip_summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(tmp, "clip_diagnostics.json")) as f:
        diagnostics = json.load(f)
    return coverage, summary, diagnostics


def test_incomplete_clip_excluded_and_counted():
    triple = _make_triple()
    double = _make_double()
    with tempfile.TemporaryDirectory() as tmp, \
         patch.object(cache, "weights_summary", return_value="w"):
        for mw in triple + double:
            _save_cache(tmp, mw)
        # 三窗片段只给出 offset 0 和 4, 缺参考窗 2
        results = [_result(triple[0]), _result(triple[2])] + \
                  [_result(mw) for mw in double]
        coverage, summary, diagnostics = _run_main(tmp, triple + double, results)

    assert coverage["planned_clips"] == 2
    assert coverage["complete_clips"] == 1
    assert coverage["incomplete_clips"] == 1
    assert len(summary) == 1 and summary[0]["protocol"] == "double"
    assert len(diagnostics) == 1
    diag = diagnostics[0]
    assert diag["reason"] == "missing_windows"
    assert diag["inferred_offsets"] == [0, 4]
    assert diag["missing_offsets"] == [2]
    assert diag["in_coverage_denominator"] is True
    print("test_incomplete_clip_excluded_and_counted 通过")


def test_never_inferred_clip_stays_in_denominator():
    triple = _make_triple()
    double = _make_double()
    with tempfile.TemporaryDirectory() as tmp, \
         patch.object(cache, "weights_summary", return_value="w"):
        for mw in triple + double:
            _save_cache(tmp, mw)
        results = [_result(mw) for mw in double]
        coverage, summary, diagnostics = _run_main(tmp, triple + double, results)

    assert coverage["planned_clips"] == 2
    assert coverage["never_inferred_clips"] == 1
    assert coverage["complete_clips"] == 1
    assert len(diagnostics) == 1
    assert diagnostics[0]["seq"] == "seq_t"
    assert diagnostics[0]["inferred_offsets"] == []
    print("test_never_inferred_clip_stays_in_denominator 通过")


def test_labels_recomputed_not_trusted():
    triple = _make_triple()
    with tempfile.TemporaryDirectory() as tmp, \
         patch.object(cache, "weights_summary", return_value="w"):
        for mw in triple:
            _save_cache(tmp, mw)
        # 结果文件把 ATE 谎报为 111, 但缓存位姿与 GT 一致
        results = [_result(mw, ate=111.0) for mw in triple]
        coverage, summary, _ = _run_main(tmp, triple, results)

        assert coverage["label_mismatch_windows"] == 3
        assert summary[0]["label_sources"] == ["recomputed"]
        assert summary[0]["avg_ate"] is not None and summary[0]["avg_ate"] < 1e-6
        with open(os.path.join(tmp, "label_mismatches.json")) as f:
            mismatches = json.load(f)
        assert all("ate" in m["fields"] for m in mismatches)
    print("test_labels_recomputed_not_trusted 通过")


def test_complete_triple_pair_count():
    triple = _make_triple()
    with tempfile.TemporaryDirectory() as tmp, \
         patch.object(cache, "weights_summary", return_value="w"):
        for mw in triple:
            _save_cache(tmp, mw)
        _, summary, _ = _run_main(tmp, triple, [_result(mw) for mw in triple])

    clip = summary[0]
    assert clip["protocol"] == "triple"
    assert clip["ref_offset"] == 2
    assert clip["n_windows"] == 3
    assert clip["n_shared_pairs"] == 24 == clip["expected_shared_pairs"]
    assert clip["pairs_complete"] is True
    assert clip["optimizable"] is True
    assert clip["n_ate"] == 3
    print("test_complete_triple_pair_count 通过")


def test_finite_or_none_handles_none():
    assert w1._finite_or_none(None) is None
    assert w1._finite_or_none(float("nan")) is None
    assert w1._finite_or_none("abc") is None
    assert w1._finite_or_none(1.5) == 1.5
    print("test_finite_or_none_handles_none 通过")


def test_ready_filtered_before_truncation_and_empty_guard():
    ok = {"seq": "s", "group": 0, "stride": 1, "frame_idxs": [0],
          "paths": [__file__], "ready": True}
    missing = dict(ok, ready=False)
    assert len(w1._select_ready([missing, ok, ok], max_windows=1)) == 1
    assert w1._select_ready([missing], max_windows=5) == []
    print("test_ready_filtered_before_truncation_and_empty_guard 通过")


def test_recomputed_labels_match_w1():
    """w1 写入的标签与 w3 重算必须逐窗一致, 不应产生虚假不一致告警。"""
    triple = _make_triple()
    with tempfile.TemporaryDirectory() as tmp, \
         patch.object(cache, "weights_summary", return_value="w"):
        img_dir = os.path.join(tmp, "img")
        os.makedirs(img_dir)
        for mw in triple:
            mw["paths"] = []
            for idx in mw["frame_idxs"]:
                path = os.path.join(img_dir, f"{mw['offset']}_{idx}.png")
                open(path, "wb").close()
                mw["paths"].append(path)
            _save_cache(tmp, mw)
        results = [w1.eval_window(mw, lambda: None, GT, run_dir=tmp) for mw in triple]
        assert all(r is not None and r["from_cache"] for r in results)
        coverage, summary, _ = _run_main(tmp, triple, results)

    assert coverage["label_mismatch_windows"] == 0
    assert summary[0]["label_sources"] == ["recomputed"]
    for r in results:
        assert abs(summary[0]["avg_ate"] - r["ate"]) < 1e-9
        assert abs(summary[0]["avg_rpe_trans"] - r["rpe_trans_mean"]) < 1e-9
    print("test_recomputed_labels_match_w1 通过")


if __name__ == "__main__":
    test_same_group_different_base_is_distinct()
    test_expected_shared_pairs()
    test_duplicate_result_rejected()
    test_identity_conflict_rejected()
    test_incomplete_clip_excluded_and_counted()
    test_never_inferred_clip_stays_in_denominator()
    test_labels_recomputed_not_trusted()
    test_complete_triple_pair_count()
    test_recomputed_labels_match_w1()
    test_finite_or_none_handles_none()
    test_ready_filtered_before_truncation_and_empty_guard()
    print("\ntests/test_bgroup_integrity.py 全部通过")
