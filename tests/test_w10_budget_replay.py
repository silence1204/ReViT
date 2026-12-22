"""W10 预算回放单元测试：精确枚举、选择规则与汇总统计口径。"""
import csv
import importlib.util
import json
import os
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = importlib.util.spec_from_file_location(
    "w10_budget_replay", os.path.join(ROOT, "scripts", "w10_budget_replay.py"))
w10 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(w10)


def make_clip(date, index, base=None, A=10.0, h=None, t=None,
              gain_h=None, gain_t=None, depth=(5.0, 5.0),
              geometry=(1.0, 1.0), risk=(1.0, 1.0), batch_id=0):
    """构造包含全部可见特征和事后标签的单段数据。"""
    gain_h = (A - h) if gain_h is None and h is not None else (1.0 if gain_h is None else gain_h)
    gain_t = (A - t) if gain_t is None and t is not None else (0.5 if gain_t is None else gain_t)
    key = (date, 0, 20, index * 300 if base is None else base)
    return {
        "key": key, "date": date, "batch_id": int(batch_id), "A": float(A),
        "H": float(A - gain_h if h is None else h),
        "T": float(A - gain_t if t is None else t),
        "S-H": float(A - 0.25 * gain_h), "S-T": float(A - 0.25 * gain_t),
        "gain_H": float(gain_h), "gain_T": float(gain_t),
        "gain_S-H": float(0.25 * gain_h), "gain_S-T": float(0.25 * gain_t),
        "risk_H": float(risk[0]), "risk_T": float(risk[1]),
        "depth_conf_H": float(depth[0]), "depth_conf_T": float(depth[1]),
        "geometry_risk_deg_H": float(geometry[0]),
        "geometry_risk_deg_T": float(geometry[1]),
        "world_conf_H": 0.5, "world_conf_T": 0.5,
        "rotation_risk_deg_H": 0.0, "rotation_risk_deg_T": 0.0,
    }


def one_date(date="d0", **kwargs):
    return [make_clip(date, i, **kwargs) for i in range(5)]


def three_dates():
    return [make_clip(f"d{d}", i) for d in range(3) for i in range(5)]


def test_guide_exact_80():
    A = np.arange(1.0, 6.0)
    H = np.zeros(5)
    T = A.copy()
    result = w10.replay_exact(A, H, T, 3)
    assert result["n"] == 80
    assert np.isclose(result["base"], 3.0)
    # 每段有 3/5 概率执行，执行后仅一半概率选有收益的 H。
    assert np.isclose(result["random"], 2.1)
    # 恰好三次全给增益 5、4、3 的 H，整体均值为 3-12/5。
    assert np.isclose(result["oracle"], 0.6)


def test_k_zero_needs_no_ground_truth_fields():
    clips = one_date()
    bare = [{name: clip[name] for name in ("key", "date", "A", "H", "T")}
            for clip in clips]
    expected = np.asarray([c["A"] for c in bare])
    for policy in w10.POLICIES:
        modes = ("exact", "at_most") if policy == "oracle_gain" else ("exact",)
        for mode in modes:
            result = w10.replay_policy(bare, policy, 0, mode)
            assert np.array_equal(result["losses"], expected)
            assert np.isclose(result["mean"], np.mean(expected))
            assert result["selection"] == {}
            assert result["actual_calls"] == 0
            assert np.sum(result["benefit_contributions"]) == 0
            assert np.sum(result["harmed_contributions"]) == 0


def test_fixed_interval_midpoints_and_alternate():
    clips = [make_clip("d0", i, base=base)
             for i, base in enumerate((50, 10, 40, 20, 30))]
    keys = {base: ("d0", 0, 20, base) for base in (10, 20, 30, 40, 50)}
    selected = w10.select_actions(clips, "fixed_H", 3)
    assert set(selected) == {keys[10], keys[30], keys[50]}
    assert set(selected.values()) == {"H"}
    assert set(w10.select_actions(clips, "fixed_T", 2)) == {keys[20], keys[40]}
    assert w10.select_actions(clips, "fixed_H", 1) == {keys[30]: "H"}
    alternate = w10.select_actions(clips, "fixed_alternate", 3)
    assert alternate == {keys[10]: "H", keys[30]: "T", keys[50]: "H"}


def test_confidence_and_geometry_side_choice():
    depths = ((9, 8), (1, 5), (2, 1), (7, 7), (6, 0.5))
    clips = [make_clip("d0", i, depth=depths[i]) for i in range(5)]
    selected = w10.select_actions(clips, "low_confidence", 3)
    assert list(selected.items()) == [
        (w10.clip_key(clips[4]), "T"),
        (w10.clip_key(clips[1]), "H"),
        (w10.clip_key(clips[2]), "T"),
    ]
    # 段内同分必须固定选 H。
    assert w10.select_actions(clips, "low_confidence", 5)[w10.clip_key(clips[3])] == "H"

    geometries = ((1, 9), (8, 2), (7, 7), (6, 10), (2, 3))
    clips = [make_clip("d0", i, geometry=geometries[i]) for i in range(5)]
    selected = w10.select_actions(clips, "geometry_risk", 3)
    assert list(selected.items()) == [
        (w10.clip_key(clips[3]), "T"),
        (w10.clip_key(clips[0]), "T"),
        (w10.clip_key(clips[1]), "H"),
    ]
    assert w10.select_actions(clips, "geometry_risk", 5)[w10.clip_key(clips[2])] == "H"


def test_oracle_exact_and_at_most():
    gains = ((5, 1), (-1, 4), (-1, -2), (-3, -4), (-5, -6))
    clips = [make_clip("d0", i, gain_h=gains[i][0], gain_t=gains[i][1])
             for i in range(5)]
    exact = w10.select_actions(clips, "oracle_gain", 3)
    assert exact == {
        w10.clip_key(clips[0]): "H",
        w10.clip_key(clips[1]): "T",
        w10.clip_key(clips[2]): "H",
    }
    at_most = w10.select_actions(clips, "oracle_gain", 3, "at_most")
    assert at_most == {w10.clip_key(clips[0]): "H", w10.clip_key(clips[1]): "T"}
    assert w10.select_actions(clips, "oracle_gain", 5, "at_most") == at_most
    replay = w10.replay_policy(clips, "oracle_gain", 3)
    arrays = [[c[name] for c in sorted(clips, key=w10.clip_key)] for name in ("A", "H", "T")]
    assert np.isclose(replay["mean"], w10.replay_exact(*arrays, 3)["oracle"])
    assert replay["actual_calls"] == 3
    assert np.sum(replay["harmed_contributions"]) == 1
    replay_at_most = w10.replay_policy(clips, "oracle_gain", 3, "at_most")
    assert replay_at_most["actual_calls"] == 2
    assert np.sum(replay_at_most["harmed_contributions"]) == 0


def test_all_p90_uses_fifteen_clips_not_date_average():
    clips = []
    value = 1.0
    for d in range(3):
        for i in range(5):
            clips.append(make_clip(f"d{d}", i, A=100.0, h=value, gain_h=100.0 - value))
            value += 1.0
    rows, _ = w10.evaluate_policy(clips, "fixed_H", 5)
    all_row = next(row for row in rows if row["date"] == "ALL")
    date_p90 = [row["p90_rpe_trans"] for row in rows if row["date"] != "ALL"]
    assert np.isclose(all_row["mean_rpe_trans"], 8.0)
    assert np.isclose(all_row["p90_rpe_trans"], np.percentile(np.arange(1.0, 16.0), 90))
    assert np.isclose(all_row["p90_rpe_trans"], 13.6)
    assert not np.isclose(all_row["p90_rpe_trans"], np.mean(date_p90))
    assert all_row["actual_calls"] == 15


def test_sensitivity_keeps_original_selection_and_random_marginals():
    clips = three_dates()
    # 全局最大收益在 d1 的第 4 段，且它必在原 oracle 选择中。
    clips[9] = make_clip("d1", 4, A=200.0, gain_h=100.0, gain_t=-1.0)
    rows, results = w10.evaluate_policy(clips, "oracle_gain", 3)
    assert len(rows) == 4
    original = results[("d1", 0)]["selection"].copy()
    removed = w10.global_max_gain_clip(clips)
    assert removed["key"] == w10.clip_key(clips[9])
    sensitivity = w10.sensitivity_rows(clips, results, "oracle_gain", removed)
    d1_row = next(row for row in sensitivity if row["date"] == "d1")
    assert d1_row["n_segments"] == 4
    # 被删选择不补位，因此原三次调用只剩两次，而不是重新选满三次。
    assert d1_row["n_calls_retained"] == 2
    assert results[("d1", 0)]["selection"] == original
    ordered = sorted([c for c in clips if c["date"] == "d1"], key=w10.clip_key)
    mask = np.asarray([w10.clip_key(c) != removed["key"] for c in ordered])
    expected = np.mean(results[("d1", 0)]["losses"][mask])
    assert np.isclose(d1_row["mean_rpe_trans"], expected)

    _, random_results = w10.evaluate_policy(clips, "random", 3)
    random_sensitivity = w10.sensitivity_rows(clips, random_results, "random", removed)
    all_row = next(row for row in random_sensitivity if row["date"] == "ALL")
    retained = []
    for date in ("d0", "d1", "d2"):
        ordered = sorted([c for c in clips if c["date"] == date], key=w10.clip_key)
        mask = np.asarray([w10.clip_key(c) != removed["key"] for c in ordered])
        retained.extend(random_results[(date, 0)]["losses"][mask])
    assert all_row["n_segments"] == 14
    assert np.isclose(all_row["n_calls_retained"], 9.0 - 3.0 / 5.0)
    assert np.isclose(all_row["mean_rpe_trans"], np.mean(retained))
    assert np.isclose(all_row["p90_rpe_trans"], np.percentile(retained, 90))


def test_two_batches_and_random_p90_definitions():
    clips = [make_clip("d0", i, batch_id=i // 5, A=10.0 + i,
                       h=2.0 + i, t=4.0 + 0.5 * i) for i in range(10)]
    rows, results = w10.evaluate_policy(clips, "random", 3)
    assert len(rows) == 3
    all_row = next(row for row in rows if row["date"] == "ALL")
    marginal = np.concatenate([results[key]["losses"] for key in sorted(results)])
    assert np.isclose(all_row["p90_rpe_trans"], np.percentile(marginal, 90))
    outcomes = [results[key]["assignment_losses"] for key in sorted(results)]
    expected = np.mean([
        np.percentile(np.concatenate((outcomes[0][i], outcomes[1][j])), 90)
        for i in range(len(outcomes[0])) for j in range(len(outcomes[1]))
    ])
    assert np.isclose(all_row["p90_assignment_expectation"], expected)
    assert all_row["p90_assignment_samples"] == 80 ** 2
    assert all_row["p90_assignment_method"] == "exact"
    fixed_rows, fixed_results = w10.evaluate_policy(clips, "fixed_H", 3)
    assert len(fixed_results) == 2
    assert all(len(result["selection"]) == 3 for result in fixed_results.values())
    assert next(row for row in fixed_rows if row["date"] == "ALL")["actual_calls"] == 6


def test_policy_ablations_keep_geometry_selection_and_budget():
    clips = one_date()
    ablations = w10.policy_ablation_rows(clips, 3)
    all_rows = {row["strategy"]: row for row in ablations if row["date"] == "ALL"}
    assert len(all_rows) == 6
    _, geometry_results = w10.evaluate_policy(clips, "geometry_risk", 3)
    geometry = geometry_results[("d0", 0)]
    assert np.isclose(all_rows["geometry_segments_geometry_side"]["mean_rpe_trans"],
                      geometry["mean"])
    ordered = sorted(clips, key=w10.clip_key)
    matched = np.asarray([c["A"] for c in ordered])
    for i, clip in enumerate(ordered):
        action = geometry["selection"].get(w10.clip_key(clip))
        if action is not None:
            matched[i] = clip[f"S-{action}"]
    matched_row = all_rows["geometry_segments_matched_rescale"]
    assert np.isclose(matched_row["mean_rpe_trans"], np.mean(matched))
    assert matched_row["n_selected"] == 3 and matched_row["extra_windows"] == 0


def _write_input_csvs(directory, clips):
    action_fields = ("seq", "group", "stride", "base", "batch_id", "action", "status",
                     "rpe_trans", "rpe_rot", "ate", "time_ms", "extra_windows")
    feature_fields = ("seq", "group", "stride", "base", "batch_id", "action",
                      "depth_conf_mean", "world_conf_mean", "geometry_risk_deg",
                      "rotation_risk_deg")
    gain_fields = ("seq", "group", "stride", "base", "batch_id", "date", "baseline_rpe_trans",
                   "gain_H", "gain_T", "gain_S-H", "gain_S-T", "risk_H", "risk_T",
                   "best_action", "best_gain", "best_action_with_A", "best_gain_with_A",
                   "best_ht", "gain_best_ht", "best_ht_or_A")
    paths = {name: os.path.join(directory, name + ".csv")
             for name in ("actions", "features", "gains")}
    with open(paths["actions"], "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=action_fields)
        writer.writeheader()
        for clip in clips:
            for action in ("A", "H", "T", "S-H", "S-T"):
                writer.writerow(dict(zip(("seq", "group", "stride", "base"), clip["key"]),
                                     batch_id=clip["batch_id"], action=action, status="ok",
                                     rpe_trans=clip[action],
                                     rpe_rot=0.0, ate=0.0, time_ms=1.0, extra_windows=1))
    with open(paths["features"], "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=feature_fields)
        writer.writeheader()
        for clip in clips:
            for action in ("H", "T"):
                writer.writerow(dict(zip(("seq", "group", "stride", "base"), clip["key"]),
                                     batch_id=clip["batch_id"], action=action,
                                     depth_conf_mean=clip[f"depth_conf_{action}"],
                                     world_conf_mean=clip[f"world_conf_{action}"],
                                     geometry_risk_deg=clip[f"geometry_risk_deg_{action}"],
                                     rotation_risk_deg=clip[f"rotation_risk_deg_{action}"]))
    with open(paths["gains"], "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=gain_fields)
        writer.writeheader()
        for clip in clips:
            best = "H" if clip["gain_H"] >= clip["gain_T"] else "T"
            best_gain = clip[f"gain_{best}"]
            best_or_A = best if best_gain > 0 else "A"
            writer.writerow(dict(zip(("seq", "group", "stride", "base"), clip["key"]),
                                 batch_id=clip["batch_id"], date=clip["date"],
                                 baseline_rpe_trans=clip["A"],
                                 **{f"gain_{a}": clip[f"gain_{a}"]
                                    for a in ("H", "T", "S-H", "S-T")},
                                 risk_H=clip["risk_H"], risk_T=clip["risk_T"],
                                 best_action=best, best_gain=best_gain,
                                 best_action_with_A=best_or_A,
                                 best_gain_with_A=max(0.0, best_gain),
                                 best_ht=best, gain_best_ht=best_gain,
                                 best_ht_or_A=best_or_A))
    return paths


def test_committed_original_three_batches_reproduce():
    for name in ("budget", "selections", "sensitivity"):
        with open(os.path.join(ROOT, "report", "w10_budget_replay", name + ".csv"), newline="") as f:
            old = list(csv.DictReader(f))
        with open(os.path.join(ROOT, "report", "w10_budget_replay_review", name + ".csv"),
                  newline="") as f:
            new = list(csv.DictReader(f))
        assert len(old) == len(new)
        for old_row, new_row in zip(old, new):
            assert all(old_row[field] == new_row[field] for field in old_row), name


def test_committed_w11_frozen_results():
    root = os.path.join(ROOT, "report", "w11_frozen30_results")
    clips = w10.load_inputs(*(os.path.join(root, name + ".csv")
                              for name in ("actions", "features", "gains")))
    assert len(clips) == 30
    assert len(w10.group_clips_by_batch(clips)) == 6
    rows, results = w10.evaluate_policy(clips, "geometry_risk", 3)
    all_row = next(row for row in rows if row["date"] == "ALL")
    assert all_row["actual_calls"] == 18
    assert np.isclose(all_row["mean_rpe_trans"], 0.617053597530832)
    assert len(results) == 6 and all(len(result["selection"]) == 3 for result in results.values())
    with open(os.path.join(root, "summary.json")) as f:
        summary = json.load(f)
    assert np.isclose(summary["decision"]["oracle_exact_reduction_pct"], 11.838292436363982)
    assert np.isclose(summary["decision"]["after_removal_oracle_reduction_pct"], 8.600874528093268)
    assert summary["failure_summary"]["n_harmful_H_T_actions"] == 33
    assert summary["failure_summary"]["n_geometry_executed_harmful"] == 9


def test_end_to_end_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        paths = _write_input_csvs(tmp, three_dates())
        out_dir = os.path.join(tmp, "out")
        summary = w10.run_replay(paths["actions"], paths["features"], paths["gains"], out_dir)
        expected = {"budget.csv", "selections.csv", "summary.json", "sensitivity.csv",
                    "budget_curve.png", "risk_gain_scatter.png", "policy_ablations.csv",
                    "failure_cases.csv"}
        assert expected == set(os.listdir(out_dir))
        assert summary["n_clips"] == 15
        assert summary["n_batches"] == 3
        assert summary["random_semantics"]["enumeration_count_per_batch"]["3"] == 80
        assert len(summary["S_controls"]) == 8
        assert len(summary["policy_ablations_ALL"]) == 6
        assert summary["decision"]["best_ht_or_A_counts"] == {"A": 0, "H": 15, "T": 0}
        with open(os.path.join(out_dir, "budget.csv"), newline="") as f:
            budget = list(csv.DictReader(f))
        # 九种策略/预算组合、五个 K、三个日期加 ALL。
        assert len(budget) == 9 * 5 * 4
        random_all = next(row for row in budget if row["policy"] == "random" and
                          row["date"] == "ALL" and row["K"] == "3")
        exact_means = []
        for date in ("d0", "d1", "d2"):
            clips = sorted([c for c in three_dates() if c["date"] == date], key=w10.clip_key)
            arrays = [[c[name] for c in clips] for name in ("A", "H", "T")]
            exact_means.append(w10.replay_exact(*arrays, 3)["random"])
        assert np.isclose(float(random_all["mean_rpe_trans"]), np.mean(exact_means))
        with open(os.path.join(out_dir, "summary.json"), encoding="utf-8") as f:
            assert json.load(f)["n_dates"] == 3
        for name in ("budget_curve.png", "risk_gain_scatter.png"):
            assert os.path.getsize(os.path.join(out_dir, name)) > 1000


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"{test.__name__} 通过")
    print(f"tests/test_w10_budget_replay.py 全部通过（{len(tests)} 项）")
