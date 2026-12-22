"""W10 纯 CPU 非学习预算回放：只执行 H/T，S 仅作汇总对照。"""
import argparse
import csv
import json
import os
from itertools import combinations, product
from math import comb

import numpy as np

K_VALUES = (0, 1, 2, 3, 5)
MAX_EXACT_P90_ASSIGNMENTS = 1_000_000
P90_MONTE_CARLO_DRAWS = 100_000
P90_MONTE_CARLO_SEED = 20261223
POLICIES = (
    "random", "fixed_H", "fixed_T", "fixed_alternate",
    "low_confidence", "geometry_risk", "gt_risk", "oracle_gain",
)
TIMING = "offline_cpu_replay_cached_metrics_not_deployment"
BUDGET_FIELDS = (
    "policy", "date", "batch_id", "K", "budget_mode", "actual_calls", "n_segments",
    "mean_rpe_trans", "p90_rpe_trans", "p90_assignment_expectation",
    "p90_assignment_samples", "p90_assignment_method",
    "n_benefit", "n_harmed", "timing", "peak_gpu_mem_mb",
)
SELECTION_FIELDS = (
    "policy", "date", "batch_id", "K", "budget_mode", "selection_rank",
    "seq", "group", "stride", "base", "action",
)
SENSITIVITY_FIELDS = (
    "policy", "date", "batch_id", "K", "budget_mode", "removed_date",
    "removed_seq", "removed_group", "removed_stride", "removed_base",
    "removed_action", "removed_gain", "n_segments", "n_calls_retained",
    "mean_rpe_trans", "p90_rpe_trans", "n_benefit", "n_harmed",
)
ABLATION_FIELDS = (
    "family", "strategy", "date", "batch_id", "K", "n_segments", "n_selected",
    "extra_windows", "mean_rpe_trans", "p90_rpe_trans", "relative_to_A_pct",
    "uses_ground_truth", "selection_rule", "side_rule",
)
FAILURE_FIELDS = (
    "seq", "batch_id", "group", "stride", "base", "date", "action",
    "baseline_rpe_trans", "action_rpe_trans", "signed_gain",
    "geometry_selected", "geometry_action", "geometry_would_execute",
)


def clip_key(clip):
    """返回固定的片段排序键，数值字段不参与字符串字典序。"""
    if "key" in clip:
        seq, group, stride, base = clip["key"]
    else:
        seq, group, stride, base = (clip[name] for name in ("seq", "group", "stride", "base"))
    return str(seq), int(group), int(stride), int(base)


def _finite(value, name):
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} 必须为有限数值，得到 {value!r}")
    return number


def _validate_k(k, n=5):
    if not isinstance(k, (int, np.integer)) or not 0 <= int(k) <= n:
        raise ValueError(f"K 必须是 0..{n} 的整数，得到 {k!r}")
    return int(k)


def replay_exact(A, H, T, k=3):
    """精确枚举一个五段批次的分配，保留每次分配的五段误差。"""
    A = np.asarray(A, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    if A.shape != (5,) or H.shape != (5,) or T.shape != (5,):
        raise ValueError("A/H/T 必须各含恰好 5 段")
    if not all(np.all(np.isfinite(x)) for x in (A, H, T)):
        raise ValueError("A/H/T 必须全部为有限数值")
    k = _validate_k(k)
    losses, assignment_losses = [], []
    for ids in combinations(range(5), k):
        for sides in product((0, 1), repeat=k):
            result = A.copy()
            for i, side in zip(ids, sides):
                result[i] = H[i] if side == 0 else T[i]
            losses.append(float(np.mean(result)))
            assignment_losses.append(result)
    return {
        "n": len(losses),
        "base": float(np.mean(A)),
        "random": float(np.mean(losses)),
        "oracle": float(min(losses)),
        "assignment_losses": np.asarray(assignment_losses),
    }


def select_actions(clips, policy, k, budget_mode="exact"):
    """返回 {clip_key: H/T}；random 没有确定性选择，故不在此枚举。"""
    clips = list(clips)
    k = _validate_k(k, len(clips))
    if policy not in POLICIES:
        raise ValueError(f"未知策略：{policy}")
    if budget_mode not in ("exact", "at_most"):
        raise ValueError(f"未知预算模式：{budget_mode}")
    if budget_mode == "at_most" and policy != "oracle_gain":
        raise ValueError("只有 oracle_gain 允许 at_most，其他策略不伪造可放弃预测")
    # K=0 必须先返回，不能读取置信度、风险或真实收益字段。
    if k == 0:
        return {}
    if policy == "random":
        raise ValueError("random 请使用 replay_policy 进行精确枚举")

    if policy in ("fixed_H", "fixed_T", "fixed_alternate"):
        # 时间优先，片段键只负责同一时间戳的确定性并列处理。
        ordered = sorted(clips, key=lambda c: (clip_key(c)[3], clip_key(c)))
        ids = [int((j + 0.5) * len(ordered) / k) for j in range(k)]
        selected = {}
        for rank, i in enumerate(ids):
            if policy == "fixed_H":
                action = "H"
            elif policy == "fixed_T":
                action = "T"
            else:
                action = "H" if rank % 2 == 0 else "T"
            selected[clip_key(ordered[i])] = action
        return selected

    if policy == "low_confidence":
        field, high_is_better = "depth_conf", False
    elif policy == "geometry_risk":
        field, high_is_better = "geometry_risk_deg", True
    elif policy == "gt_risk":
        field, high_is_better = "risk", True
    else:
        field, high_is_better = "gain", True

    candidates = []
    for clip in clips:
        h = _finite(clip[f"{field}_H"], f"{field}_H")
        t = _finite(clip[f"{field}_T"], f"{field}_T")
        # 段内并列固定为 H，段间并列由固定片段键处理。
        if high_is_better:
            action = "H" if h >= t else "T"
            score = max(h, t)
            rank_score = -score
        else:
            action = "H" if h <= t else "T"
            score = min(h, t)
            rank_score = score
        if budget_mode == "at_most" and score <= 0:
            continue
        candidates.append((rank_score, clip_key(clip), action))
    candidates.sort(key=lambda x: (x[0], x[1]))
    return {key: action for _, key, action in candidates[:k]}


def batch_key(clip):
    return clip_key(clip)[0], int(clip["batch_id"])


def group_clips_by_batch(clips):
    """按 (seq, batch_id) 分组，每批五段且同路线的时间轴不重叠。"""
    grouped = {}
    for clip in clips:
        if not str(clip["date"]):
            raise ValueError("date 不能为空")
        key = batch_key(clip)
        grouped.setdefault(key, []).append(clip)
    for key, items in grouped.items():
        if len(items) != 5:
            raise ValueError(f"批次 {key} 应有 5 段，实际 {len(items)} 段")
        if len({clip_key(c) for c in items}) != 5:
            raise ValueError(f"批次 {key} 存在重复片段键")
    by_seq = {}
    for (seq, _), items in grouped.items():
        by_seq.setdefault(seq, []).extend(items)
    for seq, items in by_seq.items():
        ordered = sorted(items, key=lambda c: (clip_key(c)[3], clip_key(c)))
        ids = [batch_key(c)[1] for c in ordered]
        if ids != sorted(ids):
            raise ValueError(f"路线 {seq} 的 batch_id 未按时间顺序分配")
        for previous, current in zip(ordered, ordered[1:]):
            end = clip_key(previous)[3] + 11 * clip_key(previous)[2]
            if clip_key(current)[3] <= end:
                raise ValueError(f"路线 {seq} 的片段时间轴重叠：{clip_key(previous)} / {clip_key(current)}")
    return {key: grouped[key] for key in sorted(grouped)}


def replay_policy(clips, policy, k, budget_mode="exact"):
    """回放一个日期；random 的均值精确枚举，其余统计使用逐段边际期望。"""
    ordered = sorted(clips, key=clip_key)
    if len(ordered) != 5:
        raise ValueError("每个回放批次必须恰好 5 段")
    k = _validate_k(k)
    A = np.asarray([_finite(c["A"], "A") for c in ordered])
    H = np.asarray([_finite(c["H"], "H") for c in ordered])
    T = np.asarray([_finite(c["T"], "T") for c in ordered])

    if policy == "random":
        if budget_mode != "exact":
            raise ValueError("random 只有 exact 模式")
        exact = replay_exact(A, H, T, k)
        probability = k / 5.0
        # 每段以 K/5 被执行，执行后 H/T 各半；未执行时保留 A。
        losses = (1.0 - probability) * A + probability * (H + T) / 2.0
        gains_h = (np.zeros(5) if k == 0 else
                   np.asarray([_finite(c["gain_H"], "gain_H") for c in ordered]))
        gains_t = (np.zeros(5) if k == 0 else
                   np.asarray([_finite(c["gain_T"], "gain_T") for c in ordered]))
        benefit = probability * 0.5 * ((gains_h > 0).astype(float) +
                                      (gains_t > 0).astype(float))
        harmed = probability * 0.5 * ((gains_h < 0).astype(float) +
                                     (gains_t < 0).astype(float))
        return {
            "losses": losses,
            "mean": exact["random"],
            "benefit_contributions": benefit,
            "harmed_contributions": harmed,
            "call_contributions": np.full(5, probability),
            "actual_calls": k,
            "selection": {},
            "exact": exact,
            "assignment_losses": exact["assignment_losses"],
        }

    selection = select_actions(ordered, policy, k, budget_mode)
    losses = A.copy()
    benefit = np.zeros(5, dtype=np.float64)
    harmed = np.zeros(5, dtype=np.float64)
    calls = np.zeros(5, dtype=np.float64)
    for i, clip in enumerate(ordered):
        action = selection.get(clip_key(clip))
        if action is None:
            continue
        losses[i] = _finite(clip[action], action)
        gain = _finite(clip[f"gain_{action}"], f"gain_{action}")
        benefit[i] = float(gain > 0)
        harmed[i] = float(gain < 0)
        calls[i] = 1.0
    return {
        "losses": losses,
        "mean": float(np.mean(losses)),
        "benefit_contributions": benefit,
        "harmed_contributions": harmed,
        "call_contributions": calls,
        "actual_calls": int(np.sum(calls)),
        "selection": selection,
        "exact": None,
        "assignment_losses": None,
    }


def _count_value(policy, value):
    value = float(value)
    return value if policy == "random" else int(round(value))


def expected_assignment_p90(items):
    """每次完整分配先算全部片段 P90，再精确枚举或固定种子抽样取期望。"""
    outcomes = [result["assignment_losses"] for _, result in items]
    total = int(np.prod([len(values) for values in outcomes]))
    if total <= MAX_EXACT_P90_ASSIGNMENTS:
        combined = np.empty((1, 0), dtype=np.float64)
        for values in outcomes:
            n = len(combined)
            combined = np.concatenate((np.repeat(combined, len(values), axis=0),
                                       np.tile(values, (n, 1))), axis=1)
        return {
            "value": float(np.mean(np.percentile(combined, 90, axis=1))),
            "samples": total,
            "method": "exact",
        }
    rng = np.random.default_rng(P90_MONTE_CARLO_SEED)
    p90_sum = 0.0
    block = 5000
    for start in range(0, P90_MONTE_CARLO_DRAWS, block):
        n = min(block, P90_MONTE_CARLO_DRAWS - start)
        sampled = []
        for values in outcomes:
            ids = rng.integers(0, len(values), size=n)
            sampled.append(values[ids])
        p90_sum += float(np.sum(np.percentile(np.concatenate(sampled, axis=1), 90, axis=1)))
    return {
        "value": p90_sum / P90_MONTE_CARLO_DRAWS,
        "samples": P90_MONTE_CARLO_DRAWS,
        "method": f"monte_carlo_seed_{P90_MONTE_CARLO_SEED}",
    }


def _budget_row(policy, date, k, budget_mode, items, batch_id=""):
    n_segments = sum(len(clips) for clips, _ in items)
    # random 均值使用精确边际期望；ALL 按片段数等权合并各批次。
    mean_loss = sum(result["mean"] * len(clips) for clips, result in items) / n_segments
    losses = np.concatenate([result["losses"] for _, result in items])
    n_benefit = sum(float(np.sum(result["benefit_contributions"])) for _, result in items)
    n_harmed = sum(float(np.sum(result["harmed_contributions"])) for _, result in items)
    assignment_p90 = (expected_assignment_p90(items) if policy == "random" else
                      {"value": "", "samples": "", "method": ""})
    return {
        "policy": policy,
        "date": date,
        "batch_id": batch_id,
        "K": k,
        "budget_mode": budget_mode,
        "actual_calls": int(sum(result["actual_calls"] for _, result in items)),
        "n_segments": n_segments,
        "mean_rpe_trans": float(mean_loss),
        "p90_rpe_trans": float(np.percentile(losses, 90)),
        "p90_assignment_expectation": assignment_p90["value"],
        "p90_assignment_samples": assignment_p90["samples"],
        "p90_assignment_method": assignment_p90["method"],
        "n_benefit": _count_value(policy, n_benefit),
        "n_harmed": _count_value(policy, n_harmed),
        "timing": TIMING,
        "peak_gpu_mem_mb": 0.0,
    }


def evaluate_policy(clips, policy, k, budget_mode="exact"):
    """返回各五段批次与 ALL 的预算行，以及供敏感性复用的原回放结果。"""
    grouped = group_clips_by_batch(clips)
    results = {key: replay_policy(items, policy, k, budget_mode)
               for key, items in grouped.items()}
    rows = [_budget_row(policy, key[0], k, budget_mode,
                        [(grouped[key], results[key])], key[1]) for key in grouped]
    all_items = [(grouped[key], results[key]) for key in grouped]
    rows.append(_budget_row(policy, "ALL", k, budget_mode, all_items))
    return rows, results


def global_max_gain_clip(clips):
    """全局最大真实收益段；收益、片段键及 H/T 均按固定顺序破并列。"""
    candidates = []
    for clip in clips:
        for action_index, action in enumerate(("H", "T")):
            gain = _finite(clip[f"gain_{action}"], f"gain_{action}")
            candidates.append((-gain, clip_key(clip), action_index,
                               action, gain, str(clip["date"])))
    _, key, _, action, gain, date = min(candidates)
    return {"key": key, "action": action, "gain": gain, "date": date}


def sensitivity_rows(clips, results, policy, removed, k=3, budget_mode="exact"):
    """复用原选择/原随机边际，仅屏蔽全局最大收益段，不重选也不补位。"""
    grouped = group_clips_by_batch(clips)
    rows = []
    for current_key in list(grouped) + [None]:
        keys = list(grouped) if current_key is None else [current_key]
        retained_losses = []
        n_benefit = 0.0
        n_harmed = 0.0
        n_calls = 0.0
        n_segments = 0
        for key in keys:
            ordered = sorted(grouped[key], key=clip_key)
            mask = np.asarray([clip_key(c) != removed["key"] for c in ordered])
            result = results[key]
            retained_losses.extend(result["losses"][mask].tolist())
            n_benefit += float(np.sum(result["benefit_contributions"][mask]))
            n_harmed += float(np.sum(result["harmed_contributions"][mask]))
            n_calls += float(np.sum(result["call_contributions"][mask]))
            n_segments += int(np.sum(mask))
        losses = np.asarray(retained_losses)
        removed_key = removed["key"]
        rows.append({
            "policy": policy,
            "date": "ALL" if current_key is None else current_key[0],
            "batch_id": "" if current_key is None else current_key[1],
            "K": k,
            "budget_mode": budget_mode,
            "removed_date": removed["date"],
            "removed_seq": removed_key[0],
            "removed_group": removed_key[1],
            "removed_stride": removed_key[2],
            "removed_base": removed_key[3],
            "removed_action": removed["action"],
            "removed_gain": removed["gain"],
            "n_segments": n_segments,
            # random 是原预算下保留段上的期望调用数，不重新归一化概率。
            "n_calls_retained": (float(n_calls) if policy == "random"
                                 else int(round(n_calls))),
            "mean_rpe_trans": float(np.mean(losses)),
            "p90_rpe_trans": float(np.percentile(losses, 90)),
            "n_benefit": _count_value(policy, n_benefit),
            "n_harmed": _count_value(policy, n_harmed),
        })
    return rows


def summarize_s_controls(clips):
    """S-H/S-T 不进入预算回放，仅报告全段应用时的汇总对照。"""
    grouped = {}
    for clip in clips:
        grouped.setdefault(str(clip["date"]), []).append(clip)
    grouped = {date: grouped[date] for date in sorted(grouped)}
    rows = []
    for date in list(grouped) + ["ALL"]:
        items = [c for d in grouped for c in grouped[d]] if date == "ALL" else grouped[date]
        for action in ("S-H", "S-T"):
            losses = np.asarray([_finite(c[action], action) for c in items])
            gains = np.asarray([_finite(c[f"gain_{action}"], f"gain_{action}")
                                for c in items])
            rows.append({
                "date": date,
                "action": action,
                "n_segments": len(items),
                "mean_rpe_trans": float(np.mean(losses)),
                "p90_rpe_trans": float(np.percentile(losses, 90)),
                "mean_gain": float(np.mean(gains)),
                "n_benefit": int(np.sum(gains > 0)),
                "n_harmed": int(np.sum(gains < 0)),
            })
    return rows


ABLATION_SPECS = (
    ("selection_vs_side", "geometry_segments_random_side", False,
     "geometry_risk", "random_side_expectation"),
    ("selection_vs_side", "geometry_segments_geometry_side", False,
     "geometry_risk", "geometry_risk"),
    ("selection_vs_side", "geometry_segments_oracle_side", True,
     "geometry_risk", "oracle_side"),
    ("selection_vs_side", "oracle_segments_for_geometry_side", True,
     "oracle_gain_for_geometry_side", "geometry_risk"),
    ("selection_vs_side", "oracle_segments_oracle_side", True,
     "oracle_gain", "oracle_gain"),
    ("matched_rescale", "geometry_segments_matched_rescale", False,
     "geometry_risk", "matched_S_rescale_only"),
)


def policy_ablation_rows(clips, k=3):
    """固定首轮几何规则，分解选段、选侧与同位置免费重定标的贡献。"""
    grouped = group_clips_by_batch(clips)
    records = {spec[1]: [] for spec in ABLATION_SPECS}
    for current_batch, items in grouped.items():
        ordered = sorted(items, key=clip_key)
        geometry = select_actions(ordered, "geometry_risk", k)
        geometry_sides = {
            clip_key(c): ("H" if _finite(c["geometry_risk_deg_H"], "geometry_risk_deg_H")
                          >= _finite(c["geometry_risk_deg_T"], "geometry_risk_deg_T") else "T")
            for c in ordered
        }
        fixed_side_candidates = sorted(
            ((-_finite(c[f"gain_{geometry_sides[clip_key(c)]}"], "geometry-side gain"),
              clip_key(c)) for c in ordered),
            key=lambda item: (item[0], item[1]),
        )
        fixed_side_oracle = {key: geometry_sides[key] for _, key in fixed_side_candidates[:k]}
        selections = {
            "geometry_segments_random_side": geometry,
            "geometry_segments_geometry_side": geometry,
            "geometry_segments_oracle_side": geometry,
            "oracle_segments_for_geometry_side": fixed_side_oracle,
            "oracle_segments_oracle_side": select_actions(ordered, "oracle_gain", k),
            "geometry_segments_matched_rescale": geometry,
        }
        for _, strategy, _, _, side_rule in ABLATION_SPECS:
            selection = selections[strategy]
            losses = np.asarray([_finite(c["A"], "A") for c in ordered])
            for index, clip in enumerate(ordered):
                key = clip_key(clip)
                if key not in selection:
                    continue
                if side_rule == "random_side_expectation":
                    losses[index] = (_finite(clip["H"], "H") + _finite(clip["T"], "T")) / 2.0
                elif side_rule == "oracle_side":
                    losses[index] = (_finite(clip["H"], "H") if clip["gain_H"] >= clip["gain_T"]
                                     else _finite(clip["T"], "T"))
                elif side_rule == "matched_S_rescale_only":
                    action = f"S-{selection[key]}"
                    losses[index] = _finite(clip[action], action)
                else:
                    action = selection[key]
                    losses[index] = _finite(clip[action], action)
            records[strategy].append({
                "batch": current_batch,
                "losses": losses,
                "baseline": np.asarray([_finite(c["A"], "A") for c in ordered]),
                "n_selected": len(selection),
                "extra_windows": 0 if side_rule == "matched_S_rescale_only" else len(selection),
            })

    rows = []
    for family, strategy, uses_gt, selection_rule, side_rule in ABLATION_SPECS:
        for current_batch in list(grouped) + [None]:
            selected = [r for r in records[strategy]
                        if current_batch is None or r["batch"] == current_batch]
            losses = np.concatenate([r["losses"] for r in selected])
            baseline = np.concatenate([r["baseline"] for r in selected])
            mean_loss = float(np.mean(losses))
            rows.append({
                "family": family,
                "strategy": strategy,
                "date": "ALL" if current_batch is None else current_batch[0],
                "batch_id": "" if current_batch is None else current_batch[1],
                "K": k,
                "n_segments": len(losses),
                "n_selected": sum(r["n_selected"] for r in selected),
                "extra_windows": sum(r["extra_windows"] for r in selected),
                "mean_rpe_trans": mean_loss,
                "p90_rpe_trans": float(np.percentile(losses, 90)),
                "relative_to_A_pct": 100.0 * (mean_loss / float(np.mean(baseline)) - 1.0),
                "uses_ground_truth": int(uses_gt),
                "selection_rule": selection_rule,
                "side_rule": side_rule,
            })
    return rows


def failure_rows(clips, k=3):
    """列出全部有害 H/T 动作，并标记几何规则是否实际选中。"""
    rows = []
    for batch, items in group_clips_by_batch(clips).items():
        geometry = select_actions(items, "geometry_risk", k)
        for clip in sorted(items, key=clip_key):
            key = clip_key(clip)
            for action in ("H", "T"):
                gain = _finite(clip[f"gain_{action}"], f"gain_{action}")
                if gain >= 0:
                    continue
                rows.append({
                    "seq": key[0], "batch_id": batch[1], "group": key[1],
                    "stride": key[2], "base": key[3], "date": clip["date"],
                    "action": action, "baseline_rpe_trans": clip["A"],
                    "action_rpe_trans": clip[action], "signed_gain": gain,
                    "geometry_selected": int(key in geometry),
                    "geometry_action": geometry.get(key, ""),
                    "geometry_would_execute": int(geometry.get(key) == action),
                })
    return rows


def _read_csv(path, required):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} 缺少字段：{sorted(missing)}")
        return list(reader)


def _row_key(row):
    return (str(row["seq"]), int(row["group"]), int(row["stride"]), int(row["base"]))


def load_inputs(actions_path, features_path, gains_path):
    """读取并连接三张表，候选指标与事后真值标签只在此处汇合。"""
    action_rows = _read_csv(actions_path,
                            ("seq", "group", "stride", "base", "action", "rpe_trans"))
    feature_rows = _read_csv(
        features_path,
        ("seq", "group", "stride", "base", "action", "depth_conf_mean",
         "world_conf_mean", "geometry_risk_deg", "rotation_risk_deg"),
    )
    gain_rows = _read_csv(
        gains_path,
        ("seq", "group", "stride", "base", "date", "baseline_rpe_trans",
         "gain_H", "gain_T", "gain_S-H", "gain_S-T", "risk_H", "risk_T",
         "best_ht", "gain_best_ht", "best_ht_or_A"),
    )

    actions, features, gains = {}, {}, {}
    for row in action_rows:
        key, action = _row_key(row), row["action"]
        actions.setdefault(key, {})
        if action in actions[key]:
            raise ValueError(f"actions.csv 重复：{key} {action}")
        actions[key][action] = row
    for row in feature_rows:
        key, action = _row_key(row), row["action"]
        features.setdefault(key, {})
        if action in features[key]:
            raise ValueError(f"features.csv 重复：{key} {action}")
        features[key][action] = row
    for row in gain_rows:
        key = _row_key(row)
        if key in gains:
            raise ValueError(f"gains.csv 重复：{key}")
        gains[key] = row
    if set(actions) != set(features) or set(actions) != set(gains):
        raise ValueError("三张输入表的片段键不一致")

    raw_batch_ids = {key: row.get("batch_id", "") for key, row in gains.items()}
    if any(value in (None, "") for value in raw_batch_ids.values()):
        if any(value not in (None, "") for value in raw_batch_ids.values()):
            raise ValueError("gains.csv 的 batch_id 不能只有部分片段填写")
        batch_ids = {}
        by_seq = {}
        for key in gains:
            by_seq.setdefault(key[0], []).append(key)
        for seq, keys in by_seq.items():
            ordered = sorted(keys, key=lambda key: (key[3], key[1], key[2]))
            if len(ordered) % 5:
                raise ValueError(f"{seq} 的片段数 {len(ordered)} 不是五段批次的整数倍")
            for index, key in enumerate(ordered):
                batch_ids[key] = index // 5
    else:
        batch_ids = {key: int(value) for key, value in raw_batch_ids.items()}

    clips = []
    expected_actions = {"A", "H", "T", "S-H", "S-T"}
    feature_names = {
        "depth_conf_mean": "depth_conf",
        "world_conf_mean": "world_conf",
        "geometry_risk_deg": "geometry_risk_deg",
        "rotation_risk_deg": "rotation_risk_deg",
    }
    for key in sorted(actions):
        if set(actions[key]) != expected_actions:
            raise ValueError(f"{key} 必须恰好含 A/H/T/S-H/S-T 五动作")
        if set(features[key]) != {"H", "T"}:
            raise ValueError(f"{key} 必须恰好含 H/T 两行特征")
        grow = gains[key]
        for table_name, table in (("actions", actions), ("features", features)):
            for row in table[key].values():
                if row.get("batch_id", "") not in (None, "", str(batch_ids[key])):
                    raise ValueError(f"{key} 在 {table_name}.csv 与 gains.csv 的 batch_id 不一致")
        clip = {
            "key": key,
            "batch_id": batch_ids[key],
            "date": str(grow["date"]),
            "baseline_rpe_trans": _finite(grow["baseline_rpe_trans"], "baseline_rpe_trans"),
        }
        for action in sorted(expected_actions):
            clip[action] = _finite(actions[key][action]["rpe_trans"], f"{key} {action}")
        if abs(clip["A"] - clip["baseline_rpe_trans"]) > 1e-6:
            raise ValueError(f"{key} 的 A 与 gains 基线不一致")
        for action in ("H", "T"):
            frow = features[key][action]
            for source, target in feature_names.items():
                clip[f"{target}_{action}"] = _finite(frow[source], f"{key} {action} {source}")
        for action in ("H", "T", "S-H", "S-T"):
            clip[f"gain_{action}"] = _finite(grow[f"gain_{action}"], f"{key} gain_{action}")
            if abs(clip[f"gain_{action}"] - (clip["A"] - clip[action])) > 1e-6:
                raise ValueError(f"{key} {action} 的收益与动作误差表不一致")
        best_ht = "H" if clip["gain_H"] >= clip["gain_T"] else "T"
        best_ht_or_A = best_ht if clip[f"gain_{best_ht}"] > 0 else "A"
        if (grow["best_ht"] != best_ht or grow["best_ht_or_A"] != best_ht_or_A
                or abs(_finite(grow["gain_best_ht"], "gain_best_ht")
                       - clip[f"gain_{best_ht}"]) > 1e-6):
            raise ValueError(f"{key} 的 H/T 训练标签与有符号收益不一致")
        for action in ("H", "T"):
            clip[f"risk_{action}"] = _finite(grow[f"risk_{action}"], f"{key} risk_{action}")
        clips.append(clip)
    group_clips_by_batch(clips)
    return clips


def _write_csv(path, fieldnames, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def plot_budget_curve(rows, path):
    """绘制 ALL 的预算曲线，不跨日期平均 P90。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = {}
    for row in rows:
        if row["date"] == "ALL":
            series.setdefault((row["policy"], row["budget_mode"]), []).append(row)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for (policy, mode), items in sorted(series.items()):
        items = sorted(items, key=lambda r: r["K"])
        label = policy if mode == "exact" else f"{policy} (at most)"
        ax.plot([r["K"] for r in items], [r["mean_rpe_trans"] for r in items],
                marker="o", linestyle="-" if mode == "exact" else "--", label=label)
    ax.set_xlabel("Additional calls per date (K)")
    ax.set_ylabel("Mean translation RPE over all clips")
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_risk_gain_scatter(clips, path):
    """原始侧风险对有符号收益：颜色表示日期，标记表示 H/T。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dates = sorted({str(c["date"]) for c in clips})
    colors = {date: plt.get_cmap("tab10")(i % 10) for i, date in enumerate(dates)}
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for date in dates:
        for action, marker in (("H", "o"), ("T", "^")):
            items = [c for c in clips if str(c["date"]) == date]
            ax.scatter([c[f"risk_{action}"] for c in items],
                       [c[f"gain_{action}"] for c in items],
                       color=colors[date], marker=marker, s=48, alpha=0.8,
                       edgecolors="white", linewidths=0.4, label=f"{date} {action}")
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Original side risk")
    ax.set_ylabel("Signed gain (A - action RPE)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def decision_evidence(clips, budget_rows, sensitivity):
    """按指南第 6 节计算主比较点证据，不把开发集判据包装成录用门槛。"""
    def budget(policy, date="ALL", mode="exact"):
        matches = [r for r in budget_rows if r["policy"] == policy and r["date"] == date
                   and r["K"] == 3 and r["budget_mode"] == mode]
        if len(matches) == 1:
            return matches[0]
        n = sum(r["n_segments"] for r in matches)
        return {"mean_rpe_trans": sum(r["mean_rpe_trans"] * r["n_segments"]
                                      for r in matches) / n}

    def retained(policy, mode="exact"):
        return next(r for r in sensitivity if r["policy"] == policy and r["date"] == "ALL"
                    and r["K"] == 3 and r["budget_mode"] == mode)

    base_row = next(r for r in budget_rows if r["policy"] == "random" and r["date"] == "ALL"
                    and r["K"] == 0 and r["budget_mode"] == "exact")
    baseline = base_row["mean_rpe_trans"]
    random_mean = budget("random")["mean_rpe_trans"]
    oracle_mean = budget("oracle_gain")["mean_rpe_trans"]
    at_most_mean = budget("oracle_gain", mode="at_most")["mean_rpe_trans"]
    exact_reduction = 100.0 * (baseline - oracle_mean) / baseline
    at_most_reduction = 100.0 * (baseline - at_most_mean) / baseline
    space_over_random = 100.0 * (random_mean - oracle_mean) / baseline
    dates = sorted({c["date"] for c in clips})
    better_dates = [d for d in dates if budget("oracle_gain", d)["mean_rpe_trans"]
                    < budget("random", d)["mean_rpe_trans"]]
    random_after = retained("random")["mean_rpe_trans"]
    oracle_after = retained("oracle_gain")["mean_rpe_trans"]
    removed_key = (retained("oracle_gain")["removed_seq"], retained("oracle_gain")["removed_group"],
                   retained("oracle_gain")["removed_stride"], retained("oracle_gain")["removed_base"])
    retained_baseline = float(np.mean([c["A"] for c in clips if clip_key(c) != removed_key]))
    after_reduction = 100.0 * (retained_baseline - oracle_after) / retained_baseline
    after_space_over_random = 100.0 * (random_after - oracle_after) / retained_baseline
    deployable = ("random", "fixed_H", "fixed_T", "fixed_alternate",
                  "low_confidence", "geometry_risk")
    best_deployable = min(deployable, key=lambda p: budget(p)["mean_rpe_trans"])
    mean_gains = {a: float(np.mean([c[f"gain_{a}"] for c in clips]))
                  for a in ("H", "T", "S-H", "S-T")}
    negative_ht = int(sum(c[f"gain_{a}"] < 0 for c in clips for a in ("H", "T")))
    removed = retained("oracle_gain")
    evidence = {
        "main_K": 3,
        "baseline_rpe_trans": baseline,
        "random_rpe_trans": random_mean,
        "oracle_exact_rpe_trans": oracle_mean,
        "oracle_at_most_rpe_trans": at_most_mean,
        "oracle_exact_reduction_pct": exact_reduction,
        "oracle_at_most_reduction_pct": at_most_reduction,
        "space_over_random_pct": space_over_random,
        "dates_oracle_better_than_random": better_dates,
        "n_dates_oracle_better_than_random": len(better_dates),
        "max_gain_removed": {
            "seq": removed["removed_seq"], "group": removed["removed_group"],
            "action": removed["removed_action"], "gain": removed["removed_gain"],
        },
        "after_removal_baseline_rpe_trans": retained_baseline,
        "after_removal_oracle_exact_rpe_trans": oracle_after,
        "after_removal_random_rpe_trans": random_after,
        "after_removal_oracle_reduction_pct": after_reduction,
        "after_removal_space_over_random_pct": after_space_over_random,
        "after_removal_oracle_better_than_random": oracle_after < random_after,
        "mean_signed_gain": mean_gains,
        "negative_H_T_actions": negative_ht,
        "negative_H_T_fraction": negative_ht / (2.0 * len(clips)),
        "H_not_better_than_S_H": mean_gains["H"] <= mean_gains["S-H"],
        "T_not_better_than_S_T": mean_gains["T"] <= mean_gains["S-T"],
        "best_deployable_policy": best_deployable,
        "best_deployable_rpe_trans": budget(best_deployable)["mean_rpe_trans"],
        "gt_risk_rpe_trans": budget("gt_risk")["mean_rpe_trans"],
        "random_p90_marginal_expectation": budget("random")["p90_rpe_trans"],
        "random_p90_assignment_expectation": budget("random")["p90_assignment_expectation"],
        "after_removal_geometry_rpe_trans": retained("geometry_risk")["mean_rpe_trans"],
        "after_removal_geometry_reduction_pct": 100.0 * (
            retained_baseline - retained("geometry_risk")["mean_rpe_trans"]) / retained_baseline,
    }
    label_counts = {"A": 0, "H": 0, "T": 0}
    for clip in clips:
        best = "H" if clip["gain_H"] >= clip["gain_T"] else "T"
        label_counts[best if clip[f"gain_{best}"] > 0 else "A"] += 1
    evidence["best_ht_or_A_counts"] = label_counts
    if (at_most_reduction < 3.0
            or (evidence["H_not_better_than_S_H"] and evidence["T_not_better_than_S_T"])):
        code, text = "pause_selector_new_geometry_action", (
            "暂停训练选择器；先检查目标边方向、视觉重叠与锚点，并用有明确几何依据的新动作替换当前动作。")
    elif exact_reduction < 5.0 or not evidence["after_removal_oracle_better_than_random"]:
        code, text = "expand_mechanism_validation", (
            "补一批不同起点做机制验证，优先排除单次急转、单遮挡或最大收益段支配。")
    elif space_over_random >= 2.0 and len(better_dates) >= 2:
        code, text = "expand_frozen_rule_validation", (
            "达到理想上限的扩样条件；先在分离批次上复核冻结规则，只有仍存在选择空间才训练收益预测器。")
    else:
        code, text = "hold_expand_diagnose_dates", "暂扩样前先核查分日期与随机空间，未达到全部扩样判据。"
    evidence["recommendation_code"] = code
    evidence["recommendation_zh"] = text
    evidence["decision_scope"] = (f"仅 {len(dates)} 个开发日期、{len(group_clips_by_batch(clips))} 批、"
                                  f"{len(clips)} 段的可行性判断，不是顶会录用门槛或盲测结论。")
    return evidence


def run_replay(actions_path, features_path, gains_path, out_dir):
    """运行全部 K 与策略，写出预算、选择、敏感性、消融和失败样本。"""
    clips = load_inputs(actions_path, features_path, gains_path)
    os.makedirs(out_dir, exist_ok=True)
    budget_rows, selection_rows = [], []
    evaluated = {}
    for k in K_VALUES:
        for policy in POLICIES:
            modes = ("exact", "at_most") if policy == "oracle_gain" else ("exact",)
            for mode in modes:
                rows, results = evaluate_policy(clips, policy, k, mode)
                budget_rows.extend(rows)
                evaluated[(policy, mode, k)] = results
                if policy == "random":
                    continue
                for batch in sorted(results):
                    date, batch_id = batch
                    for rank, (key, action) in enumerate(results[batch]["selection"].items()):
                        selection_rows.append({
                            "policy": policy, "date": date, "batch_id": batch_id,
                            "K": k, "budget_mode": mode, "selection_rank": rank,
                            "seq": key[0], "group": key[1],
                            "stride": key[2], "base": key[3], "action": action,
                        })

    removed = global_max_gain_clip(clips)
    sensitivity = []
    for policy in POLICIES:
        modes = ("exact", "at_most") if policy == "oracle_gain" else ("exact",)
        for mode in modes:
            sensitivity.extend(sensitivity_rows(
                clips, evaluated[(policy, mode, 3)], policy, removed, 3, mode,
            ))

    ablations = policy_ablation_rows(clips, 3)
    failures = failure_rows(clips, 3)
    grouped = group_clips_by_batch(clips)
    summary = {
        "task": "W10_cpu_non_learning_budget_replay",
        "K_values": list(K_VALUES),
        "policies": list(POLICIES),
        "n_dates": len({c["date"] for c in clips}),
        "n_batches": len(grouped),
        "n_clips": len(clips),
        "segments_per_batch": 5,
        "batch_key": "(seq, batch_id)；每条路线内按预先确定的时间顺序划分，仅用于预算分组",
        "main_K": 3,
        "timing": TIMING,
        "peak_gpu_mem_mb": 0.0,
        "peak_gpu_mem_note": "0 表示纯 CPU 离线回放未测部署显存，不是部署时显存为零。",
        "random_semantics": {
            "enumeration_count_per_batch": {str(k): comb(5, k) * (2 ** k) for k in K_VALUES},
            "mean": "每批用 combinations+product 精确枚举；ALL 按片段数合并精确均值。",
            "p90_marginal_expectation": "对逐段边际期望 RPE 直接取 P90；ALL 合并全部片段，不按批次平均 P90。",
            "p90_assignment_expectation": "每次完整随机分配先计算全部片段 P90，再对分配取期望；不超过 1000000 种时精确枚举，否则用固定种子 20261223 抽样 100000 次，次数与方法逐行记录。",
            "benefit_harmed": "以每段在每批被执行概率 K/5 及执行后 H/T 各半计算获益/受损期望计数。",
            "sensitivity": "沿用原 K/5 边际概率和原边际期望，删除片段后不重枚举、不重新归一化。",
        },
        "sensitivity_semantics": {
            "removed": removed,
            "rule": "K=3 全局只去掉最大真实收益段；确定性策略复用原选择且空出不补位。",
            "n_calls_retained": "确定性策略为原选择在保留段上的调用数；random 为原边际概率下的期望数。",
        },
        "S_controls_semantics": "S-H/S-T 不参与 H/T 预算回放，仅列全段应用的诊断对照。",
        "S_controls": summarize_s_controls(clips),
        "ablation_semantics": "每批恰好 K=3；随机侧为 H/T 各半的边际期望，真值消融仅作离线诊断；matched_rescale 复用几何选段与选侧但不新增窗口。",
        "policy_ablations_ALL": [r for r in ablations if r["date"] == "ALL"],
        "failure_summary": {
            "n_harmful_H_T_actions": len(failures),
            "n_clips_with_both_H_T_harmed": int(sum(c["gain_H"] < 0 and c["gain_T"] < 0
                                                     for c in clips)),
            "n_geometry_executed_harmful": sum(r["geometry_would_execute"] for r in failures),
        },
    }
    summary["decision"] = decision_evidence(clips, budget_rows, sensitivity)
    _write_csv(os.path.join(out_dir, "budget.csv"), BUDGET_FIELDS, budget_rows)
    _write_csv(os.path.join(out_dir, "selections.csv"), SELECTION_FIELDS, selection_rows)
    _write_csv(os.path.join(out_dir, "sensitivity.csv"), SENSITIVITY_FIELDS, sensitivity)
    _write_csv(os.path.join(out_dir, "policy_ablations.csv"), ABLATION_FIELDS, ablations)
    _write_csv(os.path.join(out_dir, "failure_cases.csv"), FAILURE_FIELDS, failures)
    summary_path = os.path.join(out_dir, "summary.json")
    summary_tmp = summary_path + ".tmp"
    with open(summary_tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(summary_tmp, summary_path)
    plot_budget_curve(budget_rows, os.path.join(out_dir, "budget_curve.png"))
    plot_risk_gain_scatter(clips, os.path.join(out_dir, "risk_gain_scatter.png"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--gains", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    summary = run_replay(args.actions, args.features, args.gains, args.out_dir)
    print(f"完成 {summary['n_clips']} 段纯 CPU 回放，输出目录：{args.out_dir}")


if __name__ == "__main__":
    main()
