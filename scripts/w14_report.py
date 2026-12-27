"""W14 fixed-budget summaries. Truth-based diagnostics are isolated from cross-fitting."""
from collections import Counter

import numpy as np

from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table, NEW_SEQS, SIDES
from scripts.w13_server import identity, check
from scripts.w14_inference import PAID, FREE
from scripts.w14_probe import PRIMARY, POLICIES, K_VALUES


def oracle(batch, labels, actions, k, skip=False):
    """Offline diagnostic only. One action per clip, with optional abstention."""
    ranked = []
    for key in batch:
        table = labels[key]
        best = min(actions, key=lambda a: table[a]["rpe"])
        gain = table["A"]["rpe"] - table[best]["rpe"]
        if not skip or gain > 0:
            ranked.append((-gain, key, best))
    return {key: a for _, key, a in sorted(ranked)[:k]}


def true_risk_d(batch, labels, k):
    """Diagnostic for D only. No action outcome is used in this ranking."""
    ranked = []
    for key in batch:
        a = labels[key]["A"]
        side = max(SIDES, key=lambda s: a["risk_" + s])
        ranked.append((-a["risk_" + side], key, "D-" + side))
    return {key: act for _, key, act in sorted(ranked)[:k]}


def random_mean(labels, actions, k):
    """Exact expected mean with uniform sampling without replacement, then uniform actions."""
    return float(np.mean([(1 - k/5) * t["A"]["rpe"] + k/5 * np.mean([t[a]["rpe"] for a in actions])
                          for t in labels.values()]))


def evaluate(groups, labels, decisions, out, primary=PRIMARY, zero_cost=()):
    batches = {pair: [c["key"] for c in items] for pair, items in groups.items()}
    ids = {key: b for (_, b), batch in batches.items() for key in batch}
    plans = dict(decisions)
    for k in K_VALUES:
        plans["A", k] = dict.fromkeys(labels, "A")
        plans["matched_scale", k] = {key: "S-" + a[-1] if a != "A" else "A"
                                     for key, a in plans[primary, k].items()}
        plans["true_risk_D", k] = dict.fromkeys(labels, "A")
        for batch in batches.values():
            plans["true_risk_D", k].update(true_risk_d(batch, labels, k))
        for name, options in (("oracle_D", PAID[:2]), ("oracle_R", PAID[2:4]),
                              ("oracle_DR", PAID[4:]), ("oracle_all", PAID),
                              ("oracle_skip", PAID), ("oracle_free", FREE)):
            chosen = {}
            for batch in batches.values():
                pick = oracle(batch, labels, options, k, name in ("oracle_skip", "oracle_free"))
                chosen.update({key: pick.get(key, "A") for key in batch})
            plans[name, k] = chosen
    metrics, detail = {}, []
    for (name, k), plan in plans.items():
        check(plan.keys() == labels.keys(), "Missing policy choices")
        calls = sum(a in PAID for a in plan.values())
        if name in zero_cost:
            check(calls == 0, "Unexpected paid call in zero-cost plan")
        elif name not in ("joint_skip", "oracle_skip", "A", "oracle_free", "matched_scale"):
            check(calls == k * len(batches), "Wrong number of calls")
        values = []
        for key, act in plan.items():
            r = labels[key][act]
            gain = labels[key]["A"]["rpe"] - r["rpe"]
            detail.append(dict(**identity(key, ids[key]), policy=name, budget=k,
                               action=act, gain=gain, rpe=r["rpe"]))
            values.append([r["rpe"], r["ate"], r["rot"], r["fixed"], gain])
        loss, ate, rot, fixed, gains = np.array(values).T
        metrics[name, k] = dict(policy=name, budget=k, calls=calls, mean=float(loss.mean()),
                                p90=float(np.percentile(loss, 90)), ate=float(ate.mean()),
                                rot=float(rot.mean()), fixed=float(fixed.mean()),
                                helped=int(sum(gains > 0)), harmed=int(sum(gains < 0)),
                                worst=float(gains.min()))
    write_table(out / "decisions.csv", detail)
    write_table(out / "budgets.csv", list(metrics.values()))
    return batches, plans, metrics


def report(out, groups, labels, decisions, meta):
    batches, plans, metrics = evaluate(groups, labels, decisions, out)
    keys = sorted(labels)

    def mean(name, subset):
        return float(np.mean([labels[i][plans[name, 3][i]]["rpe"] for i in subset]))

    lines = ["# ReViT W14 动作收益与内部特征实验", "",
             f"- 提交：{meta['commit']}", f"- 输出：{out}",
             f"- GPU：{meta['gpu']}，PyTorch {meta['torch']}，本次峰值分配 {meta['peak_mib']:.1f} MiB",
             f"- 穷举 270 窗，本次复用 {meta['reused']} 窗，推理循环 {meta['wall_sec']:.2f} 秒。"
             "不据此推算部署速度。",
             "- 两个开发日期交叉验证，每折训练 15 段，验证 15 段。主方法 gain_joint，主预算 K=3。",
             "", "## 每批 3 次补窗的结果", "",
             "|方法|实际调用|平移 m|P90 m|固定尺度 m|ATE m|旋转 °|获益|受损|最差收益 m|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("A", *POLICIES, "matched_scale", "true_risk_D", "oracle_D", "oracle_R", "oracle_DR",
                 "oracle_all", "oracle_skip", "oracle_free"):
        m = metrics[name, 3]
        vals = [f"{m[v]:.6f}" for v in ("mean", "p90", "fixed", "ate", "rot")]
        lines.append("|" + "|".join([name, str(m["calls"]), *vals, str(m["helped"]),
                                     str(m["harmed"]), f"{m['worst']:.6f}"]) + "|")
    counts = Counter(plans[PRIMARY, 3].values())
    random = {name: random_mean(labels, options, 3)
              for name, options in (("D", PAID[:2]), ("all", PAID))}
    lines += ["", f"随机选段和动作的精确期望，限 D 为 {random['D']:.6f} m，"
              f"六动作全开为 {random['all']:.6f} m。",
              "true_risk_D 按真值误差选段选侧。oracle_D 按 D 的实际收益选段选侧。两者仅供诊断。",
              "", "主方法动作次数（A 为未调用）：" +
              "，".join(f"{a} {counts[a]}" for a in ("A", *PAID)) + "。",
              "", "## 主方法减去对照，负值有利，单位 m", "",
              "|对照|全体|11 月 26 日|12 月 1 日|去主方法最佳段|批胜/平/负|",
              "|---|---:|---:|---:|---:|---|"]
    removed = max(keys, key=lambda i: labels[i]["A"]["rpe"]-labels[i][plans[PRIMARY, 3][i]]["rpe"])
    subsets = [keys] + [[i for i in keys if i[0] == d] for d in NEW_SEQS] + [[i for i in keys if i != removed]]
    for name in ("A", "uniform_T", "prior", "risk_joint", "risk_order", "risk_D", "gain_D",
                 "gain_external", "gain_token", "matched_scale", "oracle_all"):
        vals = [f"{mean(PRIMARY, sub)-mean(name, sub):.6f}" for sub in subsets]
        diff = np.array([mean(PRIMARY, sub)-mean(name, sub) for sub in batches.values()])
        wtl = f"{sum(diff < -1e-10)}/{sum(abs(diff) <= 1e-10)}/{sum(diff > 1e-10)}"
        lines.append("|" + "|".join([name, *vals, wtl]) + "|")
    lines += ["", f"剔除键 {removed}，保持原分配，不补位。",
              "", "## 逐批平移 RPE，单位 m", "",
              "|日期|批|A|主方法|仅外部特征|按风险排序|固定尾端|risk_D|gain_D|原动作上限|扩展上限|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (seq, b), subset in batches.items():
        vals = [f"{mean(n, subset):.6f}" for n in
                ("A", PRIMARY, "gain_external", "risk_order", "uniform_T",
                 "risk_D", "gain_D", "oracle_D", "oracle_all")]
        lines.append("|" + "|".join([seq, str(b), *vals]) + "|")
    lines += ["", "## 同侧成对干预，正值表示新动作改善", "",
              "|侧别|原 → 新|平均收益 m|中位收益 m|改善段数 / 30|",
              "|---|---|---:|---:|---:|"]
    for side in SIDES:
        for old, new in (("S", "R"), ("D", "DR"), ("R", "DR"), ("S", "D")):
            delta = np.array([t[old+"-"+side]["rpe"] - t[new+"-"+side]["rpe"]
                              for t in labels.values()])
            lines.append(f"|{side}|{old} → {new}|{delta.mean():.6f}|{np.median(delta):.6f}|"
                         f"{sum(delta > 0)}|")
    lines += ["", "## 预算曲线，平移 RPE 均值 m", "",
              "|策略|K=0|K=1|K=2|K=3|K=5|", "|---|---:|---:|---:|---:|---:|"]
    for name in ("uniform_T", "prior", "risk_D", "gain_D", "risk_order", "gain_external",
                 PRIMARY, "joint_skip", "oracle_D", "oracle_all"):
        lines.append("|" + name + "|" + "|".join(f"{metrics[name,k]['mean']:.6f}" for k in K_VALUES) + "|")
    lines += ["", "## 主方法付费动作，按实际收益升序", "",
              "|日期|起点|动作|收益 m|同段最优动作|最优收益 m|",
              "|---|---:|---|---:|---|---:|"]
    paid = []
    for key, name in plans[PRIMARY, 3].items():
        if name in PAID:
            t = labels[key]
            best = min(PAID, key=lambda a: t[a]["rpe"])
            paid.append((t["A"]["rpe"]-t[name]["rpe"], key, name, best, t["A"]["rpe"]-t[best]["rpe"]))
    for gain, key, name, best, top in sorted(paid):
        lines.append(f"|{key[0]}|{key[3]}|{name}|{gain:.6f}|{best}|{top:.6f}|")
    lines += ["", "本轮为已知样本上的开发诊断。oracle 使用真值，不是可部署的策略。"
              "原动作上限和扩展上限的差距不代表学习策略可以获得相同收益。"]
    atomic_json(out / "summary.json", dict(primary=PRIMARY, removed=removed, counts=dict(counts),
                                           random_mean_k3=random, metrics=list(metrics.values())))
    (out / "W14_RESULT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
