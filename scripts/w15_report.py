"""Held-out date comparisons. All truth-based analyses run after frozen.csv is saved."""
from collections import Counter
from itertools import product

import numpy as np

from scripts import w14_report as old
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import identity, check
from scripts.w14_inference import PAID
from scripts.w14_probe import K_VALUES
from scripts.w15_policy import PRIMARY, K, POLICIES, REORDER, DATES, assignment_means


def contrasts(losses, keys):
    """Exact six-date bootstrap of paired differences. No independent-clip assumption."""
    dates = sorted({k[0] for k in keys})
    check(len(dates) == 6, "Expected six validation dates")
    indices = np.array(list(product(range(6), repeat=6)))
    rows = []
    for control in ("A", "uniform_RT", "shuffle", "prior", "token_risk_order", "gain_joint",
                    "gain_external", "selected_RT", "uniform_token", *REORDER):
        d = np.array([losses[PRIMARY][k] - losses[control][k] for k in keys])
        per_date = np.array([d[[i for i, k in enumerate(keys) if k[0] == s]].mean() for s in dates])
        lower, upper = np.percentile(per_date[indices].mean(axis=1), [2.5, 97.5])
        rows.append(dict(control=control, delta=float(d.mean()), lower=float(lower), upper=float(upper),
                         dates_won=int(sum(per_date < -1e-10)), dates_tied=int(sum(abs(per_date) <= 1e-10)),
                         drop_best=float(np.delete(d, d.argmin()).mean()),
                         max_leave_date=float((per_date.sum() - per_date.min()) / 5)))
    return rows


def report(out, groups, labels, choices, spatial, meta):
    batches, plans, metrics = old.evaluate(groups, labels, choices, out, PRIMARY, REORDER)
    keys = sorted(labels)
    check(len(keys) == 60 and len(batches) == 12, "Incorrect validation size")
    selected = plans[PRIMARY, K]
    counts = Counter(selected.values())
    check(counts["A"] == 24 and metrics[PRIMARY, K]["calls"] == 36, "Wrong primary budget")
    losses = {p: {key: labels[key][act]["rpe"] for key, act in plan.items()}
              for (p, k), plan in plans.items() if k == K}
    losses["shuffle"] = {}
    details = []
    for (_, b), batch in batches.items():
        losses["shuffle"].update(assignment_means(batch, selected, labels))
        for key in batch:
            best = min(PAID, key=lambda a: labels[key][a]["rpe"])
            details.append(dict(**identity(key, b), action=selected[key], **spatial[key],
                                gain=losses["A"][key]-losses[PRIMARY][key], best_paid=best,
                                **{p: table[key] for p, table in losses.items()}))
    write_table(out / "paired.csv", details)
    comparisons = contrasts(losses, keys)
    write_table(out / "contrasts.csv", comparisons)
    random = old.random_mean(labels, PAID, K)

    def avg(name, subset):
        return float(np.mean([losses[name][key] for key in subset]))

    lines = ["# ReViT W15 跨日期验证", "",
             f"- 提交 {meta['commit']}，输出 {out}",
             f"- W14 复核 {meta['history']['replay']}，新日期 6 个，共 60 段，12 批。",
             f"- 候选推理前冻结的决策 SHA256 为 {meta['frozen_sha256']}。",
             f"- {meta['gpu']}，PyTorch {meta['torch']}，峰值分配 {meta['peak_mib']:.1f} MiB。"
             f"穷举 540 窗，复用 {meta['reused']} 窗，含决策和缓存的循环用时 {meta['wall_sec']:.1f} 秒。",
             "- 主方法 gain_token 每批 3 次，180 个基础窗加 36 个额外窗。预设比较为 uniform_RT 与 A。",
             "", "## 主预算下的误差", "",
             "|方法|额外窗|平移 m|P90 m|固定尺度 m|ATE m|旋转 °|获益|受损|最差收益 m|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("A", *POLICIES, "matched_scale", "true_risk_D", "oracle_free", "oracle_D",
                 "oracle_R", "oracle_DR", "oracle_all", "oracle_skip"):
        m = metrics[name, K]
        vals = [f"{m[v]:.6f}" for v in ("mean", "p90", "fixed", "ate", "rot")]
        lines.append("|" + "|".join([name, str(m["calls"]), *vals, str(m["helped"]),
                                     str(m["harmed"]), f"{m['worst']:.6f}"]) + "|")
    lines += ["", "主方法分配为 " + "，".join(f"{a} {counts[a]}" for a in ("A", *PAID)) + "。",
              f"六动作均匀随机期望 {random:.6f} m，批内保留动作次数随机打乱的期望 "
              f"{avg('shuffle', keys):.6f} m。true_risk_D 和 oracle 使用真值，仅作诊断。",
              "reorder 系列用替换后的三个输入窗重新融合整段，无额外调用。全量循环用时不代表部署速度。",
              "", "## 主方法减对照，平移 RPE 差值 m，负值有利", "",
              "|对照|均值|日期重采样 95% 区间|日期胜/平/负|去最有利一段|去最有利一天|",
              "|---|---:|---|---|---:|---:|"]
    for r in comparisons:
        w, t = r["dates_won"], r["dates_tied"]
        lines.append(f"|{r['control']}|{r['delta']:.6f}|[{r['lower']:.6f}, {r['upper']:.6f}]|"
                     f"{w}/{t}/{6-w-t}|{r['drop_best']:.6f}|{r['max_leave_date']:.6f}|")
    lines += ["", "各比较分别剔除最有利的一个配对或日期，保持原决策。仅 6 个日期，"
              "日期重采样区间仅描述不确定性。shuffle 取每批原动作含 A 的均匀排列期望。",
              "", "## 每日期平移 RPE 与地点重叠", "",
              "|日期|A|主方法|uniform_RT|shuffle|token_risk_order|gain_joint|reorder_both|"
              "距训练节点 ≤25 m|路径 <1 m 段数|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    dates = {}
    for s in DATES:
        sub = [k for k in keys if k[0] == s]
        dates[s] = {n: avg(n, sub) for n in losses}
        vals = [f"{dates[s][n]:.6f}" for n in
                ("A", PRIMARY, "uniform_RT", "shuffle", "token_risk_order", "gain_joint", "reorder_both")]
        near = sum(spatial[k]["nodes_within_25m"] for k in sub)
        still = sum(spatial[k]["path_m"] < 1 for k in sub)
        lines.append("|" + "|".join([s, *vals, f"{near}/120", str(still)]) + "|")
    lines += ["", "以每段 12 个节点的平面坐标对照 W14 的 360 个节点。相距较远不能证明道路独立。"
              "近静止段保留在主表中。", "", "## 预算曲线，均值 m", "",
              "|策略|K=0|K=1|K=2|K=3|K=5|", "|---|---:|---:|---:|---:|---:|"]
    for name in (PRIMARY, "uniform_RT", "prior", "token_risk_order", "selected_RT",
                 "uniform_token", "gain_joint", "gain_external", "oracle_all"):
        lines.append("|" + name + "|" + "|".join(f"{metrics[name,k]['mean']:.6f}" for k in K_VALUES) + "|")
    lines += ["", "## 主方法付费动作，按收益从低到高", "",
              "|日期|起点|动作|实际收益 m|固定 R-T 收益 m|同段最优付费动作|最优收益 m|",
              "|---|---:|---|---:|---:|---|---:|"]
    for r in sorted(details, key=lambda x: x["gain"]):
        if r["action"] in PAID:
            key = (r["seq"], r["group"], r["stride"], r["base"])
            lines.append(f"|{key[0]}|{key[3]}|{r['action']}|{r['gain']:.6f}|"
                         f"{r['A']-labels[key]['R-T']['rpe']:.6f}|{r['best_paid']}|"
                         f"{r['A']-labels[key][r['best_paid']]['rpe']:.6f}|")
    lines += ["", "## 附录 · W14 已见开发段的事后复查（不合并到 W15）", "",
              "|日期|token m|token − A|去 token 最佳段后差值|uniform_RT m|shuffle m|",
              "|---|---:|---:|---:|---:|---:|"]
    for r in meta["history"]["token_audit"]:
        lines.append(f"|{r['date']}|{r['token']:.6f}|{r['delta']:.6f}|{r['drop_best']:.6f}|"
                     f"{r['uniform_RT']:.6f}|{r['shuffle']:.6f}|")
    atomic_json(out / "summary.json", dict(primary=PRIMARY, k=K, counts=dict(counts),
                                           metrics=list(metrics.values()), comparisons=comparisons,
                                           dates=dates, random_mean=random, shuffle_mean=avg("shuffle", keys)))
    (out / "W15_RESULT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
