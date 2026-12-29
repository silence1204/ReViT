"""Post-freeze W30 scorecard. Keep fixed offset, location and event assignment distinct."""
from itertools import permutations

import numpy as np

from scripts import w23_pairs as pairs
from scripts import w30_transfer as t
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w17_report import long_metrics, table, translation_targets
from scripts.w21_report import percent
from scripts.w23_report import contrast
from scripts.w23_server import read_json
from scripts.w24_report import robust
from scripts.w26_report import assignment
from scripts.w29_report import restart

PAIRS = {
    "original": ("raw", "typical"),
    "matched": ("raw", "fixed"),
    "old_center": ("centered", "dev_gt"),
    "residual": ("recenter", "dev_gt"),
    "vs_native": ("recenter", "dense.native"),
    "vs_full": ("recenter", "dense.full"),
    "vs_hard": ("recenter", "hard"),
    "constant_native": ("dev_gt", "dense.native"),
    "constant_full": ("dev_gt", "dense.full"),
    "constant_even": ("dev_gt", "even.dev_gt"),
    "constant_dense": ("dev_gt", "dense.dev_gt"),
    "constant_hard": ("dev_gt", "hard"),
    "typical_hard": ("typical", "hard"),
    "compressed": ("hard", "full"),
    "uncompressed": ("dense.hard", "dense.full")
}
# Published W29 means for the inspected W26 batch. Never apply to the new times.
REFERENCE = {
    "stop": (.684596, .652275, .557968, .550859, .524240, .814353),
    "slow": (1.368325, 1.313993, 1.259512, 1.245315, 1.272499, 1.412231)
}


def match(costs, dates):
    """One-to-one donor permutations, including fixed points, conditional on valid triggers."""
    r = assignment(costs, dates)
    if r is None:
        return None
    n = len(dates)
    rng = np.random.RandomState(30)
    if n <= 8:
        perms = np.array(list(permutations(range(n))))
    else:
        perms = np.argsort(rng.rand(20000, n), axis=1)
    averages = costs[np.arange(n), perms].mean(axis=1)
    count = int((averages <= r["own"] + 1e-10).sum())
    exact = n <= 8
    r.update(p=count/len(perms) if exact else (1+count)/(1+len(perms)), exact=exact,
             permutations=len(perms), shuffled=float(averages.mean()))
    return r


def score(clips, truth, z, events):
    rows, matrices = [], {}
    for kind in ("stop", "slow"):
        group = sorted((c for c in clips if c["kind"] == kind), key=lambda c: c["seq"])
        if not group:
            continue
        active = [c for c in group if events[c["clip"], "motion"]["amounts"]["target"] is not None]
        days = [c["seq"] for c in active]
        costs = {m: [] for m in t.DONORS}
        for c in group:
            s, name = c["seq"], c["clip"]
            gt, ids = truth[s], pairs.nodes(c["start"])
            gold = translation_targets(gt, ids)
            lengths = np.convolve(np.linalg.norm(gold, axis=1), np.ones(7), "valid")[::2]
            check(np.flatnonzero(lengths < 1.).tolist() ==
                  (list(range(c["left"]+1, c["right"])) if kind == "stop" else []), "W30 GT mask mismatch")
            q = events[name, "motion"]["amounts"]["target"]
            for m in t.METHODS:
                stream, method = t.ARCHIVE.get(m, ("motion", m))
                d = events[name, stream]
                extra = (method == "native" and d["native"] is not None) or (
                    method in ("raw", "centered", "recenter") and d["target"] is not None)
                edges = z[name + "_" + m]
                r = long_metrics(edges, gt, ids)
                if kind == "stop":
                    r.update(restart(r["scale"]*edges[:, :3, 3], gold, c["left"], c["right"]))
                else:
                    r.update(rest=None, gt_rest=None, signed=None, jump=None, moving=None)
                rows.append(dict(clip=name, seq=s, kind=kind, method=m, q=q, triggered=int(events[name, "motion"]["target"] is not None),
                                 windows=d["base_windows"] + int(extra), **r))
                if m in costs and q is not None:
                    check(np.array_equal(z[f"{name}_swap_{m}_{name}"], edges), "Wrong swap diagonal")
                    costs[m].append([long_metrics(z[f"{name}_swap_{m}_{other['clip']}"], gt, ids)["rpe"]
                                     for other in active])
        matrices[kind] = dict(dates=days, costs=costs)
    return rows, matrices


def summarize(rows, matrix):
    dates = sorted({r["seq"] for r in rows})
    by = {(r["seq"], r["method"]): r for r in rows}
    valid = matrix["dates"]
    triggered = [s for s in dates if by[s, "dev_gt"]["triggered"]]
    check(len(by) == len(rows) == len(dates)*len(t.METHODS), "Incomplete W30 group")

    def v(m, field="rpe", days=dates):
        return np.array([by[s, m][field] for s in days])

    fields = ("rpe", "ate", "length_rpe", "edge_p90", "windows")
    stop = rows[0]["kind"] == "stop"
    if stop:
        fields += ("jump", "moving")
    stats = {m: {f: float(v(m, f).mean()) for f in fields} for m in t.METHODS}
    tests = {}
    for key, (a, b) in PAIRS.items():
        r = tests[key] = contrast(v(a), v(b), dates)
        r["active"] = contrast(v(a, days=valid), v(b, days=valid), valid) if valid else None
        r["triggered"] = contrast(v(a, days=triggered), v(b, days=triggered), triggered) if triggered else None
        if stop:
            r["jump"] = contrast(v(a, "jump"), v(b, "jump"), dates)
    tests["interaction"] = contrast(v("hard") - v("full"), v("dense.hard") - v("dense.full"), dates)
    tests["interaction"]["relative"] = None
    n = len(valid)
    exchange = {m: match(np.asarray(c).reshape(n, n), valid) for m, c in matrix["costs"].items()}
    return dict(n=len(dates), triggered=len(triggered), valid=n, stats=stats, tests=tests, exchange=exchange)


def safe(r):
    return r["relative"] is not None and r["relative"] <= .02 and r["worst"] <= .10


def fixed_checks(stop, slow):
    eligible = bool(stop and stop["n"] >= 5 and stop["triggered"] >= 5)
    return dict(coverage=eligible,
                cheaper=bool(stop and slow and all(
                    group["stats"]["dev_gt"]["windows"] < group["stats"]["dense.native"]["windows"]
                    for group in (stop, slow))),
                transfer=eligible and all(robust(stop["tests"][k]) for k in
                                          ("constant_native", "constant_hard", "constant_even")),
                risk=bool(slow and slow["n"] >= 5 and all(
                    safe(r) and (not r.get("triggered") or safe(r["triggered"]))
                    for r in (slow["tests"][k] for k in ("constant_native", "constant_full", "constant_hard")))))


def checks(stop, slow):
    ok = bool(stop and stop["n"] >= 5 and stop["valid"] >= .8*stop["n"] and stop["valid"] >= 5)
    metrics = stop["tests"] if stop else {}

    def risk(key):
        r = slow["tests"][key]
        return safe(r) and (not r.get("triggered") or safe(r["triggered"]))

    return dict(coverage=ok, assignment=ok and all(
        robust(stop["exchange"][m]) for m in t.DONORS),
        residual=ok and robust(metrics["residual"]) and 3*metrics["residual"]["wins"] >= 2*stop["n"],
        uncalibrated=ok and robust(metrics["matched"]) and robust(metrics["original"]),
        strong=ok and robust(metrics["vs_native"]),
        risk=bool(slow and slow["n"] >= 5 and all(risk(m)
                  for m in ("residual", "vs_full", "vs_hard", "vs_native"))))


def generate(out, meta, clips, truth):
    events = {(e["clip"], e["stream"]): e for e in read_json(out / "events.json")}
    with np.load(out / "predictions.npz", allow_pickle=False) as z:
        rows, matrices = score(clips, truth, z, events)
    summary = dict(batch=meta["batch"], max_replay_error=meta["max_replay_error"])
    for kind, matrix in matrices.items():
        g = summary[kind] = summarize([r for r in rows if r["kind"] == kind], matrix)
        if meta["batch"] == "W26":
            methods = ("raw", "typical", "centered", "dev_gt", "dense.native", "full")
            check(g["n"] == 11 and np.allclose([g["stats"][m]["rpe"] for m in methods],
                  REFERENCE[kind], atol=1e-6, rtol=0.), "W29 published means mismatch")
    summary["checks"] = checks(summary.get("stop"), summary.get("slow"))
    summary["candidate"] = meta["batch"] == "W28" and all(summary["checks"].values())
    summary["fixed_checks"] = fixed_checks(summary.get("stop"), summary.get("slow"))
    summary["fixed_candidate"] = meta["batch"] == "W28" and all(summary["fixed_checks"].values())
    atomic_json(out / "exchange.json", matrices)
    write_table(out / "tracks.csv", rows)
    atomic_json(out / "summary.json", summary)
    lines = describe(out, meta, rows, summary)
    (out / "W30_RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def describe(out, meta, rows, summary):
    diagnostic = meta["batch"] == "W26"
    verdict = "回顾性诊断，W29 回传表格中的十二个均值已复核。" if diagnostic else "历史日期的新时间段。"
    verdict += "可进入独立路线复验。" if summary["candidate"] else "额外查询的证据不足。"
    verdict += " 固定补偿可进入独立路线复验。" if summary["fixed_candidate"] else " 固定补偿的证据不足。"
    lines = ["# ReViT W30 固定补偿与跨日互换", "", verdict, "",
             f"- 提交 {meta['commit']}，上游 W29 {meta['source_commit']}，来源 {meta['batch']}，共 {meta['count']} 条",
             f"- 输入 {meta['source']}，预测 SHA-256 {meta['source_files']['predictions.npz']}",
             f"- 只读 {meta['windows']} 个基础窗，新增推理 0，六种重建最大绝对差 {meta['max_replay_error']:.3g}",
             f"- 输出 {out}，冻结预测 SHA-256 {meta['frozen']['predictions.npz']}",
             "- 查询筛选 " + "，".join(f"{k}={'通过' if v else '未通过'}" for k, v in summary["checks"].items()),
             "- 固定补偿筛选 " + "，".join(f"{k}={'通过' if v else '未通过'}" for k, v in summary["fixed_checks"].items()),
             "", "无前缀均用 motion。fixed 取 W26 的 16 个有效查询均值 0.0631878125，typical 取 W25 的 0.087757。"
             "dev_gt 用开发真值常数 0.1477955。raw 是原查询 q，centered 和 recenter 分别在 dev_gt 上加 q 减 typical、q 减 fixed。"
             "窗数为推理时名义成本。误差按原 60 个时刻每片段一次 Sim(3) 对齐。",
             "", "差值为前者减后者。去优删掉最有利日期。区间按日期成对重采样 2 万次。"
             "互换只统计同组有效日期，去一天同时去掉对应行和列，报告剩余差值的最大值。"
             "置换比例按一一分配且允许原位计算，含平局。日期可能同地点，仅作描述。"]
    for kind, label in (("stop", "停车"), ("slow", "低速")):
        g = summary.get(kind)
        lines += ["", f"## {label}", ""]
        if not g:
            lines.append("没有该组片段，证据不足。")
            continue
        lines += [f"{g['n']} 日，motion 触发 {g['triggered']} 日，测量有效 {g['valid']} 日。"]
        lines += table("方法|平移 RPE (m)|ATE (m)|路长 RPE|边 p90|平均窗数|尺度跳变|段外 RPE",
                       [[m] + [r.get(k) for k in ("rpe", "ate", "length_rpe", "edge_p90", "windows", "jump", "moving")]
                        for m, r in g["stats"].items()])
        contrasts = []
        for key, r in g["tests"].items():
            name = "删帧后与删帧前的 hard − full 之差" if key == "interaction" else " − ".join(PAIRS[key])
            contrasts.append([name, r["delta"], percent(r["relative"]), r["wins"], r["drop"], r["lower"],
                              r["upper"], r["worst"], r["worst_date"], (r.get("active") or {}).get("delta"),
                              (r.get("triggered") or {}).get("worst"), r.get("jump", {}).get("delta")])
        lines += table("平移 RPE 比较|均差|相对差|胜日|去优|95% 下|95% 上|最差|最差日期|有效日差|触发最差|跳变差", contrasts)
        swap = []
        for m, r in g["exchange"].items():
            if r:
                swap.append([m, r["own"], r["other"], r["delta"], r["wins"], r["drop"], r["shuffled"], r["p"],
                             ("枚举 " if r["exact"] else "抽样 ") + str(r["permutations"])])
        if swap:
            lines += table("互换|自身|异日均值|差|胜日|去一最差|置换均值|不高于自身的比例|置换数", swap)
        else:
            lines += ["", "互换少于两个有效日，证据不足。"]
        by = {(r["seq"], r["method"]): r for r in rows if r["kind"] == kind}
        columns = ("dense.native", "full", "hard", "typical", "fixed", "raw", "dev_gt", "centered", "recenter")
        lines += table("日期|片段|q|" + "|".join(columns),
                       [[s, by[s, "raw"]["clip"], by[s, "raw"]["q"]] + [by[s, m]["rpe"] for m in columns]
                        for s in sorted({s for s, _ in by})])
    return lines
