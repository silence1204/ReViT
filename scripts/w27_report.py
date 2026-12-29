"""Score frozen W27 predictions, then run a separate retrospective grouped analysis."""
import numpy as np

from scripts import w23_pairs as p
from scripts import w25_bridge as bridge
from scripts import w26_transfer as t
from scripts import w27_calibration as cal
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w17_report import table
from scripts.w21_report import percent
from scripts.w23_report import contrast, site_balance
from scripts.w23_server import read_json
from scripts.w24_report import by_site, robust
from scripts.w26_report import assignment, evaluate

FIELDS = ("rpe", "ate", "length_rpe", "edge_p90", "gap", "wide", "sides")
PAIRS = (("guarded", "guard_gt"), ("centered", "dev_gt"), ("guarded", "dev_gt"),
         ("guarded", "guard_raw"), ("guarded", "centered"), ("guarded", "forward"),
         ("guarded", "hard"), ("guarded", "full"), ("guarded", "hard_chain"),
         ("guarded", "one_depth"), ("guard_gt", "dev_gt"), ("guard_raw", "forward"))


def check_history(dev, metrics, observations):
    expected = {"hard": .963309, "forward": .704472}
    for name, value in expected.items():
        scores = [r["rpe"] for r in dev if r["method"] == name]
        check(abs(np.mean(scores) - value) < 1e-6, f"Changed W25 {name}")
    fit = cal.fit_outside(observations, [])
    check(abs(fit["constant"] - t.DEV_GT) < 5.1e-7 and abs(fit["typical"] - t.FIXED) < 5.1e-7,
          "Changed W25 calibration")
    for k, values in (("stop", (1.024895, .629526, .588858)), ("slow", (1.495689, 1.286628, 1.302003))):
        check(np.allclose([metrics[k][m]["rpe"] for m in ("hard", "forward", "dev_gt")],
                          values, rtol=0, atol=1e-6), f"Changed W26 {k}")
    print("W27 historical means OK", flush=True)


def score(clips, records, truth, saved=None):
    rows, stops, xy, obs = [], {}, {}, {}
    for c in clips:
        key, seq = c["clip"], c["seq"]
        stop = c["kind"] == "stop"
        if saved is None and not stop:
            continue
        track, e = records[key]
        ident = dict(clip=key, seq=seq, kind=c["kind"], mode="s3")
        if stop:
            check(e["forward"] is not None, "Missing historical stop query")
            pos = truth[seq][list(p.nodes(c["start"])), :3, 3]
            xy[seq] = t.center(pos, c["left"], c["right"])
            stops[seq] = (c, track, e)
        methods = ("hard", "forward", "gate", "full") if saved is None else cal.METHODS
        for name in methods:
            data, prefix = (saved, key + "_") if name in cal.NEW else (track, "")
            x, edges = (data[prefix + name + suffix] for suffix in ("_x", "_edges"))
            if name in cal.NEW:
                d = cal.offsets(e, e["forward"])[name]
                scale, fused = bridge.render(track, e["a"], e["b"], d)
                check(np.array_equal(scale, x) and np.array_equal(fused, edges), "W27 frozen replay mismatch")
            m = evaluate(track, x, edges, c, truth[seq])
            if stop and name == "hard":
                obs[seq] = (m["sides"], e["forward"])
            rows.append(dict(**ident, method=name, **m))
    return rows, stops, xy, obs


def simulate(record, truth, amount):
    clip, track, event = record
    x, edges = bridge.render(track, event["a"], event["b"], amount)
    return evaluate(track, x, edges, clip, truth[clip["seq"]])


def exchange(stops, truth, scores):
    """Exchange only the event residual, with common bias and recipient geometry fixed."""
    dates = sorted(stops)
    keep = [i for i, s in enumerate(dates) if stops[s][2]["keep"]]
    matrix = np.zeros((len(dates), len(dates)))
    rows = []
    for i, seq in enumerate(dates):
        for j, donor in enumerate(dates):
            event = stops[donor][2]
            d = cal.offsets(event, event["forward"])["centered"]
            m = simulate(stops[seq], truth, d)
            matrix[i, j] = m["rpe"]
            rows.append(dict(recipient=seq, donor=donor, correction=d, rpe=m["rpe"], wide=m["wide"]))
        for name in (("centered", "guarded") if i in keep else ("centered",)):
            check(abs(matrix[i, i] - scores[seq, "stop", name]["rpe"]) < 1e-8, "Exchange diagonal mismatch")
    matches = dict(centered=assignment(matrix, dates),
                   guarded=assignment(matrix[np.ix_(keep, keep)], [dates[i] for i in keep]))
    return rows, matches


def hold_out(groups, stops, obs, truth):
    """Each test location contributes one group mean, regardless of repeated visits."""
    folds, rows = [], []
    for group_id, test in enumerate(groups, 1):
        fit = cal.fit_outside(obs, test)
        folds.append(dict(group=group_id, test=test, **fit))
        for s in test:
            e = stops[s][2]
            d = cal.offsets(e, e["forward"], fit["constant"], fit["typical"])
            row = dict(seq=s, group=group_id, keep=int(e["keep"]))
            for name in ("constant", "centered", "guard_gt", "guarded"):
                amount = fit["constant"] if name == "constant" else d[name]
                m = simulate(stops[s], truth, amount)
                row[name], row[name + "_wide"] = m["rpe"], m["wide"]
            rows.append(row)
    result = {}
    for m, baseline in (("guarded", "guard_gt"), ("centered", "constant")):
        result[m] = {}
        for field, suffix in (("rpe", ""), ("wide", "_wide")):
            def means(method):
                return np.array([np.mean([r[method + suffix] for r in rows if r["group"] == i])
                                 for i in range(1, len(groups) + 1)])
            result[m][field] = contrast(means(m), means(baseline), [g[0] for g in groups])
    return folds, rows, result


def summarize(clips, records, scores, groups):
    dates = sorted({c["seq"] for c in clips})
    labels = {(c["seq"], c["kind"]): c for c in clips}
    fresh = [s for s in dates if labels[s, "stop"]["fresh"]]
    counts, metrics, tests = {}, {}, {}
    for k in t.KINDS:
        events = {s: records[labels[s, k]["clip"]][1] for s in dates}
        active = [s for s in dates if events[s]["forward"] is not None]
        kept = [s for s in active if events[s]["keep"]]
        covered = [s for s in kept if events[s]["a"] <= labels[s, k]["left"]
                   and events[s]["b"] >= labels[s, k]["right"]]
        counts[k] = dict(active=len(active), kept=len(kept), covered=len(covered))

        def values(m, field, subset):
            return np.array([scores[s, k, m][field] for s in subset])

        metrics[k] = {m: {f: float(values(m, f, dates).mean()) for f in FIELDS} for m in cal.METHODS}
        tests[k] = {}
        for method, base in PAIRS:
            def compare(subset, field="rpe"):
                if not subset:
                    return None
                return contrast(values(method, field, subset), values(base, field, subset), subset)

            r = tests[k][method + "-" + base] = compare(dates)
            r.update(wide=compare(dates, "wide"), gap=compare(dates, "gap"),
                     active=compare(active), kept=compare(kept))
            if k == "stop":
                r["site"] = by_site(values(method, "rpe", dates) - values(base, "rpe", dates), dates, groups)
                r["fresh"] = compare(fresh)
    return dict(dates=len(dates), counts=counts, metrics=metrics, tests=tests, groups=groups, fresh=fresh)


def checks(result):
    n = result["dates"]
    counts = result["counts"]
    stop, slow = result["tests"]["stop"], result["tests"]["slow"]
    scores = result["metrics"]["stop"]
    matched = result["matches"]["guarded"]

    def lowers(d):
        return d is not None and robust(d) and robust(d["wide"])

    def protects(d):
        return d is not None and d["relative"] is not None and d["relative"] <= .02 and d["worst"] <= .10

    def accuracy(m):
        r = stop["guarded-" + m]
        return (robust(r) and r["relative"] is not None and r["relative"] <= -.05 and 3 * r["wins"] >= 2 * n
                and all(scores["guarded"][f] <= scores[m][f] for f in ("ate", "length_rpe")))

    wide = stop["guarded-hard"]["wide"]
    out = dict(
        coverage=n >= 8 and counts["stop"]["covered"] >= .8 * n,
        accuracy=all(accuracy(m) for m in ("hard", "hard_chain")),
        scale=robust(wide) and wide["relative"] is not None and wide["relative"] <= -.2
        and 3 * wide["wins"] >= 2 * n and robust(stop["guarded-full"]["gap"]),
        calibration=all(lowers(stop[k]) for k in ("guarded-guard_gt", "centered-dev_gt", "guarded-dev_gt")),
        raw=all(robust(stop[k]) for k in ("guarded-forward", "guarded-guard_raw", "guarded-one_depth")),
        exchange=matched is not None and matched["n"] >= 8 and robust(matched)
        and 3 * matched["wins"] >= 2 * matched["n"],
        sites=len(result["groups"]) >= 3 and len(result["fresh"]) >= 3
        and all(robust(stop[k]["site"]) and robust(stop[k]["fresh"])
                for k in ("guarded-guard_gt", "guarded-dev_gt")),
        held=len(result["pooled"]) >= 3 and all(robust(r) for r in result["held"]["guarded"].values()),
        slow=counts["slow"]["active"] >= 3 and counts["slow"]["kept"] < counts["slow"]["active"]
        and all(protects(r) and protects(r["active"]) and (not counts["slow"]["kept"] or protects(r["kept"]))
                for r in (slow["guarded-hard"], slow["guarded-full"])))
    return {key: bool(ok) for key, ok in out.items()}


def generate(out, meta, truth, clips25, dev, clips26, test):
    history, old_stops, old_xy, old_obs = score(clips25, dev, truth)
    with np.load(out / "predictions.npz", allow_pickle=False) as saved:
        rows, stops, xy, obs = score(clips26, test, truth, saved)
    scores = {(r["seq"], r["kind"], r["method"]): r for r in rows}
    result = summarize(clips26, test, scores, site_balance(xy, rows)["groups"])
    check_history(history, result["metrics"], old_obs)
    crossed, result["matches"] = exchange(stops, truth, scores)
    pooled = site_balance({**old_xy, **xy}, history + rows)["groups"]
    folds, sites, held = hold_out(pooled, {**old_stops, **stops}, {**old_obs, **obs}, truth)
    result.update(pooled=pooled, held=held)
    result["checks"] = checks(result)
    result["candidate"] = all(result["checks"].values())
    write_table(out / "tracks.csv", rows)
    write_table(out / "sites.csv", sites)
    atomic_json(out / "exchange.json", crossed)
    atomic_json(out / "folds.json", folds)
    atomic_json(out / "summary.json", result)
    events = {e["clip"]: e for e in read_json(out / "decisions.json")}
    text = describe(out, meta, result, scores, events, folds, sites)
    (out / "W27_RESULT.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def describe(out, meta, result, scores, events, folds, sites):
    lines = ["# ReViT W27 · 固定校准后的事件测量与低速保护", "",
             f"- 提交 {meta['commit']}，输出 {out}",
             f"- 冻结预测 SHA-256 {meta['frozen']['predictions.npz']}",
             "- 已复核 W25、W26 历史均值。回顾性 CPU 分析，沿用 s3，未新增推理。"
             "W25 的 10 个日期提供校准，W26 的 11 对已知片段用于主比较。预测在本次加载参考位姿前冻结。",
             f"- centered = {t.DEV_GT} + forward 修正 − {t.FIXED}，与 dev_gt 共用校准起点。"
             "guard_raw、guard_gt、guarded 分别对 forward、dev_gt、centered 施加相同筛选。"
             f"只在原区间内相邻两条连接的视差都 ≤ {cal.CORE_PX:g} px 时放行，否则沿用 hard。",
             "- 日期等权，平移 RPE、ATE、里程定标 RPE、边误差 P90 单位 m，尺度指标为对数差。"
             "差值取前者减后者，负值有利。按日配对重采样 20,000 次的 95% 区间仅作描述。",
             "- 低速对照沿用 W26 的相对低速选段，可能仍在正常行驶。放行指通过视差条件且原正序测量有效。"]
    lines += table("类型|原触发且有效|放行|放行并覆盖评分两端", [
        [k, c["active"], c["kept"], c["covered"]] for k, c in result["counts"].items()])
    dates = sorted({s for s, _, _ in scores})
    for k, title in (("stop", "停车再起步"), ("slow", "低速对照")):
        lines += ["", "## " + title]
        lines += table("方法|平移|ATE|里程定标|P90|端点跳变|两侧绝对差|两侧有符号差", [
            [m] + [r[f] for f in FIELDS] for m, r in result["metrics"][k].items()])
        tests = result["tests"][k]
        lines += table("比较|平移差|相对差|胜日|去最佳日|下界|上界|最坏差|最坏日|两侧绝对差变化|去最佳日", [
            [key, r["delta"], percent(r["relative"]), r["wins"], r["drop"], r["lower"], r["upper"],
             r["worst"], r["worst_date"], r["wide"]["delta"], r["wide"]["drop"]] for key, r in tests.items()])
        details = []
        methods = ("full", "hard", "forward", "dev_gt", "centered", "guard_gt", "guarded")
        for s in dates:
            r = scores[s, k, "guarded"]
            obs = events[r["clip"]]
            details.append([s, obs["px"], int(obs["keep"]), obs["forward"], obs["guarded"]]
                           + [scores[s, k, m]["rpe"] for m in methods]
                           + [scores[s, k, "hard"]["sides"], r["sides"]])
        lines += ["", "下表的双连接视差取区间内相邻连接较大值的最小值。空值表示未触发或未施加修正。"]
        lines += table("日期|双连接 px|放行|原修正|新修正|" + "|".join(methods) + "|hard 两侧差|guarded 两侧差", details)
        if k == "slow":
            lines += ["", "### 低速子集，保留原来可能误触发的日期"]
            for subset, label in (("active", "原触发且有效"), ("kept", "新规则放行")):
                lines += ["", f"{label}共 {result['counts'][k][subset]} 天。"]
                if result["counts"][k][subset]:
                    lines += table("比较|平移差|相对差|胜日|最坏差|最坏日", [
                        [key, r["delta"], percent(r["relative"]), r["wins"], r["worst"], r["worst_date"]]
                        for key in ("guarded-hard", "guarded-full", "guarded-forward", "guarded-centered")
                        for r in [tests[key][subset]]])
            if result["counts"][k]["kept"] < 3:
                lines += ["", "放行不足三天，无法判断放行后修正的低速风险。"]
    wide = result["tests"]["stop"]["guarded-hard"]["wide"]
    gap = result["tests"]["stop"]["guarded-full"]["gap"]
    lines += ["", "## 停车尺度恢复"]
    lines += table("比较|相对差|胜日|去最佳日", [
        [label, percent(r["relative"]), r["wins"], r["drop"]]
        for label, r in (("两侧绝对差相对 hard", wide), ("端点跳变相对 full", gap))])
    lines += ["", "## 校准后交换停车事件的测量值", "",
              "保留接收方轨迹、区间和共同补偿。centered 使用全部停车日，guarded 只在放行日之间交换。"
              "比较自身平移误差与借用其他日后的平均误差，逐日删除时同时移除行和列。少于两天不计算。"]
    lines += table("方法|日期数|自己|借用|差值|胜日|逐日删除最坏均差", [
        [m] + [(r or {}).get(f) for f in ("n", "own", "other", "delta", "wins", "drop")]
        for m, r in result["matches"].items()])
    lines += ["", "## 地点复用与整组留出", "",
              f"W26 内有 {len(result['groups'])} 个 25 m 连通组，{len(result['fresh'])} 天距 W25 各停车点均超过 25 m。"]
    lines += table("停车比较|按组等权|去最佳组|远离旧点|该子集去最佳日", [
        [key, r["site"]["delta"], r["site"]["drop"], (r["fresh"] or {}).get("delta"),
         (r["fresh"] or {}).get("drop")] for key, r in result["tests"]["stop"].items()])
    lines += ["", "以下为独立于主表的事后诊断。合并 W25 和 W26 停车点后重新按 25 m 连通分组。"
              "每次剔除一整组，仅从其余日期重估两个中位数。在留出组比较查询与同筛选条件下的常数。"
              "每组等权，折间校准样本有重叠。"]
    lines += table("方法|平移差|胜组|去最佳组|两侧绝对差变化|去最佳组", [
        [m, r["rpe"]["delta"], r["rpe"]["wins"], r["rpe"]["drop"], r["wide"]["delta"], r["wide"]["drop"]]
        for m, r in result["held"].items()])
    details = []
    for fold in folds:
        members = [r for r in sites if r["group"] == fold["group"]]
        details.append([fold["group"], "、".join(fold["test"]), len(fold["train"]), fold["constant"],
                        fold["typical"], sum(r["keep"] for r in members),
                        float(np.mean([r["centered"] - r["constant"] for r in members])),
                        float(np.mean([r["guarded"] - r["guard_gt"] for r in members]))])
    lines += table("组号|留出日期|校准天数|常数|典型修正|放行数|全部触发平移差|筛选后平移差", details)
    labels = ("停车覆盖", "优于两种硬切换", "尺度恢复", "校准后仍优于固定补偿", "优于原始运动和同窗深度",
              "放行事件自身匹配", "远离旧点与地点等权", "整组留出", "低速筛选与误差保护")
    lines += ["", "## 探索性检查"]
    lines += table("检查|结果", [[k, "通过" if v else "未通过"] for k, v in zip(labels, result["checks"].values())])
    lines += ["", "可进入新路线验证，仍需独立数据。" if result["candidate"] else
              "未全部通过。保留零额外查询的固定补偿，分开解释校准、筛选、事件信息与低速风险。"]
    return lines
