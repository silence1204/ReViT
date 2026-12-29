"""Separate previously inspected W26 data from W28 transfer estimates and failure counts."""
import numpy as np

from scripts import w23_pairs as p
from scripts import w25_bridge as bridge
from scripts import w26_transfer as t
from scripts import w28_projection as proj
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w17_report import table
from scripts.w21_report import percent
from scripts.w23_report import contrast, site_balance
from scripts.w23_server import read_json
from scripts.w24_report import by_site, robust
from scripts.w26_report import assignment, clip_table, evaluate
from scripts.w27_report import FIELDS

RISK = ("hard", "full", "guarded", "centered", "project_gt", "unsigned", "always", "projected")


def score(batch, clips, records, saved, decisions, truth):
    rows, stops, xy = [], {}, {}
    for c in clips:
        key, s = c["clip"], c["seq"]
        track, e = records[key]
        d = decisions[batch, key]
        expected = proj.decide(track["hard_x"], track["full_x"], e)
        check(all(d[k] == v for k, v in {**expected, **e}.items()), "W28 decision changed")
        active = e["forward"] is not None
        overlap = active and d["shared_frames"] > 0
        changed = active and abs(d["projected"] - d["centered"]) > 1e-10
        check(not changed or overlap, "Disjoint event affected by projection")
        info = dict(batch=batch, clip=key, seq=s, kind=c["kind"], mode="s3", active=int(active),
                    overlap=int(overlap), changed=int(changed), fresh=c.get("fresh", False),
                    covered=int(active and e["a"] <= c["left"] and e["b"] >= c["right"]))
        if c["kind"] == "stop":
            pos = truth[s][list(p.nodes(c["start"])), :3, 3]
            xy[s] = t.center(pos, c["left"], c["right"])
            if active:
                stops[s] = (c, track, e)
        for m in proj.METHODS:
            if m in proj.NEW:
                prefix = f"{batch}_{key}_{m}"
                x, edges = saved[prefix + "_x"], saved[prefix + "_edges"]
                z, fused = bridge.render(track, e["a"], e["b"], d[m])
                check(np.array_equal(z, x) and np.array_equal(edges, fused), "Changed W28 fusion")
            else:
                x, edges = track[m + "_x"], track[m + "_edges"]
            rows.append(dict(**info, method=m, **evaluate(track, x, edges, c, truth[s])))
    return rows, stops, xy


def exchange(stops, truth, rows):
    """Swap the query before applying the recipient's own bounds. Only for post-hoc scoring."""
    dates = sorted(stops)
    own = {r["seq"]: r["rpe"] for r in rows if r["kind"] == "stop" and r["method"] == "projected"}
    costs = np.zeros((len(dates), len(dates)))
    for i, s in enumerate(dates):
        c, track, event = stops[s]
        for j, donor in enumerate(dates):
            e = dict(event, forward=stops[donor][2]["forward"])
            amount = proj.decide(track["hard_x"], track["full_x"], e)["projected"]
            x, edges = bridge.render(track, e["a"], e["b"], amount)
            costs[i, j] = evaluate(track, x, edges, c, truth[s])["rpe"]
        check(abs(costs[i, i] - own[s]) < 1e-8, "W28 exchange diagonal mismatch")
    return dict(dates=dates, costs=costs.tolist(), match=assignment(costs, dates))


def summarize(rows, groups=None):
    dates = sorted({r["seq"] for r in rows})
    lookup = {(r["seq"], r["method"]): r for r in rows}
    check(len(lookup) == len(rows) == len(proj.METHODS) * len(dates) > 0, "Invalid W28 date scores")

    def v(m, field="rpe", ids=dates):
        return np.array([lookup[s, m][field] for s in ids], dtype=float)

    def subset(field):
        return [s for s in dates if lookup[s, "projected"][field]]

    active, overlap = subset("active"), subset("overlap")
    metrics = {m: {f: float(v(m, f).mean()) for f in FIELDS} for m in proj.METHODS}
    tests = {}
    for m in proj.METHODS:
        if m == "projected":
            continue
        r = tests[m] = contrast(v("projected"), v(m), dates)
        r["wide"] = contrast(v("projected", "wide"), v(m, "wide"), dates)
        if groups:
            r["site"] = by_site(v("projected") - v(m), dates, groups)
            fresh = subset("fresh")
            r["fresh"] = contrast(v("projected", ids=fresh), v(m, ids=fresh), fresh) if fresh else None

    def risk(ids):
        if not ids:
            return None
        best = np.minimum(v("hard", ids=ids), v("full", ids=ids))
        stats = {}
        for m in RISK:
            x = v(m, ids=ids)
            d = x - best
            stats[m] = dict(n=len(ids), rpe=float(x.mean()), mean=float(d.mean()), worst=float(d.max()),
                            failures=int((d > .10).sum()), worst_date=ids[int(d.argmax())],
                            hard=contrast(x, v("hard", ids=ids), ids)["relative"],
                            full=contrast(x, v("full", ids=ids), ids)["relative"])
        return stats

    return dict(n=len(dates), active=len(active), overlap=len(overlap), changed=len(subset("changed")),
                covered=len(subset("covered")), fresh=len(subset("fresh")), groups=groups, metrics=metrics,
                tests=tests, risk=dict(all=risk(dates), active=risk(active), overlap=risk(overlap)))


def protected(slow):
    if not slow or slow["active"] < 5 or slow["overlap"] < 3:
        return False
    for subset in slow["risk"].values():
        d = subset["projected"]
        if d["failures"] or any(d[k] is None or d[k] > .02 for k in ("hard", "full")):
            return False
    return True


def checks(new, match):
    slow, stop = new.get("slow"), new.get("stop")
    tests = stop["tests"] if stop else {}
    metrics = stop["metrics"] if stop else {}
    eligible = bool(stop and stop["n"] >= 5 and stop["covered"] >= .8 * stop["n"])
    out = dict(
        coverage=eligible,
        accuracy=eligible and all(robust(tests[m]) and tests[m]["relative"] is not None
            and tests[m]["relative"] <= -.05 and 3 * tests[m]["wins"] >= 2 * stop["n"]
            and all(metrics["projected"][f] <= metrics[m][f] for f in ("ate", "length_rpe"))
            for m in ("hard", "hard_chain")),
        query=eligible and all(robust(tests[m]) and robust(tests[m]["wide"]) for m in ("dev_gt", "project_gt")),
        match=match is not None and match["n"] >= 5 and robust(match) and 3 * match["wins"] >= 2 * match["n"],
        sites=eligible and len(stop["groups"]) >= 3 and stop["fresh"] >= 3
        and all(robust(tests[m]["site"]) and robust(tests[m]["fresh"]) for m in ("hard", "project_gt")),
        slow=protected(slow),
        reduction=bool(slow and slow["changed"] >= 3 and all(
            slow["risk"]["all"]["projected"]["worst"] < slow["risk"]["all"][m]["worst"] - 1e-10
            and slow["tests"][m]["relative"] is not None and slow["tests"][m]["relative"] <= .02
            for m in ("guarded", "centered"))))
    return {k: bool(v) for k, v in out.items()}


def check_history(data):
    for k, ref in (("stop", (1.024895, .588858, .524240, .524240)),
                   ("slow", (1.495689, 1.302003, 1.202340, 1.435666))):
        r = data[k]
        check(r["n"] == 11 and np.allclose([r["metrics"][m]["rpe"] for m in
              ("hard", "dev_gt", "centered", "guarded")], ref, rtol=0, atol=1e-6), f"Changed W27 {k}")
    print("W28 historical means OK", flush=True)


def generate(out, meta, clips, batches, truth):
    decisions = {(r["batch"], r["clip"]): r for r in read_json(out / "decisions.json")}
    result, rows = {}, []
    with np.load(out / "adjusted.npz", allow_pickle=False) as saved:
        for batch, records in batches.items():
            block, stops, xy = score(batch, clips[batch], records, saved, decisions, truth)
            rows.extend(block)
            groups = site_balance(xy, block)["groups"] if xy else None
            result[batch] = {}
            for k in t.KINDS:
                items = [r for r in block if r["kind"] == k]
                if items:
                    result[batch][k] = summarize(items, groups if k == "stop" else None)
            if batch == "replay":
                check_history(result[batch])
            else:
                matrix = exchange(stops, truth, block)
                result["match"] = matrix["match"]
                atomic_json(out / "exchange.json", matrix)
    result["checks"] = checks(result["new"], result["match"])
    result["candidate"] = all(result["checks"].values())
    write_table(out / "tracks.csv", rows)
    atomic_json(out / "summary.json", result)
    lines = describe(out, meta, clips, result, rows, decisions)
    (out / "W28_RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def describe(out, meta, clips, result, rows, decisions):
    lines = ["# ReViT W28 · 锚窗重叠时约束跨段尺度修正", "",
             f"- 提交 {meta['commit']}，输出 {out}",
             f"- 清单 SHA-256 {meta['manifest_sha256']}",
             f"- 冻结预测 SHA-256 {meta['frozen']['predictions.npz']}",
             f"- 冻结调整 SHA-256 {meta['frozen']['adjusted.npz']}",
             f"- 新片段 {meta['count']} 条，{meta['windows']} 窗，复用 {meta['reused']} 窗。"
             f"{meta['gpu']}，峰值 {meta.get('peak_mib', 0.):.1f} MiB，推理到冻结 {meta['wall_sec']:.1f} 秒。",
             "- Boreas 历史日期内的新时间段，优先选相对低速对照，停车和低速分别按日期等权。"
             "选段用真值位置，推理只用图像预测。旧片段仅供诊断。历史均值已复核。",
             "- projected 只在锚窗共享画面时将 centered 限制在 0 与区间内 full 减 hard 的尺度增量之间。"
             "project_gt 对固定补偿做同样限制。unsigned 忽略方向，always 对全部触发施加限制。guarded 为 W27 视差筛选。",
             "- 平移、ATE、里程定标 RPE、P90 单位 m，尺度为对数差。差值为 projected 减对照。"
             "20,000 次按日期配对重采样的 95% 区间仅作描述。"]
    lines += clip_table(dict(clips=clips["new"]))
    by = {(r["batch"], r["clip"], r["method"]): r for r in rows}
    for batch, label in (("new", "新片段"), ("replay", "历史回放")):
        for kind, scene in (("slow", "低速对照"), ("stop", "停车再起步")):
            lines += ["", f"## {label} · {scene}"]
            r = result[batch].get(kind)
            if not r:
                lines += ["", "没有符合条件的片段。"]
                continue
            lines += ["", f"{r['n']} 天，正序有效 {r['active']} 天，其中锚窗重叠 {r['overlap']} 天，"
                      f"约束改变修正量 {r['changed']} 天。有效且覆盖评分两端 {r['covered']} 天。"]
            lines += table("方法|平移|ATE|里程定标|P90|端点跳变|两侧绝对差|两侧有符号差", [
                [m] + [a[f] for f in FIELDS] for m, a in r["metrics"].items()])
            lines += table("对照|均差|相对差|胜日|去最佳日|下界|上界|最坏差|最坏日|两侧绝对差变化|去最佳日", [
                [m, a["delta"], percent(a["relative"]), a["wins"], a["drop"], a["lower"], a["upper"],
                 a["worst"], a["worst_date"], a["wide"]["delta"], a["wide"]["drop"]] for m, a in r["tests"].items()])
            if kind == "slow":
                lines += ["", "超额指相对当天 hard 和 full 两者较低误差的差值。这个参照只用于评分。超限指超额大于 0.10 m。"]
                detail = []
                for group, title in (("all", "全体"), ("active", "正序有效"), ("overlap", "锚窗重叠")):
                    for m, a in (r["risk"][group] or {}).items():
                        detail.append([title, m, a["n"], a["rpe"], percent(a["hard"]), percent(a["full"]),
                                       a["mean"], a["worst"], a["failures"], a["worst_date"]])
                lines += table("范围|方法|天数|平移|对 hard|对 full|平均超额|最坏超额|超限天数|最坏日", detail)
            else:
                lines += ["", f"{len(r['groups'])} 个 25 m 连通组，{r['fresh']} 个日期远离对应批次的历史停车点。"
                          "新片段参照 W25 和 W26，历史回放仅参照 W25。"]
                lines += table("停车对照|地点等权|去最佳组|远离旧点|该子集去最佳日", [
                    [m, a["site"]["delta"], a["site"]["drop"], (a["fresh"] or {}).get("delta"),
                     (a["fresh"] or {}).get("drop")] for m, a in r["tests"].items()
                    if m in ("hard", "dev_gt", "project_gt", "centered")])
            details = []
            for c in sorted(clips[batch], key=lambda item: item["seq"]):
                if c["kind"] != kind:
                    continue
                key = c["clip"]
                d = decisions[batch, key]
                primary = by[batch, key, "projected"]
                values = [by[batch, key, m]["rpe"] for m in ("full", "hard", "guarded", "centered", "project_gt")]
                details.append([c["seq"], d["a"], d["b"], d["shared_frames"], d["px"], d["delta"],
                                d["centered"], d["projected"]] + values +
                               [primary["rpe"], primary["rpe"] - min(values[:2])])
            lines += table("日期|左窗|右窗|共享帧|双连接 px|区间增量差|原修正|约束后|full|hard|guarded|centered|project_gt|projected|超额",
                           details)
    lines += ["", "## 新停车片段的事件交换", "",
              "只交换正序测量，固定接收方的区间及约束。逐日删除同时移除该日的行与列。"]
    match = result["match"]
    if match:
        lines += table("有效日|自己|借用|差值|胜日|逐日删除最坏均差", [
            [match[k] for k in ("n", "own", "other", "delta", "wins", "drop")]])
    else:
        lines += ["", "有效停车日期不足两天。"]
    lines += ["", "## 只根据新片段判断", "",
              "停车至少 5 天且覆盖 80%。低速正序有效至少 5 天，锚窗重叠至少 3 天。未达到样本要求时相应检查不能通过。"]
    labels = ("停车覆盖", "优于两种硬切换", "优于两种固定补偿", "事件匹配", "地点复用", "低速保护", "相对 W27 降低最坏风险")
    lines += table("检查|结果", [[k, "通过" if v else "未通过"] for k, v in zip(labels, result["checks"].values())])
    lines += ["", "可推进独立路线验证。" if result["candidate"] else
              "尚未全部通过。先区分样本不足、误差退化和约束未产生效果，保留所有反例。"]
    return lines
