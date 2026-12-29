"""W26 post-freeze scoring including the full donor-by-recipient experiment."""
import numpy as np

from scripts import w19_bias as bias
from scripts import w23_pairs as p
from scripts import w25_bridge as bridge
from scripts import w26_transfer as t
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w17_report import long_metrics, table
from scripts.w21_report import percent
from scripts.w23_report import contrast, site_balance
from scripts.w24_report import by_site, robust


def assignment(matrix, dates):
    """Compare own and all other corrections. Remove both donor and recipient on deletion."""
    n = len(dates)
    check(matrix.shape == (n, n) and np.isfinite(matrix).all() and len(set(dates)) == n,
          "Incorrect assignment matrix")
    if n < 2:
        return None

    def compare(m):
        own = np.diag(m)
        other = (m.sum(1) - own) / (len(m) - 1)
        return own, other

    own, other = compare(matrix)
    drop = None
    if n > 2:
        values = []
        for i in range(n):
            a, b = compare(np.delete(np.delete(matrix, i, 0), i, 1))
            values.append(float((a - b).mean()))
        drop = max(values)
    return dict(n=n, own=float(own.mean()), other=float(other.mean()), delta=float((own - other).mean()),
                wins=int((own < other - 1e-10).sum()), drop=drop)


def clip_table(plan):
    return table("日期|类型|起点|路程 m|最短七步 m|窗号|距旧点 m|对照内段七步 m", [
        [c["seq"], c["kind"], c["start"], c["meters"], c["min7"], f"{c['left']}→{c['right']}",
         c.get("distance"), c.get("inner")] for c in plan["clips"]])


def evaluate(track, x, edges, clip, gt):
    nodes = p.nodes(clip["start"])
    state = bias.factor_vectors(track["vectors"], x, gt, nodes, "path")
    left, right = clip["left"], clip["right"]
    invalid = np.flatnonzero(~state["valid"]).tolist()
    check(invalid == (list(range(left + 1, right)) if clip["kind"] == "stop" else []),
          f"Changed W26 motion mask {clip['seq']}")
    residual = state["residual"]
    sides = float(np.median(residual[right:]) - np.median(residual[:left + 1]))
    return dict(**long_metrics(edges, gt, nodes), sides=sides, wide=abs(sides),
                gap=abs(float(residual[right] - residual[left])))


def score(track, clip, gt, obs):
    a, b = obs["a"], obs["b"]
    triggered = a is not None
    info = dict(clip=clip["clip"], seq=clip["seq"], kind=clip["kind"], mode="s3", trigger=int(triggered),
                valid=int(obs["forward"] is not None), depth_ok=int(obs["one_depth"] is not None),
                fresh=clip.get("fresh", False), covers=int(triggered and a <= clip["left"] and b >= clip["right"]))
    rows = []
    for name in t.METHODS:
        x, edges = track[name + "_x"], track[name + "_edges"]
        if name in t.NEW:
            if obs[name] is None:
                check(np.array_equal(x, track["hard_x"]) and np.array_equal(edges, track["hard_edges"]),
                      "Fallback differs from hard")
            else:
                change = np.zeros(26)
                change[a:b] = obs[name] / (b - a)
                check(np.allclose(np.diff(x - track["hard_x"]), change, rtol=0, atol=1e-9)
                      and np.array_equal(edges[:, :, :3], track["hard_edges"][:, :, :3]), "Bad scale change")
        rows.append(dict(**info, method=name, **evaluate(track, x, edges, clip, gt)))
    return rows


def exchange(records, truth, rows):
    """Scoring only. Preserve the recipient's trigger, positions, geometry and hard baseline."""
    keys = sorted(records)
    n = len(keys)
    own = {r["seq"]: r["rpe"] for r in rows if r["kind"] == "stop" and r["method"] == "forward"}
    matrix = np.zeros((n, n))
    crossed = []
    for i, seq in enumerate(keys):
        clip, track, event = records[seq]
        for j, other in enumerate(keys):
            value = records[other][2]["forward"]
            x, edges = bridge.render(track, event["a"], event["b"], value)
            m = evaluate(track, x, edges, clip, truth[seq])
            matrix[i, j] = m["rpe"]
            crossed.append(dict(recipient=seq, donor=other, correction=value, rpe=m["rpe"], wide=m["wide"]))
        check(abs(matrix[i, i] - own[seq]) < 1e-8, "Own correction replay mismatch")
    return crossed, assignment(matrix, keys)


def summarize(rows, dates, groups, match):
    n = len(dates)
    lookup = {(r["seq"], r["kind"], r["method"]): r for r in rows}
    check(len(lookup) == len(rows) == 2 * n * len(t.METHODS), "Incomplete W26 tracks")

    def v(k, m, f="rpe"):
        return np.array([lookup[s, k, m][f] for s in dates], dtype=float)

    fresh = [s for s in dates if lookup[s, "stop", "forward"]["fresh"]]
    metrics, tests, counts = {}, {}, {}
    for k in t.KINDS:
        metrics[k], tests[k] = {}, {}
        counts[k] = {f: int(v(k, "forward", f).sum()) for f in ("trigger", "valid", "depth_ok", "covers")}
        for m in t.METHODS:
            metrics[k][m] = {f: float(v(k, m, f).mean()) for f in
                             ("rpe", "ate", "length_rpe", "edge_p90", "gap", "wide", "sides")}
            if m == "forward":
                continue
            a, b = v(k, "forward"), v(k, m)
            d = tests[k][m] = contrast(a, b, dates)
            d["wide"] = contrast(v(k, "forward", "wide"), v(k, m, "wide"), dates)
            d["gap"] = contrast(v(k, "forward", "gap"), v(k, m, "gap"), dates)
            if k == "slow":
                active = v(k, "forward", "valid").astype(bool)
                selected = [s for s, valid in zip(dates, active) if valid]
                d["active"] = contrast(a[active], b[active], selected) if selected else None
            if k == "stop":
                d["site"] = by_site(a - b, dates, groups)
                mask = np.array([s in fresh for s in dates])
                d["fresh"] = contrast(a[mask], b[mask], fresh) if fresh else None
    stop, slow = tests["stop"], tests["slow"]
    m = metrics["stop"]
    def lower(r, rate):
        return robust(r) and r["relative"] is not None and r["relative"] <= -rate and 3 * r["wins"] >= 2 * n

    def protect(r):
        return r["relative"] is not None and r["relative"] <= .02 and r["worst"] <= .10

    checks = dict(coverage=n >= 8 and min(counts["stop"][k] for k in ("valid", "depth_ok", "covers")) >= .8 * n,
                  accuracy=all(lower(stop[name], .05) and all(m["forward"][f] <= m[name][f]
                               for f in ("ate", "length_rpe")) for name in ("hard", "hard_chain")),
                  scale=lower(stop["hard"]["wide"], .20) and robust(stop["full"]["gap"]),
                  fixed=all(robust(stop[name]) and robust(stop[name]["wide"]) for name in ("fixed", "dev_gt")),
                  exchange=match is not None and match["n"] >= 8 and robust(match) and
                  3 * match["wins"] >= 2 * match["n"],
                  depth=robust(stop["one_depth"]),
                  sites=len(groups) >= 3 and len(fresh) >= 3 and all(robust(stop[k]["site"])
                        and robust(stop[k]["fresh"]) for k in ("hard", "fixed")),
                  slow=counts["slow"]["valid"] >= 3 and all(protect(slow[k]) and protect(slow[k]["active"])
                       for k in ("hard", "full")))
    return dict(dates=n, groups=groups, fresh=fresh, metrics=metrics, tests=tests, counts=counts,
                assignment=match, checks=checks, candidate=all(checks.values()))


def describe(result, rows, events, dates, crossed):
    lines = ["", "## 触发检查", "",
             "覆盖指预测的修正区间包含预先指定的两端窗号。低速组只用它描述所在位置。"
             "未触发的轨迹保留 hard 并进入总体均值。"]
    lines += table("场景|触发|正序有效|同窗深度有效|覆盖", [
        [k] + list(c.values()) for k, c in result["counts"].items()])
    if result["counts"]["slow"]["valid"] < 3:
        lines += ["", "低速组有效正序测量少于三天，证据不足。"]
    event_by = {e["clip"]: e for e in events}
    for kind, label in (("stop", "停车再起步"), ("slow", "低速对照")):
        lines += ["", f"## {label}"]
        lines += table("方法|平移|ATE|里程定标|P90|端点跳变|两侧绝对差|两侧有符号差", [
            [m] + list(r.values()) for m, r in result["metrics"][kind].items()])
        lines += ["", "### forward 减对照，负值有利"]
        lines += table("对照|平移差|相对差|胜日|去最佳日|下界|上界|最坏差|最坏日|两侧绝对差变化|改善日|去最佳日", [
            [k, r["delta"], percent(r["relative"]), r["wins"], r["drop"], r["lower"], r["upper"], r["worst"],
             r["worst_date"], r["wide"]["delta"], r["wide"]["wins"], r["wide"]["drop"]]
            for k, r in result["tests"][kind].items()])
        by = {(r["seq"], r["method"]): r for r in rows if r["kind"] == kind}
        methods = ("full", "hard_chain", "hard", "fixed", "dev_gt", "one_depth", "bridge", "shared", "forward")
        lines += table("日期|" + "|".join(methods), [
            [s] + [by[s, m]["rpe"] for m in methods] for s in dates])
        detail = []
        for s in dates:
            r = by[s, "forward"]
            obs = event_by[r["clip"]]
            detail.append([s, obs["a"], obs["b"], r["covers"], obs["forward"], obs["one_depth"],
                           by[s, "hard"]["sides"], r["sides"], r["rpe"] - by[s, "hard"]["rpe"]])
        lines += table("日期|左窗|右窗|覆盖|正序修正|深度修正|hard 两侧差|forward 两侧差|平移变化", detail)
    if result["counts"]["slow"]["valid"]:
        lines += ["", "### 低速组仅保留正序有效日，forward 减对照"]
        lines += table("对照|平移差|相对差|胜日|最坏差|最坏日", [
            [m, r["delta"], percent(r["relative"]), r["wins"], r["worst"], r["worst_date"]]
            for m, v in result["tests"]["slow"].items() for r in [v["active"]]])
    lines += ["", "## 停车修正量交叉替换", "",
              "在有效停车事件上保留接收方几何、基础尺度和窗号。比较自己的正序修正与逐个换用其他日期修正后的平均误差。"
              "逐日删除同时移除该日的行和列。此项是事后诊断，不能作为部署分数。"]
    match = result["assignment"]
    if match is None:
        lines += ["", "可交换的有效日期不足两个。"]
    else:
        lines += table("有效日期|自己|其他日均值|差值|胜日|逐日删除后最大差", [
            [match[k] for k in ("n", "own", "other", "delta", "wins", "drop")]])
        details = []
        for day in sorted({e["recipient"] for e in crossed}):
            costs = {r["donor"]: r["rpe"] for r in crossed if r["recipient"] == day}
            own = costs.pop(day)
            other = float(np.mean(list(costs.values())))
            details.append([day, own, other, own - other])
        lines += table("接收日期|自己的平移误差|借用其他日的平均误差|差值", details)
    lines += ["", "## 停车地点敏感性", "",
              f"{len(result['groups'])} 个 25 m 连通组，{len(result['fresh'])} 个日期的停车点距 W25 各停车点均超过 25 m。"]
    lines += table("组号|同组日期", [[i + 1, "、".join(g)] for i, g in enumerate(result["groups"])])
    lines += table("forward 减对照|按组等权|去最佳组|距旧点超过 25 m|该子集去最佳日", [
        [m, r["site"]["delta"], r["site"]["drop"], (r["fresh"] or {}).get("delta"), (r["fresh"] or {}).get("drop")]
        for m, r in result["tests"]["stop"].items()])
    lines += ["", "## 预设检查"]
    labels = ("样本与覆盖", "优于两种硬切换", "尺度恢复", "优于两种固定修正", "自身修正匹配", "同预算深度对照", "地点复用", "低速保护与有效触发")
    lines += table("检查|结果", [[k, "通过" if ok else "未通过"] for k, ok in zip(labels, result["checks"].values())])
    lines += ["", "全部通过，可在独立路线检验正序方案。" if result["candidate"] else
              "未全部通过。分开评价停车恢复、按事件测量的价值及低速风险。保留固定修正和硬切换对照。"]
    return lines


def generate(out, meta, plan, truth, events):
    rows, records, xy = [], {}, {}
    by_id = {r["clip"]: r for r in events}
    with np.load(out / "predictions.npz", allow_pickle=False) as data:
        for clip in plan["clips"]:
            seq, c = clip["seq"], clip["clip"]
            obs = by_id[c]
            prefix = c + "_"
            track = {k[len(prefix):]: data[k] for k in data.files if k.startswith(prefix)}
            rows.extend(score(track, clip, truth[seq], obs))
            if clip["kind"] == "stop":
                pos = truth[seq][list(p.nodes(clip["start"])), :3, 3]
                xy[seq] = t.center(pos, clip["left"], clip["right"])
                if obs["forward"] is not None:
                    records[seq] = (clip, track, obs)
    dates = sorted(truth)
    groups = site_balance(xy, rows)["groups"]
    crossed, match = exchange(records, truth, rows)
    result = summarize(rows, dates, groups, match)
    write_table(out / "tracks.csv", rows)
    atomic_json(out / "exchange.json", crossed)
    atomic_json(out / "summary.json", result)
    lines = ["# ReViT W26 · 起停尺度修正的跨日期检验", "", f"- 提交 {meta['commit']}，输出 {out}",
             f"- 清单 SHA-256 {meta['manifest_sha256']}",
             f"- 冻结预测 SHA-256 {meta['frozen']['predictions.npz']}",
             f"- {len(dates)}/{len(plan['audit'])} 个日期配对，{meta['windows']} 窗，缓存复用 {meta['reused']} 窗，"
             f"{meta.get('gpu', 'synthetic')}，峰值 {meta.get('peak_mib', 0.):.1f} MiB，推理与融合 {meta['wall_sec']:.1f} 秒。",
             "- Boreas 内部新片段。选段使用真值位置，方法只读取图像预测。预先排除 W17、W18 的旧时间范围。"
             "低速对照要求所有采样窗的七步路程都不低于 1 m，优先选择可用内段中最慢的窗口。",
             f"- 主方法 forward 只加一个正序查询，one_depth 使用同窗深度。fixed 固定 {t.FIXED}，"
             f"dev_gt 使用 W25 真值校准常数 {t.DEV_GT}。两种常数都只在触发时生效，均不需要额外查询。",
             "- bridge 额外使用反序，shared 为同批其他有效片段双向修正中位数，仅供离线比较。"
             "每条轨迹原有 27 窗，所有方法共用预测。",
             "- 只用 s3。平移误差单位 m，尺度残差取对数。先按日期配对，再等权平均。"
             "20,000 次按日期重采样的 95% 区间仅作描述。"]
    lines += clip_table(plan)
    lines += describe(result, rows, events, dates, crossed)
    (out / "W26_RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
