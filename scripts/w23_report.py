"""W23 scoring on frozen pairs. One statistical unit per date, including the interactions."""
import json

import numpy as np

from scripts import w19_bias as bias
from scripts import w22_depth as d
from scripts import w23_pairs as p
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w17_report import long_metrics, table
from scripts.w21_report import percent


def contrast(a, b, dates):
    """Daily differences. Intervals use the same date resamples for all paired contrasts."""
    delta = a-b
    n = len(dates)
    check(n > 0 and len(set(dates)) == n and delta.shape == (n,) and np.isfinite(delta).all(),
          "Need finite paired date scores")
    best = int(delta.argmin())
    lo = hi = drop = None
    if n > 1:
        sample = np.random.RandomState(23).randint(n, size=(20000,n))
        lo, hi = map(float, np.percentile(delta[sample].mean(1), [2.5,97.5]))
        drop = float(np.delete(delta, best).mean())
    return dict(delta=float(delta.mean()), wins=int((delta < -1e-10).sum()), drop=drop, lower=lo, upper=hi,
                best_date=dates[best], worst=float(delta.max()), worst_date=dates[int(delta.argmax())],
                relative=float(delta.mean()/b.mean()) if b.mean() > 1e-9 else None)


def score(data, gt, clip, mode, links):
    seq, kind = clip["seq"], clip["kind"]
    prefix = f"{clip['clip']}_{mode}_"
    nodes = p.nodes(clip["start"])
    left, right = clip["left"], clip["right"]
    check([r["link"] for r in links] == list(range(26)), "Missing W23 link")
    ident = dict(clip=clip["clip"], seq=seq, kind=kind, mode=mode)
    alpha = float(np.mean([r["alpha"] for r in links[left:right]]))
    span = dict(**ident, left=left, right=right, alpha=alpha,
                track_weight=float(np.mean([r["alpha"] for r in links])))
    missing = sum(r["parallax"] is None or r["depth"] is None for r in links)
    vectors = data[prefix+"vectors"]
    rows = []
    for name in p.METHODS:
        key = prefix+name
        state = bias.factor_vectors(vectors, data[key+"_x"], gt, nodes, "path")
        invalid = np.flatnonzero(~state["valid"]).tolist()
        check(invalid == (list(range(left+1,right)) if kind == "stop" else []),
              f"GT motion mask mismatch {seq}/{kind}")
        gap = abs(float(state["residual"][right]-state["residual"][left]))
        span[name] = gap
        metrics = long_metrics(data[key+"_edges"], gt, nodes)
        rows.append(dict(**ident, method=name, **metrics, gap=gap, alpha=alpha, missing=missing))
    return rows, span


def summarize(rows, dates):
    n = len(dates)
    by = {(r["seq"], r["kind"], r["mode"], r["method"]): r for r in rows}
    check(len(by) == len(rows) == n*4*len(p.METHODS), "Incomplete W23 method scores")

    def v(kind, name, field="rpe", mode="s3"):
        return np.array([by[s,kind,mode,name][field] for s in dates], dtype=float)

    result = dict(dates=n)
    lines = []
    for kind, label in (("stop","停车再起步"), ("moving","连续行驶")):
        stats, pairs = {}, {}
        for name in p.METHODS:
            m = stats[name] = {k:float(v(kind,name,k).mean()) for k in
                               ("rpe","ate","length_rpe","edge_p90","gap")}
            both = v(kind, name, mode="both")
            m.update(both=float(both.mean()), both_gap=float(v(kind,name,"gap","both").mean()),
                     sensitivity=float(np.abs(v(kind,name)-both).mean()))
            if name != "gate":
                r = contrast(v(kind,"gate"), v(kind,name), dates)
                r["gap"] = contrast(v(kind,"gate","gap"), v(kind,name,"gap"), dates)
                pairs[name] = r
        missing = {mode:int(v(kind, "gate", "missing", mode).sum()) for mode in d.MODES}
        result[kind] = dict(metrics=stats, comparisons=pairs, missing=missing)
        lines += ["", f"## {label}", "",
                  f"缺失证据 s3 {missing['s3']}/{26*n}，both {missing['both']}/{26*n}。"]
        lines += table("方法|平移|ATE|里程定标|边误差 P90|区间跳变|both 平移|both 跳变|换序绝对差",
                       [[m]+list(r.values()) for m,r in stats.items()])
        lines += ["", "### gate 减对照，负值有利"]
        lines += table("对照|平移差|相对差|日期重采样 95%|胜日|去最佳日|最坏差|最坏日期|跳变差|跳变胜日|跳变去最佳日",
                       [[m, r["delta"], percent(r["relative"]),
                         f"[{r['lower']:.6f}, {r['upper']:.6f}]" if n > 1 else "—",
                         r["wins"], r["drop"], r["worst"], r["worst_date"], r["gap"]["delta"],
                         r["gap"]["wins"], r["gap"]["drop"]] for m,r in pairs.items()])
        names = ("chain","near","full","depth","hard_chain","hard","gate")
        lines += table("日期|"+"|".join(names)+"|both gate|区间深度权重", [
            [s]+[by[s,kind,"s3",m]["rpe"] for m in names]+[by[s,kind,"both","gate"]["rpe"],
             by[s,kind,"s3","gate"]["alpha"]] for s in dates])

    # Compare the same temporal span in the two clips of each date, before averaging.
    def gain_diff(kind, key):
        return v(kind,"gate",key)-v(kind,"full",key)

    interaction = {k:contrast(gain_diff("stop", k), gain_diff("moving", k), dates)
                   for k in ("rpe","gap")}
    for r in interaction.values():
        r.pop("relative")
    result["interaction"] = interaction
    lines += ["", "## 同日差中差", "",
              "每个日期分别计算 gate 减 full，再用停车段差值减行驶段差值。负值表示停车段获益更多。"]
    lines += table("指标|差中差|负值日|去最有利日|区间下界|区间上界", [
        [k,r["delta"],r["wins"],r["drop"],r["lower"],r["upper"]] for k,r in interaction.items()])

    stop, moving = result["stop"], result["moving"]
    stats, c = stop["metrics"], stop["comparisons"]

    def robust(r):
        return r["delta"] < -1e-10 and r["drop"] is not None and r["drop"] < -1e-10

    def wins(r, fraction):
        return robust(r) and 3*r["wins"] >= 2*n and r["relative"] is not None and r["relative"] <= -fraction

    coverage = all(x <= .05*26*n for kind in p.KINDS for x in result[kind]["missing"].values())
    bridge = all(wins(c[k]["gap"], .20) and stats["gate"]["both_gap"] < stats[k]["both_gap"]
                 for k in ("chain","full")) and robust(interaction["gap"])
    accuracy = all(wins(c[k], .05) and stats["gate"]["both"] < stats[k]["both"]
                   and all(stats["gate"][f] <= stats[k][f] for f in ("ate","length_rpe"))
                   for k in ("chain","full"))
    move = moving["comparisons"]["full"]
    retained = move["relative"] is not None and move["relative"] <= .02 and move["worst"] <= .10
    allocation = all(robust(c[k]) for k in ("depth","mean","shift"))
    soft = all(robust(c[k]) for k in ("hard","hard_chain"))
    checks = dict(sample=n >= 8, coverage=coverage, bridge=bridge, accuracy=accuracy, retained=retained,
                  allocation=allocation, soft=soft)
    result["decision"] = dict(**checks, candidate=all(checks.values()))
    labels = ("至少 8 个配对日期","证据覆盖","跨段跳变","停车段轨迹精度","行驶段精度保护","深度分配","连续权重优于硬切换")
    lines += ["", "## 预设检查"]
    lines += table("检查|结果", [[name,"通过" if ok else "未通过"] for name,ok in zip(labels,checks.values())])
    lines += ["", "全部通过，可进入独立路线检验。" if all(checks.values()) else
              "未全部通过。保留 s3 原链基线，分别解读跨段恢复、行驶精度和连续调权的证据。"]
    return lines, result


def site_balance(xy, rows):
    """Connected components under the 25 m revisit radius, evaluated after freezing."""
    dates = sorted(xy)
    centers = np.array([xy[s] for s in dates])
    check(np.isfinite(centers).all(), "Invalid stop coordinates")
    distance = np.linalg.norm(centers[:,None]-centers[None,:], axis=2)
    labels = np.arange(len(dates))
    for i,j in zip(*np.where(np.triu(distance <= 25., k=1))):
        labels[labels == labels[j]] = labels[i]
    groups = [[s for s,k in zip(dates, labels) if k == group] for group in sorted(set(labels))]
    scores = {(r["seq"],r["method"]):r for r in rows if r["kind"] == "stop" and r["mode"] == "s3"}
    result = dict(groups=groups)
    for field in ("rpe","gap"):
        def site_means(method):
            return np.array([np.mean([scores[s,method][field] for s in g]) for g in groups])
        result[field] = contrast(site_means("gate"), site_means("full"), [g[0] for g in groups])
    result["robust"] = len(groups) >= 3 and all(
        max(result[k]["delta"], result[k]["drop"]) < -1e-10 for k in ("rpe","gap"))
    return result


def generate(out, meta, plan, truth):
    rows, spans = [], []
    links = json.loads((out/"links.json").read_text(encoding="utf-8"))
    dates = sorted(truth)
    with np.load(out/"predictions.npz", allow_pickle=False) as data:
        for clip in plan["clips"]:
            for mode in d.MODES:
                selected = [r for r in links if r["clip"] == clip["clip"] and r["mode"] == mode]
                tracks, span = score(data, truth[clip["seq"]], clip, mode, selected)
                rows.extend(tracks)
                spans.append(span)
    section, result = summarize(rows, dates)
    xy = {}
    for c in plan["clips"]:
        if c["kind"] == "stop":
            ids = p.nodes(c["start"])[2*(c["left"]+1):2*(c["right"]-1)+8]
            xy[c["seq"]] = np.median(truth[c["seq"]][list(ids), :2, 3], axis=0)
    sites = result["sites"] = site_balance(xy, rows)
    lines = ["# ReViT W23 · 停车再起步与连续行驶配对检验", "",
             f"- 提交 {meta['commit']}，输出 {out}",
             f"- 清单 SHA-256 {meta['manifest_sha256']}",
             f"- 冻结预测 SHA-256 {meta['frozen']['predictions.npz']}",
             f"- {len(dates)}/{len(plan['audit'])} 个日期入选。{meta['gpu']}，峰值 {meta['peak_mib']:.1f} MiB，"
             f"{len(dates)*108} 窗复用 {meta['reused']} 窗，推理与融合 {meta['wall_sec']:.1f} 秒。",
             "- 同一 Boreas 数据集的新片段。真值位置用来事先挑选场景和事后评分。模型仅使用图像。"
             "每个方法每条轨迹 27 窗，10 个方案共享预测。日期等权，重采样区间仅作描述。",
             "- s3 将第 4 帧移到首位，both 只移动首帧标记。默认报告 s3。平移 RPE、ATE 和里程定标以 m 计。"
             "区间跳变是两端对数尺度残差之差的绝对值。连续行驶使用同一对窗号。",
             "- gate 固定 W22 参数。hard 和 hard_chain 在视差不超过 14 像素时取深度，"
             "其余位置分别取 full 与 chain。未把两个顺序或多个窗当作独立日期。"]
    lines += table("日期|停车候选|行驶候选|异常起点|入选", [
        [s,a["stops"],a["controls"],a["bad"],int(a["selected"])] for s,a in plan["audit"].items()])
    lines += table("日期|场景|起点|路程 m|比较窗号", [
        [r["seq"],r["kind"],r["start"],r["meters"],f"{r['left']}→{r['right']}"] for r in plan["clips"]])
    lines += ["", "### 逐日停车区间跳变"]
    lines += table("日期|顺序|深度权重|chain|full|depth|hard_chain|hard|gate", [
        [r["seq"],r["mode"],r["alpha"]]+[r[k] for k in ("chain","full","depth","hard_chain","hard","gate")]
        for r in spans if r["kind"] == "stop"])
    lines += ["", "### 停车位置复用检查", "",
              f"按水平距离 25 m 连通聚类得到 {len(sites['groups'])} 组，先组内平均再给各组相同权重。"
              "此项只检查结果是否集中在个别地点，不能证明路线独立。"]
    lines += table("地点组|入组日期", [[i+1, "、".join(g)] for i,g in enumerate(sites["groups"])])
    lines += table("停车段 gate 减 full|按地点等权|去最佳地点", [
        [k,sites[k]["delta"],sites[k]["drop"]] for k in ("rpe","gap")])
    lines += ["", "地点敏感性检查" + ("通过。" if sites["robust"] else "未通过或有效地点少于 3 个。")]
    write_table(out/"tracks.csv", rows)
    write_table(out/"intervals.csv", spans)
    atomic_json(out/"summary.json", result)
    (out/"W23_RESULT.md").write_text("\n".join(lines+section)+"\n", encoding="utf-8")
