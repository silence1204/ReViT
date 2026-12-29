"""Post-freeze W24 scoring. Only this stage may use GT to locate intervention regions."""
import numpy as np

from scripts import w19_bias as bias
from scripts import w21_transport as motion
from scripts import w22_depth as d
from scripts import w23_pairs as pairs
from scripts import w24_support as s
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w17_report import long_metrics, table
from scripts.w21_report import percent
from scripts.w23_report import contrast, site_balance

# W23_RESULT.md, in order: s3 RPE, both RPE, s3 absolute endpoint gap.
REFERENCE = {
    "stop": dict(chain=(2.857969,2.488601,.773888), full=(2.224983,1.846906,.661946),
                 gate=(1.023968,1.021689,.103870), hard=(.963309,.962527,.103888),
                 hard_chain=(.947879,.946015,.103888)),
    "moving": dict(chain=(1.988105,1.988825,.073894), full=(1.958523,1.957231,.055438),
                   gate=(1.965218,1.963822,.055755), hard=(1.959942,1.958670,.055438),
                   hard_chain=(1.986292,1.986956,.073894))
}


def replay(metrics):
    for kind, methods in REFERENCE.items():
        for name, expected in methods.items():
            actual = [metrics[kind][name][k] for k in ("rpe","both","gap")]
            check(np.allclose(actual, expected, rtol=0, atol=1e-6),
                  f"W23 historical mean mismatch {kind}/{name} {actual} vs {expected}")


def robust(r):
    return r["drop"] is not None and max(r["delta"], r["drop"]) < -1e-10


def by_site(values, dates, groups):
    by = dict(zip(dates,values))
    means = np.array([np.mean([by[seq] for seq in group]) for group in groups])
    return contrast(means, np.zeros_like(means), [g[0] for g in groups])


def check_masks(masks, logs):
    """A change outside the method's declared switches indicates a confounded comparison."""
    check(masks["budget"].sum() == masks["peak"].sum() and
          all(np.isin(m, [0,1]).all() and np.all(m <= masks["hard"]) for m in masks.values()),
          "Invalid W24 switch mask")
    for a,b in (("peak","hard"), ("budget","hard"), ("peak","budget")):
        same = masks[a] == masks[b]
        check(np.allclose(np.diff(logs[a])[same], np.diff(logs[b])[same], atol=1e-10, rtol=0),
              f"Increment differs despite matching mask {a}/{b}")


def score(track, clip, mode, gt, switches):
    left, right = clip["left"], clip["right"]
    info = dict(clip=clip["clip"], seq=clip["seq"], kind=clip["kind"], mode=mode)
    z = s.zones(left,right)
    nodes = pairs.nodes(clip["start"])
    check([int(r["link"]) for r in switches] == list(range(26)), "Invalid switch order")
    masks = {m:np.array([int(r[m]) for r in switches]) for m in ("hard","peak","budget")}
    check_masks(masks, {m:track[m+"_x"] for m in masks})
    selected = dict(n_hard=int(masks["hard"].sum()), n_peak=int(masks["peak"].sum()),
                    differing=int((masks["peak"] != masks["budget"]).sum()))
    for i, key in enumerate(s.REGIONS):
        selected[key] = int((masks["hard"]-masks["peak"])[z == i].sum())

    rows, diagnostics = {}, []
    for name in s.METHODS:
        state = bias.factor_vectors(track["vectors"], track[name+"_x"], gt, nodes, "path")
        invalid = np.flatnonzero(~state["valid"]).tolist()
        check(invalid == (list(range(left+1,right)) if clip["kind"] == "stop" else []),
              f"W23 GT mask mismatch {clip['seq']}")
        r = state["residual"]
        jump = float(r[right]-r[left])
        sides = float(np.median(r[right:])-np.median(r[:left+1]))
        metrics = long_metrics(track[name+"_edges"], gt, nodes)
        rows[name] = dict(**info, method=name, **metrics, gap=abs(jump), signed=jump, sides=sides,
                          wide=abs(sides), **selected)

    for target, base in s.SWAPS:
        paths = s.hybrids(track[base+"_x"], track[target+"_x"], z)
        costs = []
        for x in paths:
            edges = motion.fuse(track["vectors"], x, track["chain_edges"], 3, 1)
            costs.append(long_metrics(edges, gt, nodes)["rpe"])
        check(abs(costs[0]-rows[base]["rpe"]) < 1e-7 and abs(costs[7]-rows[target]["rpe"]) < 1e-7,
              "Intervention endpoints differ from frozen methods")
        diagnostics.append(dict(**info, target=target, base=base, delta=costs[7]-costs[0],
                                **dict(zip(s.REGIONS,s.allocate(costs))),
                                **{f"cost{i}":v for i,v in enumerate(costs)}))
    return list(rows.values()), diagnostics


def summarize(rows, dates, groups):
    by = {(r["seq"], r["kind"], r["mode"], r["method"]):r for r in rows}
    check(len(by) == len(rows) == len(dates)*4*len(s.METHODS), "Incomplete W24 tracks")

    def v(k,m,field="rpe",mode="s3"):
        return np.array([by[seq,k,mode,m][field] for seq in dates])

    metrics, tests, counts = {}, {}, {}
    for kind in pairs.KINDS:
        metrics[kind], tests[kind], counts[kind] = {}, {}, {}
        for name in s.METHODS:
            avg = {key:float(v(kind,name,key).mean()) for key in
                   ("rpe","ate","length_rpe","edge_p90","gap","wide")}
            avg["both"] = float(v(kind,name,mode="both").mean())
            metrics[kind][name] = avg
            if name != "peak":
                diff = contrast(v(kind,"peak"), v(kind,name), dates)
                diff["gap"] = contrast(v(kind,"peak","gap"), v(kind,name,"gap"), dates)
                diff["site"] = by_site(v(kind,"peak")-v(kind,name), dates, groups)
                tests[kind][name] = diff
        for mode in d.MODES:
            counts[kind][mode] = {key:int(v(kind,"peak",key,mode).sum()) for key in
                                  ("n_hard","n_peak","inside","rim","far","differing")}
    replay(metrics)
    stop, moving = tests["stop"], tests["moving"]
    scores = metrics["stop"]

    def improves(name):
        return robust(stop[name]) and scores["peak"]["both"] < scores[name]["both"]-1e-10

    def safe(name):
        r = moving[name]
        return r["relative"] is not None and r["relative"] <= .02 and r["worst"] <= .10

    hard = stop["hard"]
    checks = dict(accuracy=improves("hard") and hard["relative"] is not None and hard["relative"] <= -.05
                  and all(scores["peak"][f] <= scores["hard"][f] for f in ("ate","length_rpe")),
                  location=improves("budget"), simple=improves("hard_chain"),
                  sites=len(groups) >= 3 and robust(hard["site"]),
                  bridge=hard["gap"]["delta"] <= 1e-10 and robust(stop["full"]["gap"]),
                  moving=safe("full") and safe("hard"))
    return dict(dates=len(dates), metrics=metrics, tests=tests, counts=counts, groups=groups,
                checks=checks, candidate=all(checks.values()))


def sections(result, rows, allocations, dates):
    lines = ["", "## 深度切换位置", "",
             "链接数按轨迹累计。区内、邻近、远处三列统计 hard 使用深度但 peak 恢复运动的次数。"
             "异位数为 peak 和 budget 决策不同的链接数。两者使用深度的总次数逐轨迹相同。"]
    lines += table("场景|顺序|hard 深度|peak 深度|区内|邻近|远处|异位数", [
        [k,m]+list(r.values()) for k,ms in result["counts"].items() for m,r in ms.items()])
    for kind, label in (("stop","停车再起步"),("moving","连续行驶")):
        lines += ["", f"## {label}"]
        lines += table("方法|平移|ATE|里程定标|边误差 P90|区间跳变|两侧中位差绝对值|both 平移",
                       [[m]+list(v.values()) for m,v in result["metrics"][kind].items()])
        lines += ["", "### peak 减对照，负值有利"]
        lines += table("对照|平移差|相对差|胜日|去最佳日|重采样下界|上界|最坏差|最坏日期|跳变差", [
            [m,r["delta"],percent(r["relative"]),r["wins"],r["drop"],r["lower"],r["upper"],
             r["worst"],r["worst_date"],r["gap"]["delta"]] for m,r in result["tests"][kind].items()])
        by = {(r["seq"],r["method"]):r for r in rows if r["kind"] == kind and r["mode"] == "s3"}
        names = ("full","gate","hard_chain","hard","budget","peak")
        lines += table("日期|"+"|".join(names)+"|区内|邻近|远处|异位数", [
            [seq]+[by[seq,m]["rpe"] for m in names]+[by[seq,"peak"][f] for f in (*s.REGIONS,"differing")]
            for seq in dates])
    lines += ["", "## 停车地点复用", "",
              f"沿用 W23 的 25 m 连通分组，共 {len(result['groups'])} 组。组内先平均，组间等权。"]
    stop = {(r["seq"],r["method"]):r for r in rows if r["kind"] == "stop" and r["mode"] == "s3"}
    lines += table("同地点日期|gate − hard|peak − hard|peak − budget", [
        ["、".join(group)]+[float(np.mean([stop[seq,a]["rpe"]-stop[seq,b]["rpe"] for seq in group]))
                          for a,b in (("gate","hard"),("peak","hard"),("peak","budget"))]
        for group in result["groups"]])
    lines += table("peak 减对照|组均平移差|去最佳组", [
        [m,r["site"]["delta"],r["site"]["drop"]] for m,r in result["tests"]["stop"].items()])

    lines += ["", "## 真值辅助的离线分区替换", "",
              "每条轨迹按 W23 区间、两侧各两条邻近链接和远处拆开。替换增量后重新累加、融合并拟合 Sim(3)。"
              "三项贡献按全部六种替换顺序平均，相加等于前者减后者的平移差。正值表示增误。"
              "连续行驶沿用配对停车段的窗号。分区归因没有部署含义。"]
    grouped = {}
    for r in allocations:
        grouped.setdefault((r["kind"],r["mode"],r["target"],r["base"]), {})[r["seq"]] = r
    fields = ("delta",)+s.REGIONS
    lines += table("场景|顺序|比较|总差|区内|邻近|远处", [
        [k,m,f"{a} − {b}"]+[float(np.mean([r[f] for r in group.values()])) for f in fields]
        for (k,m,a,b),group in grouped.items()])
    for a,b in (("gate","full"), ("gate","hard"), ("peak","hard")):
        group = grouped["stop","s3",a,b]
        lines += table(f"停车段 {a} − {b}|总差|区内|邻近|远处|只换区内的差|只换区外的差", [
            [seq]+[r[f] for f in fields]+[r["cost1"]-r["cost0"], r["cost6"]-r["cost0"]]
            for seq,r in sorted(group.items())])
    lines += ["", "### 停车段有符号尺度残差", "",
              "每格为右端减左端 / 右侧中位数减左侧中位数。正值表示停车后相对尺度偏大。"
              "两侧均包含有效端点。对比这两个数可检查端点变化与更长范围的偏移是否同向。"]
    methods = ("full","gate","hard","peak")
    lines += table("日期|"+"|".join(methods), [
        [seq]+[f"{stop[seq,m]['signed']:+.6f} / {stop[seq,m]['sides']:+.6f}" for m in methods] for seq in dates])
    lines += ["", "## 探索性检查"]
    labels = ("相对 hard 的停车精度","优于等次数对照","优于 hard_chain","去最佳地点后仍胜 hard",
              "保留区间跳变改善","连续行驶保护")
    lines += table("检查|结果", [[label,"通过" if ok else "未通过"]
                                  for label,ok in zip(labels,result["checks"].values())])
    lines += ["", "全部通过，允许将 peak 固定为后续未见路线的候选。" if result["candidate"] else
              "未全部通过，保留原链与两种硬切换对照。不能据此主张 peak 的额外价值。"]
    return lines


def generate(out, meta, plan, truth, switches):
    rows, allocations, xy = [], [], {}
    with np.load(out/"predictions.npz", allow_pickle=False) as data:
        for clip in plan["clips"]:
            gt = truth[clip["seq"]]
            if clip["kind"] == "stop":
                ids = pairs.nodes(clip["start"])[2*(clip["left"]+1):2*(clip["right"]-1)+8]
                xy[clip["seq"]] = np.median(gt[list(ids),:2,3], axis=0)
            for mode in d.MODES:
                prefix = f"{clip['clip']}_{mode}_"
                track = {k[len(prefix):]:data[k] for k in data.files if k.startswith(prefix)}
                flags = [r for r in switches if r["clip"] == clip["clip"] and r["mode"] == mode]
                scores, diag = score(track,clip,mode,gt,flags)
                rows.extend(scores)
                allocations.extend(diag)
    dates = sorted(truth)
    groups = site_balance(xy,rows)["groups"]
    result = summarize(rows,dates,groups)
    print("W24 W23 means OK", flush=True)
    lines = ["# ReViT W24 · 共享运动证据与起停边界", "",
             f"- 提交 {meta['commit']}，输出 {out}",
             f"- W23 预测 SHA-256 {meta['source_files']['predictions.npz']}",
             f"- W24 冻结预测 SHA-256 {meta['frozen']['predictions.npz']}",
             f"- {len(dates)} 个已知配对日期，复现 W23 历史均值。只读缓存，无新推理。"
             "本轮为事后机制分析，不能估计独立路线表现。",
             "- 当 5 步视差齐全且中位数不超过 14 像素时，若两窗在同一步都超过 14 像素，peak 恢复使用运动。"
             "budget 按中位数从小到大分配等量深度。其他对照沿用 W23。",
             "- 默认 s3，both 检查参考标记顺序。轨迹误差单位 m，尺度残差为对数。"
             "按日期等权，20,000 次日期配对重采样的 95% 区间仅作描述。"]
    write_table(out/"tracks.csv",rows)
    write_table(out/"allocations.csv",allocations)
    atomic_json(out/"summary.json", result)
    (out/"W24_RESULT.md").write_text("\n".join(lines+sections(result,rows,allocations,dates))+"\n",
                                     encoding="utf-8")
