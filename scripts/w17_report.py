"""Offline W17 measurements. No model selection or inference in this module."""
import csv
import json

import numpy as np

from geometry.boreas_gt import umeyama_align
from geometry.pose import relative_pose
from infer.cache import file_sha256
from scripts import w9_local_actions as w9
from scripts import w16_reference as ref
from scripts import w17_graph as graph
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check, measure
from scripts.w16_report import compare

SOURCE = "cf869bac50cc8a3fbdd4dd803616b1c41469dc5b"
OLD = dict(A=2.454655, A_pair=2.267081, both=1.728672, both_pair=1.662245,
           center=.994724, center_pair=1.065704)
SHORT_PAIRS = (("center", "A"), ("center", "both"), ("center_pair", "A_pair"),
               ("center_pair", "both_pair"), ("center_pair", "center"), ("both_pair", "A"))
LONG_PAIRS = tuple((graph.PRIMARY, n) for n in graph.LONG if n != graph.PRIMARY) + (
    ("A_graph", "A_chain"), ("both_graph", "both_chain"), ("center_chain", "A_chain"),
    ("center_chain", "both_chain"), ("mid_graph", "mid_chain"))


def translation_targets(gt, nodes):
    return np.array([relative_pose(gt[i], gt[j])[:3, 3] for i, j in zip(nodes, nodes[1:])])


def long_metrics(edges, gt, nodes=graph.NODES):
    check(edges.shape == (59, 4, 4), "Expected exactly 59 consecutive edges")
    poses = [np.eye(4)]
    for edge in edges:
        poses.append(poses[-1] @ edge)
    m = w9.w5.clip_metrics(np.stack(poses), gt, nodes)
    target = translation_targets(gt, nodes)
    path = float(np.linalg.norm(target, axis=1).sum())
    vectors = edges[:, :3, 3]
    length = np.linalg.norm(vectors, axis=1).sum()
    check(length > 1e-9, "Degenerate predicted trajectory")
    different_scale = np.linalg.norm((path/length)*vectors - target, axis=1)
    errors = np.linalg.norm(m["sim3_scale"]*vectors - target, axis=1)
    result = dict(rpe=m["rpe_trans"], rot=m["rpe_rot"], ate=m["ate"], scale=m["sim3_scale"],
                  length_rpe=float(different_scale.mean()), edge_p90=float(np.percentile(errors, 90)),
                  path_m=path)
    check(all(np.isfinite(x) for x in result.values()), "Nonfinite long score")
    return result


def short_metrics(arrays, seq, b, gt, info):
    nodes = b+20*np.arange(12)
    target = translation_targets(gt, nodes)
    _, (_, _, shared) = umeyama_align(arrays[f"{seq}_{b}_positions"], gt[nodes[2:10], :3, 3])
    check(np.isfinite(shared), "Invalid common center scale")
    for name in graph.SHORT:
        edges = arrays[f"{seq}_{b}_{name}"]
        m, own = measure(edges, gt, nodes)
        fixed = np.linalg.norm(shared*edges[:, :3, 3]-target, axis=1)
        yield dict(seq=seq, base=b, method=name, rpe=m["rpe"], ate=m["ate"], rot=m["rot"],
                   scale=own, center=float(fixed.mean()), path_m=float(np.linalg.norm(target, axis=1).sum()),
                   **info[f"{b}_{name}"])


def fmt(x):
    if x is None:
        return "—"
    return f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x)


def table(header, rows):
    return ["", "|"+header+"|", "|---|"+"---:|"*header.count("|")] + [
        "|"+"|".join(map(fmt, row))+"|" for row in rows]


def summarize(rows, long=False):
    """Only dates are resampled. All sequences have the same number of blocks."""
    names = graph.LONG if long else graph.SHORT
    pairs = LONG_PAIRS if long else SHORT_PAIRS
    keys = sorted({(r["seq"], int(r.get("base", 0))) for r in rows})
    dates = np.array([s for s, _ in keys])
    by_key = {(r["seq"], int(r.get("base", 0)), r["method"]): r for r in rows}
    check(len(by_key) == len(rows) == len(keys)*len(names), "Incomplete paired scores")
    extra = ("length_rpe", "edge_p90", "log_span") if long else ("center",)

    def values(name, field="rpe"):
        x = np.array([float(by_key[s, b, name][field]) for s, b in keys])
        check(np.isfinite(x).all(), f"Nonfinite {name}/{field}")
        return x

    baseline = values(names[0])
    metrics = {}
    for name in names:
        loss = values(name)
        delta = loss-baseline
        m = {k: float(values(name, k).mean()) for k in ("rpe", "ate", "rot")+extra}
        m.update(median=float(np.median(loss)), p90=float(np.percentile(loss, 90)),
                 wins=int(sum(delta < -1e-10)), severe=int(sum(delta > .1)), worst=float(max(delta)))
        if long:
            m["extra_components"] = int(sum(values(name, "extra_components")))
        metrics[name] = m

    contrasts = []
    for a, b in pairs:
        d = values(a)-values(b)
        stats = compare(d, dates)
        worst = keys[int(d.argmax())]
        stats.update(method=a, control=b, worst=float(max(d)), worst_date=worst[0], worst_base=worst[1],
                     severe=int(sum(d > .1)), median=float(np.median(d)))
        for k in ("ate", "rot", extra[0]):
            stats[k] = float((values(a, k)-values(b, k)).mean())
        contrasts.append(stats)

    lines = ["", "### 误差汇总", ""]
    suffix = "里程定标|边 P90|对数尺度跨度|额外分量" if long else "固定中窗"
    lines += table("方法|平移|中位数|P90|ATE|旋转°|改善数|增误>0.1|最大差值|"+suffix,
                   [[n]+[m[k] for k in ("rpe", "median", "p90", "ate", "rot", "wins", "severe", "worst")
                         + extra + (("extra_components",) if long else ())]
                    for n, m in metrics.items()])
    lines += ["", f"误差单位 m，改善数和最大差值均相对 {names[0]}。平移列为平均平移 RPE。"]
    lines += ["", "### 配对差值，负值有利"]
    last = "里程定标" if long else "固定中窗"
    lines += table("方法 − 对照|平移|日期重采样 95%|胜日|去最佳日|中位差|ATE|"+last+"|最大差值|所在日期和起点",
                   [[c["method"]+" − "+c["control"], c["delta"], f"[{c['lower']:.6f}, {c['upper']:.6f}]",
                     str(c["wins"])+"/6", c["drop_date"], c["median"], c["ate"], c[extra[0]],
                     c["worst"], c["worst_date"]+("" if long else " / "+str(c["worst_base"]))]
                    for c in contrasts])
    lines += ["", "### 各日期平均平移 RPE"]
    by_date = []
    for s in sorted(set(dates)):
        sel = dates == s
        by_date.append([s, float(values(names[0], "path_m")[sel].mean())] +
                       [float(values(n)[sel].mean()) for n in names])
    lines += table("日期|平均路程 m|"+"|".join(names), by_date)
    return metrics, contrasts, lines


def replay(folder, out, dates, commit):
    """Re-tabulate archived W16 measurements. No inference or fitting."""
    meta = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    check(meta["commit"] == SOURCE and meta["protocol"] == "W16" and meta["stage"] == "validate",
          "Wrong W16 source")
    with (folder/"clips.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = {(r["seq"], int(r["stride"]), int(r["base"]), r["method"]) for r in rows}
    expected = {(s, 20, 1000+300*i, k) for s in dates for i in range(10)
                for k, _, _ in ref.methods(False)}
    check(len(keys) == len(rows) and keys == expected, "W16 archive coverage mismatch")
    keep = [r for r in rows if r["method"] in graph.SHORT]
    metrics, contrasts, lines = summarize(keep)
    for k, v in OLD.items():
        check(abs(metrics[k]["rpe"]-v) < 5.1e-7, f"W16 mean mismatch {k}")
    atomic_json(out/"summary.json", dict(metrics=metrics, contrasts=contrasts))
    prefix = ["# W17 · W16 旧日期复核", "", f"提交 {commit}，旧表来自 {folder}。",
              "核对 960 条记录和 6 个均值。沿用旧预测，仅作失效诊断。以日期为单位重采样，区间仅供描述。"]
    tail = ["", "### 去掉 9 月 14 日以及分别去掉最有利的一段"]
    subset = [r for r in keep if "09-14-20-00" not in r["seq"]]

    def avg(n):
        return np.mean([float(r["rpe"]) for r in subset if r["method"] == n])

    tail += table("方法 − 对照|去 9 月 14 日|去最佳段",
                  [[c["method"]+" − "+c["control"], avg(c["method"])-avg(c["control"]), c["drop_clip"]]
                   for c in contrasts])
    (out/"W17_REPLAY.md").write_text("\n".join(prefix+lines+tail)+"\n", encoding="utf-8")


def decisions(metrics, long_pairs, short_pairs):
    comparisons = {(r["method"], r["control"]): r for r in long_pairs+short_pairs}

    def better(a, b, other):
        c = comparisons[a, b]
        return c["wins"] >= 4 and max(c["delta"], c["drop_date"], c[other]) < -1e-10

    p = graph.PRIMARY
    good = metrics[p]["extra_components"] == 0
    return dict(short_center=better("center", "A", "center") and better("center_pair", "both_pair", "center"),
                overall=good and better(p, "A_chain", "length_rpe") and metrics[p]["ate"] < metrics["A_chain"]["ate"],
                reference=good and all(better(p, n, "length_rpe") for n in ("A_graph", "both_graph")),
                scale=good and all(better(p, n, "length_rpe") and metrics[p]["ate"] < metrics[n]["ate"]
                                   and metrics[p]["worst"] <= metrics[n]["worst"]
                                   and metrics[p]["severe"] <= metrics[n]["severe"]
                                   for n in ("center_chain", "center_ls")))


def generate(out, truth, meta):
    for filename in ("predictions.npz", "diagnostics.json"):
        check(file_sha256(out/filename) == meta[filename.split(".")[0]+"_sha256"],
              f"Changed {filename} before scoring")
    info = json.loads((out/"diagnostics.json").read_text(encoding="utf-8"))
    long_rows, short_rows = [], []
    with np.load(out/"predictions.npz", allow_pickle=False) as arrays:
        for seq, gt in sorted(truth.items()):
            for name in graph.LONG:
                m = long_metrics(arrays[f"{seq}_{name}"], gt)
                long_rows.append(dict(seq=seq, method=name, **m, **info[seq][name]))
            for b in graph.BASES:
                short_rows.extend(short_metrics(arrays, seq, b, gt, info[seq]))
    write_table(out/"long.csv", long_rows)
    write_table(out/"short.csv", short_rows)
    long, lc, long_md = summarize(long_rows, True)
    short, sc, short_md = summarize(short_rows)
    write_table(out/"long_contrasts.csv", lc)
    write_table(out/"short_contrasts.csv", sc)
    gates = decisions(long, lc, sc)
    summary = dict(primary=graph.PRIMARY, long=long, short=short, long_contrasts=lc, short_contrasts=sc,
                   dates=sorted(truth), gates=gates)
    atomic_json(out/"summary.json", summary)
    lines = ["# ReViT W17 · 六个新日期的连续轨迹验证", "",
             f"- 提交 {meta['commit']}，目录 {out}",
             f"- 预测摘要 {meta['predictions_sha256']}",
             f"- {meta['gpu']}，峰值分配 {meta['peak_mib']:.1f} MiB，486 个对照窗中复用 {meta['reused']} 个，"
             f"推理循环 {meta['wall_sec']:.1f} 秒。每种长轨迹方法每日期只用 27 窗。",
             "- 以下四项按冻结规则分别评判。6 个日期的重采样区间仅供描述。", ""]
    labels = dict(short_center="短段中心参考复现", overall="长轨迹总体", reference="相同尺度图下的参考位置",
                  scale="尺度图相对链和普通最小二乘")
    lines += [f"- {labels[k]} {'通过' if v else '未通过'}" for k, v in gates.items()]
    lines += ["", "## 连续轨迹 · 主方法 center_graph",
              "", "每日期 60 帧只拟合一次 Sim(3)。里程定标按整条真值与预测路径长度比重新计分。"
              "边 P90 是逐日期边误差 P90 的均值。额外分量是断开后新增的独立尺度数。"] + long_md
    lines += ["", "### 主方法与相同顺序的两个对照"]
    lines += table("日期|方法|平移|ATE|旋转°|里程定标|边 P90|有效三角形|平均对数闭合误差|额外分量",
                   [[r[k] for k in ("seq", "method", "rpe", "ate", "rot", "length_rpe", "edge_p90",
                                     "cycles", "cycle_mae", "extra_components")] for r in long_rows
                    if r["method"].startswith("center_")])
    still = sum(r["method"] == "A" and r["path_m"] < 1. for r in short_rows)
    lines += ["", "## 逐段复现 W16", "",
              f"54 个重叠段逐段对齐，其中 {still} 段路程低于 1 m，均保留。固定中窗列共用原始中窗尺度。"
              "短段与长轨迹共用图像，不能当作两次独立验证。"] + short_md
    (out/"W17_RESULT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
