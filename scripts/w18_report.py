"""Offline W18 paired comparisons on frozen trajectories, with W17 archive checks."""
import json

import numpy as np

from infer.cache import file_sha256
from scripts import w17_graph as graph
from scripts import w17_report as old
from scripts import w18_reference as ref
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w16_report import compare
from scripts.w17_report import table


def diagnose(pred, target):
    """Gauge-free path discrepancy and exact squared translation error split."""
    p, g = (np.linalg.norm(v, axis=1) for v in (pred, target))
    check(min(p.sum(), g.sum()) > 1e-9, "Zero-length track in distance diagnostics")
    scale = g.sum()/p.sum()
    drift = np.abs(np.cumsum(p)/p.sum()-np.cumsum(g)/g.sum())
    mag = (scale*p-g)**2
    # No division by a per-edge length, even for stationary frames.
    direction = 2*scale*np.maximum(0., p*g-np.sum(pred*target, axis=1))
    total = np.sum((scale*pred-target)**2, axis=1)
    check(np.allclose(total, mag+direction, rtol=1e-8, atol=1e-8), "Translation split mismatch")
    return dict(drift_pct=float(100.*drift.max()), mag_mse=float(mag.mean()),
                dir_mse=float(direction.mean()))


# Mean RPE and ATE as published to six decimals in W17_RESULT.md.
ARCHIVE = dict(A_chain=(3.530645, 32.612283), A_graph=(2.323656, 21.169718),
               both_chain=(2.464657, 23.087048), both_graph=(1.572948, 14.367065),
               center_chain=(1.237991, 10.404657), center_ls=(1.836933, 16.262317),
               center_graph=(3.791063, 34.358377), mid_chain=(1.177594, 9.071794),
               mid_graph=(1.193369, 9.585633))
REPLAY_PAIRS = (("mid_chain", "A_chain"), ("mid_chain", "center_chain"),
                ("mid_chain", "both_chain"), ("center_graph", "center_chain"),
                ("center_graph", "center_ls"), ("mid_graph", "mid_chain"))
PAIRS = (("s3", "s0"), ("s3", "center"), ("s3", "both"), ("s3", "s4"), ("s4", "s0"),
         ("middle", "ends"), ("middle", "flanks"), ("shared", "shifted"),
         ("share10", "shift10"), ("share10", "s3"))
FIELDS = ("rpe", "ate", "length_rpe", "rot", "edge_p90", "drift_pct", "mag_mse", "dir_mse")


def score(folder, truth, nodes, methods, digest):
    path = folder/"predictions.npz"
    check(file_sha256(path) == digest, "Changed predictions.npz")
    rows = []
    with np.load(path, allow_pickle=False) as arrays:
        for seq, gt in sorted(truth.items()):
            target = old.translation_targets(gt, nodes)
            for name in methods:
                edges = arrays[f"{seq}_{name}"]
                m = old.long_metrics(edges, gt, nodes=nodes)
                extra = diagnose(edges[:, :3, 3], target)
                rows.append(dict(seq=seq, method=name, **m, **extra))
    return rows


def analyze(rows, dates, replay):
    names = graph.LONG if replay else tuple(ref.SCHEDULES)
    data = {(r["seq"], r["method"]): r for r in rows}
    check(len(dates) == len(set(dates)) == 6 and len(data) == len(rows)
          and set(data) == {(s, m) for s in dates for m in names}, "Incomplete or repeated trajectories")
    if not replay:
        for group, members in ref.GROUPS.items():
            for seq in dates:
                data[seq, group] = {k: float(np.mean([data[seq, m][k] for m in members])) for k in FIELDS}
        names += tuple(ref.GROUPS)

    def values(name, key="rpe"):
        v = np.array([data[s, name][key] for s in dates])
        check(np.isfinite(v).all(), f"Nonfinite {name}/{key}")
        return v

    metrics = {}
    for name in names:
        m = {k: float(values(name, k).mean()) for k in FIELDS}
        m.update(median=float(np.median(values(name))), worst=float(max(values(name))))
        metrics[name] = m
        if replay:
            check(np.allclose([m["rpe"], m["ate"]], ARCHIVE[name], atol=5.1e-7, rtol=0),
                  f"W17 mean mismatch {name}")
    contrasts = []
    for a, b in (REPLAY_PAIRS if replay else PAIRS):
        diff = values(a)-values(b)
        c = compare(diff, dates)
        c.pop("drop_clip")  # one trajectory per date
        c.update(method=a, control=b, worst=float(max(diff)), worst_date=dates[int(diff.argmax())],
                 severe=int(sum(diff > .1)), median=float(np.median(diff)))
        c.update({k: float((values(a, k)-values(b, k)).mean()) for k in FIELDS[1:]})
        contrasts.append(c)
    return metrics, contrasts, data


def decisions(contrasts, info):
    comparisons = {(r["method"], r["control"]): r for r in contrasts}

    def better(a, b, drift=False):
        c = comparisons[a, b]
        clean = all(seq[m]["extra_components"] == 0 for seq in info.values()
                    for n in (a, b) for m in ref.GROUPS.get(n, (n,)))
        return (clean and c["wins"] >= 4 and
                max(c["delta"], c["drop_date"], c["ate"], c["length_rpe"]) < -1e-10
                and (not drift or c["drift_pct"] < -1e-10))

    replicate = better("s3", "s0")
    return dict(replicate=replicate, tail=replicate and comparisons["s3", "s0"]["worst"] <= .1,
                periodic=better("s3", "center"),
                middle=better("middle", "ends") and better("middle", "flanks"),
                shared=better("shared", "shifted", drift=True))


def generate(out, source, truth, meta):
    replay = meta["stage"] == "replay"
    dates = sorted(truth)
    nodes = graph.NODES if replay else ref.NODES
    methods = graph.LONG if replay else tuple(ref.SCHEDULES)
    rows = score(source, truth, nodes, methods, meta["predictions_sha256"])
    metrics, contrasts, data = analyze(rows, dates, replay)
    write_table(out/"tracks.csv", rows)
    write_table(out/"contrasts.csv", contrasts)
    lines = ["# ReViT W18 · "+("W17 旧预测诊断" if replay else "新日期参考帧位置验证"), "",
             f"- 提交 {meta['commit']}，目录 {out}", f"- 预测摘要 {meta['predictions_sha256']}"]
    gates = {}
    if replay:
        lines += [f"- 来源 {source}。已核对 W17 的 9 个方法、54 条轨迹和 18 个公布均值。",
                  "- 只用于解释旧预测，不并入新日期统计。"]
        display = methods
        focus = ("A_chain", "mid_chain", "center_chain", "center_graph", "center_ls")
    else:
        check(file_sha256(out/"diagnostics.json") == meta["diagnostics_sha256"], "Changed diagnostics")
        info = json.loads((out/"diagnostics.json").read_text(encoding="utf-8"))
        check(set(info) == set(dates) and all(set(v) == set(methods) for v in info.values()),
              "Incomplete diagnostics")
        gates = decisions(contrasts, info)
        labels = dict(replicate="主方法 s3 对 s0", tail="主方法最坏日期保护",
                      periodic="s3 对 W17 周期顺序 center", middle="中心两位置对端点和侧位",
                      shared="共享参考对相同位置分布的错位对照")
        disconnected = [s+"/"+n for s in dates for n in methods if info[s][n]["extra_components"]]
        lines += [f"- {meta['gpu']}，峰值分配 {meta['peak_mib']:.1f} MiB。1296 个八帧窗中复用 "
                  f"{meta['reused']} 个，推理循环 {meta['wall_sec']:.1f} 秒。",
                  "- 主方法 s3。每个单独方案每日期 27 个窗。全部对照的耗时不能作为单方案速度。",
                  "- 有断开的轨迹 " + ("、".join(disconnected) or "无"), "", "## 预设判断", ""]
        lines += [f"- {labels[k]} {'通过' if v else '未通过'}" for k, v in gates.items()]
        lines += ["", "s0 至 s7 为首帧的原始零基位置。center 与 both 沿用 W17 周期顺序。"
                  "middle、ends、flanks、shared、shifted 是先按日汇总的对照均值，未融合多个方法的预测。",
                  "share10 使用 5/3/1，shift10 使用 1/3/5，数字为原始零基位置。"]
        display = ref.SLOTS+("center", "both", "share10", "shift10")+tuple(ref.GROUPS)
        focus = ("s0", "s3", "s4", "center", "shared", "shifted")
    lines += ["", "## 平均误差", "",
              "每日期独立拟合一次 Sim(3)。平移、ATE、里程定标和边 P90 的单位为 m，"
              "累计偏差为最大累计路程占比差的百分点。步长项和方向项相加为里程定标下的平移均方误差，"
              "单位 m²，不能相加得到主指标。"]
    lines += table("方法|平移|ATE|里程定标|旋转°|边 P90|累计偏差|步长项|方向项|平移中位数|最差日平移",
                   [[n]+[metrics[n][k] for k in FIELDS+("median", "worst")] for n in display])
    lines += ["", "## 配对差值", "", "负值有利。按日期枚举重采样，六日期区间仅供描述。"]
    lines += table("方法 − 对照|平移|日期重采样 95%|胜日|去最佳日|ATE|里程定标|累计偏差|最大差值|所在日期",
                   [[c["method"]+" − "+c["control"], c["delta"], f"[{c['lower']:.6f}, {c['upper']:.6f}]",
                     str(c["wins"])+"/6", c["drop_date"], c["ate"], c["length_rpe"], c["drift_pct"],
                     c["worst"], c["worst_date"]] for c in contrasts])
    lines += ["", "## 各日期平移 RPE"]
    main = methods if replay else ref.SLOTS+("center", "both", "shared", "shifted")
    lines += table("日期|路程 m|"+"|".join(main),
                   [[s, data[s, main[0]]["path_m"]]+[data[s, m]["rpe"] for m in main] for s in dates])
    lines += ["", "## 逐日失效诊断"]
    lines += table("日期|方法|平移|ATE|里程定标|累计偏差|步长项|方向项",
                   [[s, n]+[data[s, n][k] for k in ("rpe","ate","length_rpe","drift_pct","mag_mse","dir_mse")]
                    for s in dates for n in focus])
    atomic_json(out/"summary.json", dict(dates=dates, metrics=metrics, contrasts=contrasts, gates=gates,
                                         primary=None if replay else ref.PRIMARY))
    filename = "W18_REPLAY.md" if replay else "W18_RESULT.md"
    (out/filename).write_text("\n".join(lines)+"\n", encoding="utf-8")
    return filename
