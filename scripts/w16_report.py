"""W16 offline scoring. GT is used only for calibration, diagnostics and scoring."""
from itertools import product

import numpy as np

from geometry.boreas_gt import umeyama_align
from geometry.pose import relative_pose
from scripts import w9_local_actions as w9
from scripts import w16_reference as ref
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check, identity, measure

REPLAY = {"A": (.870916, .870916), "H": (.796660, .862246),
          "T": (.836746, .883083), "both": (.765173, .874710)}
OUTER = [0, 1, 9, 10]


def score(key, windows, gt, replay):
    nodes = key[3] + 20*np.arange(12)
    target = np.array([relative_pose(gt[i], gt[j])[:3, 3] for i, j in zip(nodes, nodes[1:])])
    center = windows["C"]["T_wc"][:, :3, 3]
    _, (_, _, common) = umeyama_align(center, gt[nodes[2:10], :3, 3])
    check(np.isfinite(common), "Degenerate center window")
    path_m = float(np.linalg.norm(target, axis=1).sum())
    rows, fixed = [], None
    for name, order, mode in ref.methods(replay):
        edges, diagnostics = ref.fuse(windows, order, mode, key[3])
        m, own = measure(edges, gt, nodes)
        if name == "A":
            fixed = own
        vectors = edges[:, :3, 3]
        m["fixed"] = float(np.linalg.norm(fixed * vectors - target, axis=1).mean())
        errors = np.linalg.norm(common * vectors - target, axis=1)
        angles = [w9.direction_deg(p, t) for p, t in zip(vectors, target) if np.linalg.norm(t) >= .5]
        angle = float(np.mean([180. if x is None else x for x in angles])) if angles else None
        rows.append(dict(**identity(key, (key[3]-1000)//1500), method=name, **m,
                         own_scale=float(own), center_scale=float(common), center=float(errors.mean()),
                         outer=float(errors[OUTER].mean()), angle=angle, valid_angles=len(angles),
                         path_m=path_m, **diagnostics))
    return rows


def compare(delta, dates):
    """Resample dates as blocks and report deletion of the most favorable clip or date."""
    dates = np.asarray(dates)
    d = np.array([delta[dates == s].mean() for s in sorted(set(dates))])
    check(len(d) == 6 and np.isfinite(d).all(), "Six finite date means required")
    indices = np.array(list(product(range(6), repeat=6)))
    lo, hi = np.percentile(d[indices].mean(1), [2.5, 97.5])
    return dict(delta=float(delta.mean()), lower=float(lo), upper=float(hi),
                wins=int(sum(d < -1e-10)), drop_clip=float(np.delete(delta, delta.argmin()).mean()),
                drop_date=float((d.sum()-d.min())/5))


def generate(out, results, truth, meta):
    replay = meta["stage"] == "replay"
    keys = sorted(results)
    dates = np.array([k[0] for k in keys])
    check(len(keys) == 60 and len(set(dates)) == 6 and
          all(sum(dates == s) == 10 for s in set(dates)), "Incorrect evaluation split")
    names = [name for name, _, _ in ref.methods(replay)]
    tables = {name: [] for name in names}
    for key in keys:
        for row in score(key, results[key], truth[key[0]], replay):
            tables[row["method"]].append(row)
    write_table(out / "clips.csv", [r for rows in tables.values() for r in rows])

    def values(name, field="rpe"):
        return np.array([r[field] for r in tables[name]], dtype=float)

    main = ref.PRIMARY
    path = values("A", "path_m")
    moving = path >= 1.
    metrics, comparisons = {}, []
    for name in names:
        loss = values(name)
        diff = loss-values("A")
        angles = [r["angle"] for r in tables[name] if r["angle"] is not None]
        means = {f: float(values(name, f).mean()) for f in ("rpe", "fixed", "center", "outer", "ate", "rot")}
        metrics[name] = dict(method=name, **means, p90=float(np.percentile(loss, 90)),
                             angle=float(np.mean(angles)) if angles else None, angle_clips=len(angles),
                             helped=int(sum(diff < 0)), harmed=int(sum(diff > 0)),
                             severe=int(sum(diff > .1)), worst=float(diff.max()),
                             fallbacks=sum(r["fallback_H"] + r["fallback_T"] for r in tables[name]))
    write_table(out / "metrics.csv", list(metrics.values()))
    if replay:
        for name, expected in REPLAY.items():
            m = metrics[name]
            check(np.allclose([m["rpe"], m["fixed"]], expected, rtol=0, atol=5.1e-7),
                  f"W15 replay mismatch: {name} {m['rpe']}/{m['fixed']}")
    pairs = [("both", "A"), (main, "A"), (main, "both"), (main, "A_pair"),
             (main, "both_adj"), ("A_pair", "A"), (main, "H_pair")]
    if not replay:
        pairs += [(main, n + "_pair") for n in ("center", "mirror", "placebo")]
    for x, y in pairs:
        diff = values(x)-values(y)
        comparisons.append(dict(method=x, control=y, **compare(diff, dates),
                                moving=float(diff[moving].mean()) if moving.any() else None,
                                **{f: float((values(x, f)-values(y, f)).mean())
                                   for f in ("fixed", "center", "outer", "ate", "rot")}))
    write_table(out / "contrasts.csv", comparisons)
    per_date = [dict(date=s, method=name, **{f: float(values(name, f)[dates == s].mean())
                for f in ("rpe", "fixed", "center", "outer", "ate", "rot")})
                for s in sorted(set(dates)) for name in names]
    write_table(out / "dates.csv", per_date)
    summary = dict(clips=len(keys), primary=main, metrics=metrics, contrasts=comparisons,
                   near_static=int(sum(~moving)), dates=sorted(set(dates)))
    atomic_json(out / "summary.json", summary)

    def fmt(x):
        return "—" if x is None else f"{x:.6f}"

    title = "W15 缓存复核与失效分析" if replay else "新日期独立验证"
    lines = [f"# ReViT W16 · {title}", "", f"- 提交 {meta['commit']}，目录 {out}",
             f"- 6 日期，60 段。路径短于 1 m 的 {sum(~moving)} 段保留在主表中。",
             "- 主方法 both_pair。每种配置均只使用三个八帧窗。"]
    if replay:
        lines.append("- 已核对 W15 的 300 个缓存窗及四组平移与固定尺度均值。仅供诊断，不计入独立验证。")
    else:
        lines.append(f"- {meta['gpu']}，峰值分配 {meta['peak_mib']:.1f} MiB，"
                     f"660 个对照窗中复用 {meta['reused']} 个，循环 {meta['wall_sec']:.1f} 秒。"
                     "对照穷举耗时不能代表单方法部署速度。")
    lines += ["", "## 各方法误差，距离单位 m，角度单位 °", "",
              "|方法|平移|P90|固定 A|固定中窗|首尾四边|ATE|旋转|方向角|改善/受损|增误>0.1|最大增误|回退窗|",
              "|---|" + "---:|"*12]
    for name, m in metrics.items():
        cols = [fmt(m[f]) for f in ("rpe", "p90", "fixed", "center", "outer", "ate", "rot", "angle")]
        lines.append("|" + "|".join([name, *cols, f"{m['helped']}/{m['harmed']}", str(m["severe"]),
                                     fmt(m["worst"]), str(m["fallbacks"])]) + "|")
    lines += ["", "固定中窗与首尾四边共用由原始中窗单独拟合的尺度。方向角只统计真值位移至少 "
              f"0.5 m 的边，覆盖 {metrics['A']['angle_clips']} 段。增误均相对 A。",
              "", "## 配对误差差值，负值有利", "",
              "|方法 − 对照|平移|日期重采样 95% 区间|胜日期|去最佳段|去最佳日|运动段|固定中窗|首尾四边|",
              "|---|" + "---:|"*8]
    for c in comparisons:
        lines.append(f"|{c['method']} − {c['control']}|{fmt(c['delta'])}|"
                     f"[{fmt(c['lower'])}, {fmt(c['upper'])}]|{c['wins']}/6|" +
                     "|".join(fmt(c[f]) for f in ("drop_clip", "drop_date", "moving", "center", "outer"))+"|")
    lines += ["", "仅六个日期，区间为描述性结果。每个比较单独去除最有利的一段或一天。",
              "", "## 逐日期均值", "",
              "|日期|A|H|T|both|A_pair|both_pair|固定中窗 Δ 对 A|旋转 Δ 对 A|",
              "|---|" + "---:|"*8]
    for s in sorted(set(dates)):
        mask = dates == s
        row = [values(n)[mask].mean() for n in ("A", "H", "T", "both", "A_pair", main)]
        row += [(values(main, f)-values("A", f))[mask].mean() for f in ("center", "rot")]
        lines.append("|" + s + "|" + "|".join(map(fmt, row)) + "|")
    lines += ["", "## 两种双端重排各取相对 A 增误最大的五段，合并去重", "",
              "|日期|起点|路径 m|A|H|T|both|both_pair|尾窗尺度 both → pair|固定中窗 Δ 对 A|",
              "|---|" + "---:|"*9]
    worst = {int(i) for n in ("both", main) for i in np.argsort(values(n)-values("A"))[-5:]}
    for i in sorted(worst):
        row = [path[i]] + [values(n)[i] for n in ("A", "H", "T", "both", main)]
        lines.append(f"|{keys[i][0]}|{keys[i][3]}|" + "|".join(map(fmt, row)) +
                     f"|{fmt(values('both','scale_T')[i])} → {fmt(values(main,'scale_T')[i])}|"
                     f"{fmt(values(main,'center')[i]-values('A','center')[i])}|")
    filename = "W16_REPLAY.md" if replay else "W16_RESULT.md"
    (out / filename).write_text("\n".join(lines)+"\n", encoding="utf-8")
    return filename
