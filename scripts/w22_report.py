"""Evaluation of frozen W22 policies. Only this stage reads the reference poses."""
import json

import numpy as np

from scripts import w19_archive as archive
from scripts import w19_bias as bias
from scripts import w22_depth as d
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w16_report import compare
from scripts.w17_report import long_metrics, table
from scripts.w21_report import passes as w21_passes, percent


def passes(comparison, replica, valid_controls):
    return bool(valid_controls and w21_passes(comparison, replica))


def drift(current, archived):
    return float(np.abs(current-archived).mean()/max(archived.mean(), 1e-9))


def intervals(valid, residuals, alpha):
    """Do not hide accumulated errors across an interval of stationary windows."""
    ids = np.flatnonzero(valid)
    return [dict(start=int(i), end=int(j), alpha=float(np.mean(alpha[i:j])),
                 **{k: float(abs(r[j]-r[i])) for k, r in residuals.items()})
            for i, j in zip(ids, ids[1:])]


def score_day(data, past, gt, links, batch, seq, mode):
    nodes = archive.NODES[batch]
    ident = dict(batch=batch, seq=seq, mode=mode)
    pref = f"{seq}_{mode}_"
    v = data[pref+"vectors"]
    alpha = [r["alpha"] for r in links]
    check([r["link"] for r in links] == list(range(26)), "Wrong W22 link order")
    residuals, tracks = {}, []
    for method in d.METHODS:
        k = pref+method
        state = bias.factor_vectors(v, data[k+"_x"], gt, nodes, "path")
        valid = state["valid"]
        residuals[method] = state["residual"]
        metrics = long_metrics(data[k+"_edges"], gt, nodes)
        prior = None
        if method in ("chain", "full") or (method == "near" and mode == "s3"):
            prior = long_metrics(past[k+"_edges"], gt, nodes)["rpe"]
        tracks.append(dict(**ident, method=method, **metrics, **bias.propagation(state),
                           archive_rpe=prior, depth_weight=float(np.mean(alpha)),
                           weak=sum(r["parallax"] is not None and r["parallax"] <= d.PATCH for r in links),
                           missing=sum(r["depth"] is None or r["parallax"] is None for r in links)))
    spans = [dict(**ident, **r) for r in intervals(valid, residuals, alpha)]
    for r in tracks:
        r["max_gap"] = max(span[r["method"]] for span in spans)
    return tracks, spans


def summarize(batch, rows, spans):
    dates = sorted(archive.PINS[batch][3])
    by = {(r["seq"], r["mode"], r["method"]): r for r in rows}

    def v(name, field="rpe", mode="s3"):
        return np.array([by[s, mode, name][field] for s in dates], dtype=float)

    checks = {}
    for mode in d.MODES:
        for n in (("chain", "full", "near") if mode == "s3" else ("chain", "full")):
            checks[mode+"_"+n] = drift(v(n, mode=mode), v(n, "archive_rpe", mode))
    reproduced = max(checks.values()) <= .05
    missing = {m: int(v("gate", "missing", m).sum()) for m in d.MODES}
    coverage = all(n/156 <= .05 for n in missing.values())
    metrics = {}
    for name in d.METHODS:
        metrics[name] = {k: float(v(name, k).mean()) for k in
                         ("rpe", "ate", "length_rpe", "edge_p90", "log_span", "max_gap")}
        replica = v(name, mode="both")
        metrics[name].update(both=float(replica.mean()), sensitivity=float(np.abs(v(name)-replica).mean()))
    lines = ["", f"## {batch} 日期组", "",
             "相对 W21 的逐日绝对复现偏差为 "+"，".join(f"{n} {percent(x)}" for n, x in checks.items())+"。",
             f"缺少深度或视差证据的窗对为 s3 {missing['s3']}/156、both {missing['both']}/156。"
             f"s3 低视差窗对 {int(v('gate','weak').sum())}/156，平均深度权重 {v('gate','depth_weight').mean():.4f}。"]
    lines += table("方法|s3 平移|ATE|里程定标|边误差 P90|对数跨度|最大跨段跳变|both 平移|换序绝对差",
                   [[n]+list(m.values()) for n, m in metrics.items()])
    pairs = {}
    for name in d.METHODS:
        if name == "gate":
            continue
        base = v(name)
        diff = v("gate")-base
        c = compare(diff, dates)
        c.pop("drop_clip")
        c.update(relative=float(c["delta"]/base.mean()) if base.mean() > 1e-9 else None,
                 worst=float(diff.max()), worst_date=dates[int(diff.argmax())],
                 ate=float((v("gate","ate")-v(name,"ate")).mean()),
                 length=float((v("gate","length_rpe")-v(name,"length_rpe")).mean()),
                 both=float((v("gate", mode="both")-v(name, mode="both")).mean()))
        pairs[name] = c
    lines += ["", "### gate 减对照，负值有利"]
    lines += table("对照|平移差|相对差|日期重采样 95%|胜日|去最佳日|ATE 差|里程定标差|both 差|最坏差|日期",
                   [[n, c["delta"], percent(c["relative"]), f"[{c['lower']:.6f}, {c['upper']:.6f}]",
                     c["wins"], c["drop_date"], c["ate"], c["length"], c["both"], c["worst"],
                     c["worst_date"]] for n, c in pairs.items()])
    daily = []
    for s in dates:
        g = by[s, "s3", "gate"]
        daily.append([s]+[by[s, "s3", n]["rpe"] for n in ("chain","near","full","depth","mean","shift","gate")]
                     +[by[s, "both", "gate"]["rpe"], g["weak"], g["depth_weight"]])
    lines += table("日期|chain|near|full|depth|mean|shift|gate|both gate|低视差对|深度权重", daily)

    bridges = [r for r in spans if r["end"] > r["start"]+1]
    main = [r for r in bridges if r["mode"] == "s3"]
    lines += ["", "### 跨越低运动窗口的尺度残差跳变", ""]
    if bridges:
        lines += ["下表穷举两端有效且中间有低运动窗的区间。窗号从 0 开始。数值为对数尺度增量的绝对误差。"]
        lines += table("日期|顺序|窗号|平均深度权重|chain|near|full|depth|mean|shift|gate", [
            [r["seq"], r["mode"], f"{r['start']}→{r['end']}", r["alpha"]]+[
                r[n] for n in ("chain","near","full","depth","mean","shift","gate")] for r in bridges])
    else:
        lines += ["本组没有两端都有效的低运动间隔，无法据此检验跨段恢复。"]
    passed = passes(pairs["chain"], pairs["chain"]["both"], reproduced and coverage)
    lines += ["", f"历史复现{'通过' if reproduced else '未通过'}，证据覆盖{'通过' if coverage else '未通过'}，"
              f"相对原链的主检查{'通过' if passed else '未通过'}。"]
    return lines, dict(metrics=metrics, comparisons=pairs, drift=checks, missing=missing, coverage=coverage,
                       reproduced=reproduced, passed=passed, bridges=len(main),
                       improved=sum(r["gate"] < r["full"]-1e-10 for r in main))


def mechanism(summary, tracks):
    """Two complementary regimes, with global comparisons against equal-information controls."""
    low, moving = summary["W17"], summary["W18"]
    bridges = (low["bridges"] >= 2 and low["improved"] == low["bridges"]
               and low["comparisons"]["full"]["delta"] < -1e-10)
    relative = moving["comparisons"]["full"]["relative"]
    retained = relative is not None and relative <= .02
    by = {(r["seq"], r["method"]): r["rpe"] for r in tracks if r["mode"] == "s3"}
    days = sorted({s for s, _ in by})
    check(len(days) == 12, "Missing W22 dates")
    controls = {}
    for name in ("depth", "mean", "shift"):
        diff = np.array([by[s, "gate"]-by[s, name] for s in days])
        controls[name] = (float(diff.mean()), float(np.delete(diff, diff.argmin()).mean()))
    matched = all(max(pair) < -1e-10 for pair in controls.values())
    passed = all(s["passed"] for s in summary.values()) and bridges and retained and matched
    lines = ["", "## 综合判断", "",
             f"W17 的 s3 跨段跳变相对 full 改善 {low['improved']}/{low['bridges']} 个，"
             f"跨段检查{'通过' if bridges else '未通过'}。W18 相对 full 的平均平移差为 {percent(relative)}，"
             f"保留运动段精度的检查{'通过' if retained else '未通过'}。",
             "以下比较合并 12 个已见日期，去最佳日针对每个对照单独计算。"]
    lines += table("gate 减对照|平均平移差 m|去最佳日 m", [[n]+list(p) for n,p in controls.items()])
    lines += ["", "两批主检查与机制检查" + ("均通过，可进入独立路线验证。" if passed else
              "未全部通过，继续保留固定 s3 原链。")]
    return lines, dict(bridges_ok=bridges, retained=retained, controls=controls, candidate=passed)


def generate(out, h21, meta, truth):
    links = json.loads((out/"links.json").read_text(encoding="utf-8"))
    lines = ["# ReViT W22 · 低视差下的跨窗尺度传递", "",
             f"- 提交 {meta['commit']}，输出 {out}",
             f"- W21 预测 SHA-256 {meta['w21_sha256']}",
             f"- W22 冻结预测 SHA-256 {meta['frozen']['predictions.npz']}",
             f"- {meta['gpu']}，峰值 {meta['peak_mib']:.1f} MiB，648 窗复用 {meta['reused']} 窗，"
             f"推理与融合循环 {meta['wall_sec']:.1f} 秒。",
             "- 两批日期均已看过。每种独立方案每日期 27 窗。平移为 RPE，距离单位 m，日期等权，区间仅作描述。",
             "- s3 把第 4 帧移到首位，both 保持时间顺序并把首帧标记给第 4 帧。"
             "换序绝对差按两种顺序的逐日 RPE 计算。各方法保持本顺序的旋转。",
             "- chain、near 和 full 沿用 W21。depth_eq 和 depth 仅用同图深度传递尺度，分别等权和按参考距离融合。"
             "gate 在低视差处偏向深度，高视差处偏向 full。mean、shift 分别对深度权重取均值、循环移位。",
             "- 主检查要求历史复现偏差和证据缺失率均不超过 5%，相对 chain 的 s3 平移降误至少 5%，"
             "至少 4 天胜，去最佳日仍胜，ATE 和里程定标不升，both 平均有收益。"]
    tracks, spans, summary = [], [], {}
    with np.load(out/"predictions.npz", allow_pickle=False) as data, np.load(
            h21/"predictions.npz", allow_pickle=False) as past:
        for batch, pin in archive.PINS.items():
            for seq in sorted(pin[3]):
                for mode in d.MODES:
                    pairs = [r for r in links if r["seq"] == seq and r["mode"] == mode]
                    scores, gaps = score_day(data, past, truth[seq], pairs, batch, seq, mode)
                    tracks.extend(scores)
                    spans.extend(gaps)
            section, summary[batch] = summarize(batch, [r for r in tracks if r["batch"] == batch],
                                               [r for r in spans if r["batch"] == batch])
            lines += section
    section, decision = mechanism(summary, tracks)
    lines += section
    write_table(out/"tracks.csv", tracks)
    write_table(out/"intervals.csv", spans)
    atomic_json(out/"summary.json", summary)
    atomic_json(out/"decision.json", decision)
    (out/"W22_RESULT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
