"""W21 retrospective evaluation. No target labels are used in scale transport."""
import csv

import numpy as np

from scripts import w19_archive as archive
from scripts import w19_bias as bias
from scripts import w21_transport as t
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w16_report import compare
from scripts.w17_report import long_metrics, table

# W20 mean RPE and ATE, rounded to six decimals in the returned report.
EXPECTED = {
    "W17": dict(s0=(3.530645, 32.612283), perm=(2.286083, 20.127851),
                s3=(1.177594, 9.071794), both=(1.067763, 7.895518)),
    "W18": dict(s0=(3.315436, 24.732786), perm=(3.333933, 24.870342),
                s3=(1.601842, 15.769778), both=(1.633495, 16.007000)),
}


def gaps(a, b, valid):
    """Adjacent *valid* endpoints can straddle several low-motion windows."""
    ids = np.flatnonzero(valid)
    da, db = np.diff(a[ids]), np.diff(b[ids])
    return [dict(start=int(i), end=int(j), jump_a=float(x), jump_b=float(y), gap=float(abs(x-y)))
            for i, j, x, y in zip(ids, ids[1:], da, db)]


def allocate(aa, ab, ba, bb):
    """First index supplies normalized shapes and rotations, second supplies scaled paths."""
    path = .5*((ab-aa)+(bb-ba))
    shape = .5*((ba-aa)+(bb-ab))
    check(abs(bb-aa-path-shape) < 1e-8, "Order decomposition mismatch")
    return dict(delta=bb-aa, path_effect=path, shape_effect=shape)


def sensitivity(s0, perm, s3, both):
    noise = .5*(np.abs(s0-perm)+np.abs(s3-both))
    signal = np.abs(s0-s3)

    def ratio(n, s):
        return float(n.mean()/s.mean()) if s.mean() > 1e-6 else None

    drop = int(noise.argmax())
    return dict(noise=float(noise.mean()), signal=float(signal.mean()), ratio=ratio(noise, signal),
                drop_index=drop, drop_noisiest=ratio(np.delete(noise, drop), np.delete(signal, drop)))


def passes(c, replica_delta):
    return bool(c["relative"] is not None and c["relative"] <= -.05 and c["wins"] >= 4
                and c["drop_date"] < -1e-10 and c["ate"] <= 0 and c["length"] <= 0
                and replica_delta < -1e-10)


def score_day(data, batch, seq, gt, tracks, orders, intervals):
    nodes = archive.NODES[batch]
    scores, states = {}, {}
    for mode in t.SLOTS:
        v = data[f"{seq}_{mode}_vectors"]
        for name in t.variants(mode):
            prefix = f"{seq}_{mode}_{name}_"
            state = bias.factor_vectors(v, data[prefix+"x"], gt, nodes, "path")
            states[mode, name] = state
            m = long_metrics(data[prefix+"edges"], gt, nodes)
            scores[mode, name] = m["rpe"]
            valid = state["valid"]
            max_gap = float(np.max(np.abs(np.diff(state["residual"][valid]))))
            tracks.append(dict(batch=batch, seq=seq, mode=mode, method=name, **m,
                               **bias.propagation(state), max_gap=max_gap))
    for a, b in t.PAIRS:
        for name in ("chain", "full"):
            identity = dict(batch=batch, seq=seq, mode=a, other=b, method=name)
            aa, bb = scores[a, name], scores[b, name]
            ab, ba = (long_metrics(data[f"{seq}_{m}_{name}_swap"], gt, nodes)["rpe"] for m in (a, b))
            left, right = states[a, name], states[b, name]
            valid = left["valid"]
            check(np.array_equal(valid, right["valid"]), "Different endpoint masks")
            rows = gaps(left["residual"], right["residual"], valid)
            peak = max(rows, key=lambda r: r["gap"])
            intervals.extend(dict(**identity, **r) for r in rows)
            orders.append(dict(**identity, aa=aa, ab=ab, ba=ba, bb=bb, **allocate(aa, ab, ba, bb),
                               valid_windows=int(valid.sum()), **peak))


def percent(v):
    return "—" if v is None else f"{v:.2%}"


def summarize(batch, rows, orders, links):
    dates = sorted(archive.PINS[batch][3])
    by = {(r["seq"], r["mode"], r["method"]): r for r in rows}

    def v(mode, method, field="rpe"):
        return np.array([by[s, mode, method][field] for s in dates])

    for mode, target in EXPECTED[batch].items():
        got = [v(mode, "chain", k).mean() for k in ("rpe", "ate")]
        check(np.allclose(got, target, rtol=0, atol=5.1e-7), f"W20 mean mismatch {batch}/{mode}: {got}")
    order = {}
    for name in ("chain", "full"):
        r = sensitivity(*(v(m, name) for m in ("s0", "perm", "s3", "both")))
        r["drop_date"] = dates[r.pop("drop_index")]
        order[name] = r
    lines = ["", f"## {batch} 日期组", "", "### 保持标记归属，改变输入顺序"]
    lines += table("方法|顺序噪声 m|参考差 m|比值|去最高噪声日|所去日期", [
        [n, r["noise"], r["signal"], percent(r["ratio"]), percent(r["drop_noisiest"]), r["drop_date"]]
        for n, r in order.items()])
    lines += ["", "差值取后者减前者，路程项与形状项之和等于差值。形状项含旋转。"
              "末两列为两种顺序在相邻有效窗之间的对数尺度增量最大分歧及对应窗号。"]
    lines += table("日期|顺序|方法|差值 m|路程项 m|形状项 m|最大分歧|窗号", [
        [r["seq"], r["mode"]+"→"+r["other"], r["method"], r["delta"], r["path_effect"],
         r["shape_effect"], r["gap"], f"{r['start']}→{r['end']}"] for r in orders])
    keys = ("rpe", "ate", "length_rpe", "edge_p90", "lag1", "lag12", "log_span", "max_gap")
    metrics = {mode: {n: {k: float(v(mode, n, k).mean()) for k in keys}
                      for n in t.variants(mode)} for mode in t.SLOTS}
    fallback = sum(r["fallback"] for r in links if r["mode"] == "s3")
    lines += ["", "### s3 固定参考，单次预测", "",
              f"full 有 {fallback}/156 个相邻窗对回退到原链。隔 1 窗与隔 12 窗均要求两端有效。"
              "最大跨段跳变逐日取相邻有效窗间的最大值，允许跨越低运动区。"]
    lines += table("方法|平移|ATE|里程定标|边误差 P90|隔 1 窗|隔 12 窗|对数跨度|最大跨段跳变",
                   [[n]+list(vals.values()) for n, vals in metrics["s3"].items()])
    comparisons = {}
    for control in t.METHODS:
        if control == "full":
            continue
        base = v("s3", control)
        diff = v("s3", "full")-base
        c = compare(diff, dates)
        c.pop("drop_clip")
        c.update(relative=float(c["delta"]/base.mean()) if base.mean() > 1e-9 else None,
                 worst=float(diff.max()), worst_date=dates[int(diff.argmax())],
                 ate=float((v("s3", "full", "ate")-v("s3", control, "ate")).mean()),
                 length=float((v("s3", "full", "length_rpe")-v("s3", control, "length_rpe")).mean()))
        comparisons[control] = c
    lines += ["", "### full 减各对照，负值有利"]
    lines += table("对照|差值 m|相对差|日期重采样 95%|胜日|去最佳日|ATE 差|里程定标差|最坏差|最坏日期",
                   [[n, c["delta"], percent(c["relative"]), f"[{c['lower']:.6f}, {c['upper']:.6f}]",
                     c["wins"], c["drop_date"], c["ate"], c["length"], c["worst"], c["worst_date"]]
                    for n, c in comparisons.items()])
    daily = []
    for s in dates:
        base, new, replica, other = [by[s, mode, n] for mode in ("s3", "both") for n in ("chain", "full")]
        daily.append([s, base["rpe"], new["rpe"], new["rpe"]-base["rpe"], replica["rpe"],
                      other["rpe"], base["valid_windows"], base["max_gap"], new["max_gap"]])
    lines += table("日期|s3 原链|s3 full|差值|both 原链|both full|有效窗|原链最大跳变|full 最大跳变", daily)
    replica = float((v("both", "full")-v("both", "chain")).mean())
    passed = passes(comparisons["chain"], replica)
    ablations = all(comparisons[n]["delta"] < -1e-10 and comparisons[n]["drop_date"] < -1e-10
                    for n in ("path", "near", "agree", "reverse"))
    lines += ["", f"both 的平均差为 {replica:.6f} m。主检查{'通过' if passed else '未通过'}。"
              f"四项机制对照{'通过' if ablations else '未通过'}。"]
    return lines, dict(metrics=metrics, order=order, fallback=fallback, comparisons=comparisons,
                       replica_delta=replica, passed=passed, ablations=ablations)


def generate(out, meta, truth):
    tracks, orders, intervals, summary = [], [], [], {}
    with (out/"transport.csv").open(encoding="utf-8-sig", newline="") as f:
        links = list(csv.DictReader(f))
    for r in links:
        r["fallback"] = int(r["fallback"])
    lines = ["# ReViT W21 · 顺序敏感性和几何尺度传递", "",
             f"- 提交 {meta['commit']}，输出 {out}",
             f"- W20 预测 SHA-256 {meta['predictions_sha256']}",
             f"- W21 冻结预测 SHA-256 {meta['frozen']['predictions.npz']}",
             "- CPU 复用两批历史日期，单独部署每种方法每日期仍需 27 窗。距离单位 m。按日期等权，区间仅作描述。",
             "- s0 与 perm 均把首帧标记给第 1 帧，s3 与 both 均给第 4 帧。"
             "顺序噪声取两对平移 RPE 绝对差的均值，参考差取 s0 与 s3 的平均绝对差。",
             "- chain 为 W20 原链。path 用共享路程，near 加参考距离权重，agree 只用运动一致性。"
             "full 联合二者，scale 仅改尺度，fuse 仅改平移融合，reverse 反转距离偏好。",
             "- 主检查要求 s3 相对原链降误至少 5%，至少 4 天胜，去最佳日仍胜，ATE 和里程定标不升，"
             "且 both 也有平均收益。机制对照要求相对 path、near、agree、reverse 均胜且去最佳日仍胜。"]
    with np.load(out/"predictions.npz", allow_pickle=False) as data:
        for batch, pin in archive.PINS.items():
            for seq in sorted(pin[3]):
                score_day(data, batch, seq, truth[seq], tracks, orders, intervals)
            section, summary[batch] = summarize(batch, *(
                [r for r in group if r["batch"] == batch] for group in (tracks, orders, links)))
            lines += section
            print(f"W21 W20 means OK {batch}", flush=True)
    candidate = all(r["passed"] and r["ablations"] for r in summary.values())
    lines += ["", "## 后续判断", "",
              ("两批均通过，保留 full 进入独立路线验证。" if candidate else
               "尚未同时通过两批主检查和机制对照，保留 s3 原链为基线。"),
              "顺序对照和路程交换只定位误差，不能确认具体浮点内核或证明寄存器的因果机制。"]
    for key, rows in (("tracks", tracks), ("orders", orders), ("intervals", intervals)):
        write_table(out/(key+".csv"), rows)
    atomic_json(out/"summary.json", summary)
    (out/"W21_RESULT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
