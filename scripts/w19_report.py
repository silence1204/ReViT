"""W19 Markdown handoff. All rows are retrospective and date-weighted."""
import numpy as np

from scripts.w9_action_manifest import atomic_json
from scripts.w13_server import check
from scripts.w17_report import table


def mean(rows, field):
    values = [r[field] for r in rows if r[field] is not None]
    return float(np.mean(values)) if values else None


def split_summary(rows):
    result = {k: mean(rows, k) for k in ("total", "geometry", "scale", "neutral0", "neutral3", "interaction")}
    for k in ("geometry", "scale"):
        values = [r[k] for r in rows]
        result[k+"_wins"] = sum(v > 1e-10 for v in values)
        result[k+"_drop"] = float((sum(values)-max(values))/(len(values)-1))
    return result


def section(batch, data, summary):
    tracks = data["tracks"]
    names = list(dict.fromkeys(r["method"] for r in tracks))
    cols = ("rpe", "ate", "local", "signed", "lag1", "lag4", "lag12", "lag26", "log_span", "max_jump")
    summary["methods"] = {}
    tab = []
    for name in names:
        sub = [r for r in tracks if r["method"] == name]
        m = {k: mean(sub, k) for k in cols}
        m["valid_windows"] = sum(r["valid_windows"] for r in sub)
        m["valid_links"] = sum(r["valid_links"] for r in sub)
        m["full_span_dates"] = sum(r["count26"] for r in sub)
        summary["methods"][name] = m
        tab.append([name]+[m[k] for k in cols]+[m["valid_windows"],m["valid_links"],m["full_span_dates"]])
    lines = ["", f"## {batch} · 局部几何和尺度传播", "",
             "平移和 ATE 沿用每日期一次 Sim(3)。局部列在运动窗内按真值路程定标，按窗口等权。"
             "后续为对数尺度残差，带符号列为逐日相邻差中位数的均值。"
             "跨度列为逐日极差均值，最大跳变列为逐日最大绝对相邻差的均值。"]
    lines += table("方法|平移 m|ATE m|局部 m|带符号|隔1窗|隔4窗|隔12窗|隔26窗|跨度|最大跳变|有效窗/162|相邻/156|首尾有效日", tab)
    lines += ["", "### 交叉替换诊断", "",
              "E03 采用 s0 窗内几何和 s3 尺度残差，E30 反之。贡献以 m 计，正值表示从 s0 换为 s3 后改善。"
              "去最佳日分别移除该贡献最大的一天。清零列保留低运动窗原有比例。"]
    summary["split"] = {}
    tab = []
    for norm in ("path", "rms"):
        sub = [r for r in data["swaps"] if r["norm"] == norm]
        m = split_summary(sub)
        summary["split"][norm] = m
        tab.append([norm]+[m[k] for k in ("total", "geometry", "geometry_wins", "geometry_drop",
                   "scale", "scale_wins", "scale_drop", "interaction", "neutral0", "neutral3")])
    lines += table("定标|总改善|几何贡献|正日|去最佳日|尺度贡献|正日|去最佳日|交互项|清零 s0|清零 s3", tab)
    lines += table("日期|E00|E03|E30|E33|几何贡献|尺度贡献|交互项|清零 s0|清零 s3",
                   [[r[k] for k in ("seq", "e00", "e03", "e30", "e33", "geometry", "scale",
                                    "interaction", "neutral0", "neutral3")]
                    for r in data["swaps"] if r["norm"] == "path"])
    lines += ["", "### 逐日传播诊断"]
    lines += table("日期|位置|局部 m|带符号|隔1窗|隔12窗|跨度|最大跳变|有效窗",
                   [[r[k] for k in ("seq", "method", "local", "signed", "lag1", "lag12", "log_span",
                                    "max_jump", "valid_windows")] for r in tracks if r["method"] in ("s0", "s3")])
    return lines


def ablations(tracks, summary):
    methods = ("center_chain", "center_ls", "center_spread", "center_huber", "center_graph")
    values = {(r["seq"], r["method"]): r["rpe"] for r in tracks}
    rows = []
    for s in sorted({s for s, _ in values}):
        chain, ls, spread, huber, full = [values[s, n] for n in methods]
        rows.append([s, chain, ls, spread, huber, full, ls-chain, spread-ls, huber-ls, full-spread-huber+ls])
    avg = [float(np.mean(col)) for col in list(zip(*rows))[1:]]
    summary["graph_deltas"] = dict(zip(("extra_links", "spread", "huber", "interaction"), avg[-4:]))
    return ["", "### W17 相同 center 顺序下的尺度图拆分", "",
            "每行均为平移 RPE 或差值，单位 m。后四项之和等于完整图减链，正值表示增误。"
            "加边后采用等权最小二乘。离散度和 Huber 的单项差值均相对等权图。"] + table(
            "日期|链|等权图|只用离散度|只用 Huber|完整图|加边 Δ|离散度 Δ|Huber Δ|交互 Δ", rows+[["均值"]+avg])


def matched(rows, summary):
    dates = sorted({r["seq"] for r in rows})
    tab = []
    for s in dates:
        sub = [r for r in rows if r["seq"] == s]
        nl, fl, na, fa = [mean(sub, k) for k in ("near_length", "far_length", "near_angle", "far_angle")]
        tab.append([s, len(sub), nl, fl, fl-nl, na, fa, fa-na])
    check(len(tab) == 6, "Incomplete reference matching")
    avg = [float(np.mean(col)) for col in list(zip(*tab))[2:]]
    summary["matched"] = dict(length_gap=avg[2], angle_gap=avg[5], pairs=len(rows),
                              length_positive=sum(r[4] > 1e-10 for r in tab),
                              angle_positive=sum(r[7] > 1e-10 for r in tab))
    return ["", "### W18 同一窗口、同一物理边的近远配对", "",
            "参考位置到边中点的距离 ≤ 1.5 为近，≥ 3.5 为远。按各组可用位置取均值，保留真值步长 ≥ 0.5 m 的运动窗边。"
            "差值为远减近。窗口相互重叠，配对数不代表独立样本数。"] + table(
            "日期|配对数|近步长误差 m|远步长误差 m|差值 m|近方向角°|远方向角°|差值°", tab+[["按日均值","—"]+avg])


def transfer(rows, model, summary):
    lines = ["", "### W17 有符号偏差迁移至 W18", "",
             "按相邻窗的对数偏差补偿，每窗减去固定斜率乘窗口序号，反向对照改为加。"
             "两种预测在加载 W18 真值前保存。两批历史结果均已看过，不能作独立验证。"]
    summary["transfer"] = {}
    tab, details = [], []
    for name in ("s0", "s3"):
        values = {(r["seq"], r["variant"]): r for r in rows if r["method"] == name}
        dates = sorted({s for s, _ in values})
        def column(variant, key):
            return np.array([values[s, variant][key] for s in dates])
        base, corrected, reverse = [column(k, "rpe") for k in ("native", "correct", "reverse")]
        diff = corrected-base
        m = dict(coefficient=model[name], native=float(base.mean()), corrected=float(corrected.mean()),
                 reverse=float(reverse.mean()), wins=int(sum(diff < -1e-10)), worst=float(max(diff)),
                 drop_best=float((sum(diff)-min(diff))/5))
        for k in ("ate", "length_rpe"):
            m[k] = float(np.mean(column("correct", k)-column("native", k)))
        summary["transfer"][name] = m
        tab.append([name]+list(m.values()))
        details.extend([[s, name, a, b, c, b-a] for s, a, b, c in zip(dates, base, corrected, reverse)])
    lines += table("位置|斜率|原平移|补偿平移|反向平移|改善日|最大差值|去最佳日 Δ|ATE Δ|里程定标 Δ", tab)
    lines += table("日期|位置|原平移|补偿平移|反向平移|补偿减原值", details)
    return lines


def generate(out, meta, results, model):
    summary = {}
    lines = ["# ReViT W19 · 参考位置和跨窗尺度偏差", "", f"- 提交 {meta['commit']}，输出 {out}",
             "- 仅使用服务器归档。替换、清零和窗口定标使用真值，只用于机制诊断。",
             "- s0 是每窗第 1 帧作参考，s3 是第 4 帧。W17 对应 A_chain 和 mid_chain。",
             "- 路程 path 为主定标，步长均方根 rms 为敏感性检查。各日期等权，两批分表。"]
    for batch, src in meta["sources"].items():
        lines.append(f"- {batch} 已核验 {src['windows']} 个缓存窗。原始预测摘要 {src['predictions_sha256']}")
    for batch, data in results.items():
        item = summary[batch] = {}
        lines += section(batch, data, item)
        if batch == "W17":
            lines += ablations(data["tracks"], item)
        else:
            lines += matched(data["matches"], item)
            if "transfer" in data:
                lines += transfer(data["transfer"], model, item)
    if len(results) != 2:
        lines += ["", "**仅完成单批诊断，未做跨批迁移。**"]
    atomic_json(out/"summary.json", summary)
    (out/"W19_RESULT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
