"""W20 offline paired estimates, permutation controls and internal risk diagnostics."""
import csv
import json

import numpy as np

from scripts import w19_archive as archive
from scripts import w20_effects as effects
from scripts import w20_probe as probe
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w16_report import compare
from scripts.w17_report import long_metrics, table


def mean(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def risk_screen(pairs, reproduced):
    gap = [x-y for x, y in pairs]
    wins = sum(g > 1e-10 for g in gap)
    positive = sum(x > 1e-10 for x, _ in pairs)
    drop = (sum(gap)-max(gap))/5 if len(gap) == 6 else None
    passed = (reproduced and drop is not None and drop > 1e-10 and wins >= 4
              and positive >= 4 and mean(x for x, _ in pairs) > 1e-10)
    return dict(valid=len(gap), gain=mean(gap), wins=wins, positive=positive, drop=drop, passed=passed)


def summarize(rows, profiles, dates):
    by = {(r["seq"], r["method"]): r for r in rows}
    check(len(by) == len(rows) == 36 and len(set(dates)) == 6, "Unpaired W20 controls")

    def v(name, key="rpe"):
        return np.array([by[s, name][key] for s in dates], dtype=float)

    drift = {}
    for n in ("s0", "s3"):
        archived = v(n, "archive_rpe")
        drift[n] = float(np.abs(v(n)-archived).mean()/max(archived.mean(), 1e-9))
    noise = .5*(np.abs(v("both")-v("s3"))+np.abs(v("perm")-v("s0")))
    signal = np.abs(v("s3")-v("s0"))
    ratio = float(noise.mean()/max(signal.mean(), 1e-9))
    connected = all(r["extra"] == 0 for r in rows)
    control_ok = bool(connected and max(drift.values()) <= .05 and ratio <= .25 and signal.mean() > 1e-6)
    summary = dict(archive_drift=drift, order_ratio=ratio, control_ok=control_ok, connected=connected)
    lines = ["", f"- 历史 RPE 复现相对偏差 s0 {drift['s0']:.2%}，s3 {drift['s3']:.2%}。",
             f"- 等效顺序误差比 {ratio:.2%}，各链全部连通 {'是' if connected else '否'}。"
             f"标记归因检查{'通过' if control_ok else '未通过，仅作诊断'}。"]
    cols = ("rpe", "ate", "length_rpe", "rot", "local", "lag1", "lag12", "log_span", "max_jump")
    methods = {n: {k: mean(by[s, n][k] for s in dates) for k in cols} for n in probe.MODES}
    summary["metrics"] = methods
    lines += table("方法|平移|ATE|里程定标|旋转°|局部 m|隔1窗|隔12窗|对数跨度|最大跳变",
                   [[n]+list(m.values()) for n, m in methods.items()])
    pairs = []
    for a, b in effects.CHANGES:
        d = v(a)-v(b)
        c = compare(d, dates)
        c.pop("drop_clip")
        c.update(method=a, control=b, worst=float(max(d)), worst_date=dates[int(d.argmax())],
                 ate=float((v(a, "ate")-v(b, "ate")).mean()),
                 length=float((v(a, "length_rpe")-v(b, "length_rpe")).mean()))
        pairs.append(c)
    summary["pairs"] = pairs
    lines += ["", "### 方法减对照，负值有利"]
    lines += table("方法 − 对照|平移|日期重采样 95%|胜日|去最佳日|ATE|里程定标|最大差值|日期",
                   [[c["method"]+" − "+c["control"], c["delta"], f"[{c['lower']:.6f}, {c['upper']:.6f}]",
                     c["wins"], c["drop_date"], c["ate"], c["length"], c["worst"], c["worst_date"]]
                    for c in pairs])
    summary["effects"] = {}
    effect_rows = []
    daily = []
    for key in ("rpe", "local", "lag1", "log_span"):
        values = [effects.factorial({n: by[s, n][key] for n in ("s0", "cam", "reg", "both")})
                  for s in dates]
        if key == "rpe":
            daily = values
        stats = {}
        for field in ("camera", "register", "synergy", "total"):
            x = [item[field] for item in values]
            stats[field] = float(np.mean(x))
            if field in ("camera", "register"):
                stats[field+"_wins"] = sum(y > 1e-10 for y in x)
                stats[field+"_drop"] = float((sum(x)-max(x))/5)
        effect_rows.append([key]+list(stats.values()))
        summary["effects"][key] = stats
    lines += ["", "### 标记干预，正值表示改善",
              "相机与寄存器边际贡献之和为总改善。交互为联合改善超出两项单独改善之和的部分。"]
    lines += table("指标|相机|正日|去最佳日|寄存器|正日|去最佳日|交互|总改善", effect_rows)
    e = summary["effects"]["rpe"]
    summary["stable"] = {key: control_ok and e[key] > 1e-10 and e[key+"_wins"] >= 4
                         and e[key+"_drop"] > 1e-10 for key in ("camera", "register")}
    lines += ["", "平移边际改善检查，" + "，".join(
        label + ("通过" if summary["stable"][key] else "未通过")
        for key, label in (("camera","相机标记"), ("register","寄存器标记"))) + "。"]
    lines += table("日期|s0|cam|reg|both|s3|perm|相机贡献|寄存器贡献|交互",
                   [[s]+[by[s,n]["rpe"] for n in probe.MODES]+[d[k] for k in ("camera","register","synergy")]
                    for s, d in zip(dates, daily)])
    lines += ["", "### 相机查询对第 4 帧与第 1 帧的注意力权重之差，百分点",
              "排除这两帧的查询。数值为第 4 帧减第 1 帧，先按头和查询平均。正值表示更偏向第 4 帧。"]
    focus = []
    for layer in probe.LAYERS:
        for n in probe.MODES:
            subset = [r for r in profiles if r["method"] == n and int(r["layer"]) == layer]
            check(len(subset) == 162, "Incomplete attention readouts")
            diff = [100*mean(float(r[f"frame3_{k}"])-float(r[f"frame0_{k}"]) for r in subset)
                    for k in ("camera", "register", "patch")]
            focus.append([layer, n]+diff+[sum(diff)])
    lines += table("全局层|方法|相机键|寄存器键|图像块键|合计", focus)
    lines += ["", "### 重叠区信号与相邻尺度跳变的逐日 Spearman 相关",
              "主检查为 s3 第 18 层。比较几何离散度 MAD、相机标记相似度矩阵变化和注意力分布变化。"
              "空值代表样本不足或常数。"]
    rho = []
    for n in ("s0", "s3"):
        rr = [[s, n, by[s,n]["eligible"]]+[by[s,n]["rho_"+k] for k in effects.SIGNALS] for s in dates]
        rho += rr+[[n+" 均值", n, "—"]+[mean(r[i] for r in rr) for i in (3, 4, 5)]]
        summary[n+"_risk"] = {}
        for j, signal_name in ((4, "token18"), (5, "attention18")):
            pairs = [(r[j],r[3]) for r in rr if r[j] is not None and r[3] is not None]
            summary[n+"_risk"][signal_name] = risk_screen(pairs, drift[n] <= .05 and
                                                            all(by[s,n]["extra"] == 0 for s in dates))
    lines += table("日期|方法|有效相邻对|MAD|标记变化|注意力变化", rho)
    lines += ["", "s3 相对 MAD 的风险排序检查，" + "，".join(
        label + ("通过" if summary["s3_risk"][key]["passed"] else "未通过")
        for key, label in (("token18","相机标记"), ("attention18","注意力"))) + "。"]
    return lines, summary


def generate(out, folders, truth, meta):
    signals = json.loads((out/"signals.json").read_text(encoding="utf-8"))
    with (out/"layers.csv").open(encoding="utf-8-sig", newline="") as f:
        profiles = list(csv.DictReader(f))
    tracks, links, summary = [], [], {}
    lines = ["# ReViT W20 · 参考标记干预与尺度风险", "", f"- 提交 {meta['commit']}，输出 {out}",
             f"- 预测 SHA-256 {meta['frozen']['predictions.npz']}",
             f"- {meta['gpu']}，峰值 {meta['peak_mib']:.1f} MiB，1944 窗复用 {meta['reused']} 窗，"
             f"含读出和融合的循环 {meta['wall_sec']:.1f} 秒。另做 4 对被动读出检查。",
             f"- 被动读出最大位姿元素偏差 {max(r['max_abs'] for r in meta['smoke']):.6g}。",
             "- s0 取时间顺序，cam 只移相机标记，reg 只移寄存器标记，both 同移至第 4 帧。"
             "s3 实际移动第 4 帧至首位，perm 在该顺序下把两类首帧标记还给原第 1 帧。",
             "- 两批均为已看过的日期。距离单位 m，隔窗差值用 W19 对数尺度残差。"
             "逐日等权，重采样区间仅供描述。局部和跳变统计仅用于诊断。"]
    with np.load(out/"predictions.npz", allow_pickle=False) as arrays:
        for batch, folder in folders.items():
            dates = sorted(archive.PINS[batch][3])
            nodes = archive.NODES[batch]
            with np.load(folder/"predictions.npz", allow_pickle=False) as frozen:
                for seq in dates:
                    for name in probe.MODES:
                        rec = {k: arrays[f"{seq}_{name}_{k}"] for k in ("edges", "vectors", "x", "extra")}
                        sig = [r for r in signals if r["seq"] == seq and r["method"] == name]
                        check(len(sig) == 26, "Missing frozen signals")
                        m, rows = effects.score(rec, truth[seq], nodes, sig)
                        prior = None
                        if name in ("s0", "s3"):
                            key = archive.ORIGINAL[name] if batch == "W17" else name
                            prior = long_metrics(frozen[f"{seq}_{key}"], truth[seq], nodes)["rpe"]
                        tracks.append(dict(batch=batch, seq=seq, method=name, archive_rpe=prior, **m))
                        links.extend(rows)
            section, summary[batch] = summarize([r for r in tracks if r["batch"] == batch],
                                               [r for r in profiles if r["batch"] == batch], dates)
            lines += ["", f"## {batch} 日期组"]+section
    write_table(out/"tracks.csv", tracks)
    write_table(out/"links.csv", links)
    atomic_json(out/"summary.json", summary)
    (out/"W20_RESULT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
