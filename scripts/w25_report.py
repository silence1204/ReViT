"""W25 post-freeze evaluation. Report all tracks including skips and invalid measurements."""
import numpy as np

from scripts import w19_bias as bias
from scripts import w22_depth as d
from scripts import w23_pairs as pairs
from scripts import w24_report as prior
from scripts import w25_bridge as b
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w17_report import long_metrics, table
from scripts.w21_report import percent
from scripts.w23_report import contrast, site_balance


def check_history(metrics):
    prior.replay(metrics)
    for kind, expected in (("stop", (1.058475, .974868, .146916)), ("moving", (1.958523, 1.957231, .185100))):
        m = metrics[kind]
        check(np.allclose([m["peak"]["rpe"], m["peak"]["both"], m["hard"]["wide"]],
                          expected, rtol=0, atol=1e-6), f"Changed W24 means {kind}")


def score(data, clip, mode, gt, obs):
    prefix = f"{clip['clip']}_{mode}_"
    left, right = clip["left"], clip["right"]
    nodes = pairs.nodes(clip["start"])
    info = dict(clip=clip["clip"], seq=clip["seq"], kind=clip["kind"], mode=mode,
                trigger=int(obs["a"] is not None), valid=int(obs["bridge"] is not None),
                depth_ok=int(obs["paired_depth"] is not None))
    vectors = data[prefix + "vectors"]
    rows = []
    for method in b.METHODS:
        key = prefix + method
        x, edges = data[key + "_x"], data[key + "_edges"]
        if method in b.NEW:
            if obs[method] is None:
                check(np.array_equal(edges, data[prefix + "hard_edges"]) and np.array_equal(x, data[prefix + "hard_x"]),
                      "Invalid W25 fallback")
            else:
                delta = np.zeros(26)
                a, c = obs["a"], obs["b"]
                delta[a:c] = obs[method] / (c - a)
                check(np.allclose(np.diff(x - data[prefix + "hard_x"]), delta, rtol=0, atol=1e-9) and
                      np.array_equal(edges[:, :, :3], data[prefix + "hard_edges"][:, :, :3]), "Changed W25 geometry")
        state = bias.factor_vectors(vectors, x, gt, nodes, "path")
        invalid = np.flatnonzero(~state["valid"]).tolist()
        check(invalid == (list(range(left + 1, right)) if clip["kind"] == "stop" else []),
              "Incorrect W23 scoring interval")
        r = state["residual"]
        signed = float(r[right] - r[left])
        sides = float(np.median(r[right:]) - np.median(r[:left + 1]))
        rows.append(dict(**info, method=method, **long_metrics(edges, gt, nodes),
                         signed=signed, gap=abs(signed), sides=sides, wide=abs(sides)))
    return rows


def summarize(rows, dates, groups):
    lookup = {(r["seq"], r["kind"], r["mode"], r["method"]): r for r in rows}
    n = len(dates)
    check(len(lookup) == len(rows) == 4 * n * len(b.METHODS), "Incomplete W25 tracks")

    def v(kind, name, field="rpe", mode="s3"):
        return np.array([lookup[seq, kind, mode, name][field] for seq in dates], dtype=float)

    metrics, diffs, coverage = {}, {}, {}
    for kind in pairs.KINDS:
        metrics[kind], diffs[kind], coverage[kind] = {}, {}, {}
        for mode in d.MODES:
            coverage[kind][mode] = {f: int(v(kind, "bridge", f, mode).sum())
                                    for f in ("trigger", "valid", "depth_ok")}
        for m in b.METHODS:
            avg = {f: float(v(kind, m, f).mean()) for f in
                   ("rpe", "ate", "length_rpe", "edge_p90", "gap", "wide", "sides")}
            avg["both"] = float(v(kind, m, mode="both").mean())
            avg["both_wide"] = float(v(kind, m, "wide", "both").mean())
            avg["negative"] = int((v(kind, m, "sides") < 0).sum())
            metrics[kind][m] = avg
            if m != "bridge":
                x, y = v(kind, "bridge"), v(kind, m)
                diff = contrast(x, y, dates)
                for f in ("wide", "gap"):
                    diff[f] = contrast(v(kind, "bridge", f), v(kind, m, f), dates)
                if kind == "stop":
                    diff["site"] = prior.by_site(x - y, dates, groups)
                    diff["wide_site"] = prior.by_site(v(kind, "bridge", "wide") - v(kind, m, "wide"), dates, groups)
                diffs[kind][m] = diff
    check_history(metrics)
    stop, moving = diffs["stop"], diffs["moving"]
    s = metrics["stop"]

    def wins(m):
        return prior.robust(stop[m]) and s["bridge"]["both"] < s[m]["both"] - 1e-10

    def strong(m):
        r = stop[m]
        return (wins(m) and r["relative"] is not None and r["relative"] <= -.05 and 3 * r["wins"] >= 2 * n
                and all(s["bridge"][k] <= s[m][k] for k in ("ate", "length_rpe")))

    def retained(m):
        r = moving[m]
        return r["relative"] is not None and r["relative"] <= .02 and r["worst"] <= .1

    wide = stop["hard"]["wide"]
    checks = dict(coverage=n >= 8 and all(min(r["valid"], r["depth_ok"]) >= .8 * n
                                         for r in coverage["stop"].values()),
                  accuracy=strong("hard") and strong("hard_chain"),
                  scale=prior.robust(wide) and wide["relative"] is not None and wide["relative"] <= -.2
                  and 3 * wide["wins"] >= 2 * n and s["bridge"]["both_wide"] < s["hard"]["both_wide"]
                  and prior.robust(stop["full"]["gap"]),
                  sites=len(groups) >= 3 and all(prior.robust(stop["hard"][f]) for f in ("site", "wide_site")),
                  specific=wins("shared"), evidence=wins("paired_depth"),
                  moving=retained("hard") and retained("full"))
    return dict(dates=n, groups=groups, coverage=coverage, metrics=metrics, diffs=diffs, checks=checks,
                candidate=all(checks.values()), bidirectional=wins("forward") and wins("reverse"))


def sections(result, rows, measurements, dates):
    lines = ["", "## 触发和有效测量"]
    lines += table("场景|顺序|触发|双向运动有效|双向深度有效", [
        [k, m] + list(v.values()) for k, group in result["coverage"].items() for m, v in group.items()])
    if not any(r["trigger"] for r in result["coverage"]["moving"].values()):
        lines += ["", "行驶段没有触发新推理。与 hard 一致来自原样回退，未检验行驶中误触发时的风险。"]
    for kind, label in (("stop", "停车再起步"), ("moving", "连续行驶")):
        lines += ["", f"## {label}"]
        lines += table("方法|平移|ATE|里程定标|边误差 P90|端点跳变|两侧绝对差|两侧有符号差|both 平移|both 两侧绝对差|负差日",
                       [[m] + list(v.values()) for m, v in result["metrics"][kind].items()])
        lines += ["", "### bridge 减对照，负值有利"]
        lines += table("对照|平移差|相对差|胜日|去最佳日|下界|上界|最坏差|最坏日期|两侧绝对差变化|改善日|去最佳日", [
            [m, r["delta"], percent(r["relative"]), r["wins"], r["drop"], r["lower"], r["upper"],
             r["worst"], r["worst_date"], r["wide"]["delta"], r["wide"]["wins"], r["wide"]["drop"]]
            for m, r in result["diffs"][kind].items()])
        by = {(r["seq"], r["method"]): r for r in rows if r["kind"] == kind and r["mode"] == "s3"}
        methods = ("full", "hard_chain", "hard") + b.NEW
        lines += table("日期|" + "|".join(methods), [
            [seq] + [by[seq, m]["rpe"] for m in methods] for seq in dates])
    lines += ["", "## 停车段逐日诊断", "",
              "a、b 为模型检测到的两侧窗号。正序、反序、双向、深度和共享列为相对 hard 的对数尺度修正量。"
              "最后两列为修正前后真值评估的有符号两侧差。空值代表未触发或缺失，评分沿用 hard。"]
    index = {(r["clip"], r["mode"]): r for r in measurements}
    stop = {(r["seq"], r["mode"], r["method"]): r for r in rows if r["kind"] == "stop"}
    details = []
    for seq in dates:
        for mode in d.MODES:
            row = stop[seq, mode, "hard"]
            obs = index[row["clip"], mode]
            details.append([seq, mode] + [obs[k] for k in ("a", "b", "forward", "reverse", "bridge", "paired_depth", "shared")]
                           + [row["sides"], stop[seq, mode, "bridge"]["sides"]])
    lines += table("日期|顺序|a|b|正序|反序|双向|深度|共享|hard 两侧差|bridge 两侧差", details)
    lines += ["", "## 停车地点复用", "", f"按 W23 的 25 m 连通规则分为 {len(result['groups'])} 组。"]
    lines += table("同组日期|bridge − hard 平移|bridge − hard 两侧绝对差", [
        ["、".join(g)] + [float(np.mean([stop[t, "s3", "bridge"][k] - stop[t, "s3", "hard"][k] for t in g]))
                      for k in ("rpe", "wide")] for g in result["groups"]])
    lines += table("bridge 减对照|按组平移差|去最佳组|按组两侧绝对差变化|去最佳组", [
        [m, r["site"]["delta"], r["site"]["drop"], r["wide_site"]["delta"], r["wide_site"]["drop"]]
        for m, r in result["diffs"]["stop"].items()])
    lines += ["", "## 探索性检查"]
    labels = ("两种顺序测量覆盖", "优于两种硬切换", "两侧尺度与端点恢复", "地点敏感性",
              "优于其他片段的典型修正", "优于同预算深度测量", "行驶保护")
    lines += table("检查|结果", [[label, "通过" if v else "未通过"]
                              for label, v in zip(labels, result["checks"].values())])
    lines += ["", "双向相对两个单向的额外收益" + ("通过。" if result["bidirectional"] else "未通过。"),
              "", "可将 bridge 固定为后续未见路线的候选。" if result["candidate"] else
              "未全部通过。保留原链和硬切换基线，不据此主张 bridge 的整体优势。"]
    return lines


def generate(out, meta, plan, truth, measurements):
    rows, xy = [], {}
    index = {(r["clip"], r["mode"]): r for r in measurements}
    with np.load(out / "predictions.npz", allow_pickle=False) as data:
        for clip in plan["clips"]:
            gt = truth[clip["seq"]]
            if clip["kind"] == "stop":
                ids = pairs.nodes(clip["start"])[2 * (clip["left"] + 1):2 * (clip["right"] - 1) + 8]
                xy[clip["seq"]] = np.median(gt[list(ids), :2, 3], axis=0)
            for mode in d.MODES:
                rows.extend(score(data, clip, mode, gt, index[clip["clip"], mode]))
    dates = sorted(truth)
    result = summarize(rows, dates, site_balance(xy, rows)["groups"])
    print("W25 W23/W24 means OK", flush=True)
    lines = ["# ReViT W25 · 起停前后的双向尺度估计", "", f"- 提交 {meta['commit']}，输出 {out}",
             f"- W24 预测 SHA-256 {meta['w24_files']['predictions.npz']}",
             f"- W25 冻结预测 SHA-256 {meta['frozen']['predictions.npz']}",
             f"- 复用 {len(dates)} 个已知配对日期。{meta.get('gpu', 'synthetic')}，"
             f"新增查询 {meta['queries']} 窗，其中缓存复用 {meta['reused']} 窗。"
             f"运行 {meta['wall_sec']:.1f} 秒，显存峰值 {meta.get('peak_mib', 0.):.1f} MiB。",
             "- 每条轨迹原有 27 窗。forward、reverse 触发后各增 1 窗，bridge 取两者的对数均值。"
             "paired_depth 在同样两窗上比较共享深度。shared 使用同顺序其他有效片段的修正中位数，仅作离线对照。",
             "- 默认 s3，both 为同参考标记的另一个顺序。平移误差单位 m。两侧差为右侧与左侧有效窗的"
             "对数尺度残差中位数之差，负值表示右侧偏小。区间只在评分时使用真值。",
             "- 日期等权。20,000 次按日期配对重采样的 95% 区间仅供描述。本轮为已知片段的机制检验。"]
    write_table(out / "tracks.csv", rows)
    atomic_json(out / "summary.json", result)
    (out / "W25_RESULT.md").write_text("\n".join(lines + sections(result, rows, measurements, dates)) + "\n",
                                     encoding="utf-8")
