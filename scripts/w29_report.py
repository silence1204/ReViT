"""Score all W29 streams at the same 60 original image timestamps after freezing."""
import numpy as np

from scripts import w23_pairs as pairs
from scripts import w29_keyframes as k
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check
from scripts.w17_report import long_metrics, table, translation_targets
from scripts.w21_report import percent
from scripts.w23_report import contrast
from scripts.w23_server import read_json
from scripts.w24_report import robust

# Each entry is a paired contrast. Grid is the expected cost of ONE query.
PAIRS = {
    "thin": ("motion.hard", "dense.hard"),
    "selection": ("motion.hard", "even.hard"),
    "native": ("motion.native", "motion.hard"),
    "dense_query": ("dense.raw", "dense.hard"),
    "query": ("motion.raw", "motion.hard"),
    "placement": ("motion.raw", "motion.grid"),
    "constant": ("motion.raw", "motion.typical"),
    "calibrated": ("motion.centered", "motion.dev_gt"),
    "vs_old": ("motion.raw", "dense.native"),
    "vs_dense": ("motion.raw", "dense.hard"),
    "vs_full": ("motion.raw", "dense.full"),
    "vs_even": ("motion.raw", "even.raw"),
    "vs_dense_query": ("motion.raw", "dense.raw"),
}
METRICS = ("rpe", "ate", "length_rpe", "edge_p90", "rot", "windows")
DISPLAY = ("full", "hard", "native", "typical", "dev_gt", "raw", "centered", "grid")


def restart(pred, gold, left, right):
    """Path lengths outside the low-motion support and spurious travel within it."""
    a, b = 2*(left+1), 2*(right-1)+7
    check(0 < a < b < 59, "Bad restart boundaries")
    v, g = (np.linalg.norm(t, axis=1) for t in (pred, gold))
    pre, post = g[:a].sum(), g[b:].sum()
    check(min(pre, post) > 0, "No reference travel outside stop")
    ratio = lambda x, y: np.log(max(x / y, 1e-12))
    bias = float(ratio(v[b:].sum(), post) - ratio(v[:a].sum(), pre))
    outside = np.r_[0:a, b:59]
    return dict(rest=float(v[a:b].sum()), gt_rest=float(g[a:b].sum()), jump=abs(bias), signed=bias,
                moving=float(np.linalg.norm(pred[outside]-gold[outside], axis=1).mean()))


def value(rows, name, field):
    if name == "grid":
        return float(np.mean([rows[m][field] for m in k.GRID]))
    return rows[name][field]


def score(clips, truth, z, decisions, source):
    rows, replay = [], []
    for c in clips:
        name, s = c["clip"], c["seq"]
        gt, ids = truth[s], pairs.nodes(c["start"])
        gold = translation_targets(gt, ids)
        lengths = np.convolve(np.linalg.norm(gold, axis=1), np.ones(7), "valid")[::2]
        stop = c["kind"] == "stop"
        check(np.flatnonzero(lengths < 1.).tolist() ==
              (list(range(c["left"]+1, c["right"])) if stop else []), "W29 GT mask mismatch")
        for stream in k.STREAMS:
            d = decisions[name, stream]
            for m in k.METHODS:
                edges = z[f"{name}_{stream}_{m}"]
                if stream == "dense" and m in ("hard", "full"):
                    old = source[f"{name}_{m}_edges"]
                    replay.append(float(np.max(np.abs(edges-old))))
                r = long_metrics(edges, gt, ids)
                if stop:
                    r.update(restart(r["scale"]*edges[:, :3, 3], gold, c["left"], c["right"]))
                else:
                    r.update(rest=None, gt_rest=None, jump=None, signed=None, moving=None)
                extra = (m == "native" and d["native"] is not None) or (
                    m in ("raw", "centered", *k.GRID) and d["target"] is not None)
                rows.append(dict(seq=s, clip=name, kind=c["kind"], stream=stream,
                                 method=m, windows=d["base_windows"] + int(extra), **r))
    return rows, max(replay)


def summarize(kind, rows, decisions, plans):
    dates = sorted({r["seq"] for r in rows})
    names = {r["seq"]: r["clip"] for r in rows}
    by = {(s, stream): {} for s in dates for stream in k.STREAMS}
    for r in rows:
        by[r["seq"], r["stream"]][r["method"]] = r
    check(len(rows) == len(dates)*len(k.STREAMS)*len(k.METHODS)
          and all(set(v) == set(k.METHODS) for v in by.values()), "Incomplete W29 score block")

    def values(key, field="rpe", subset=dates):
        stream, m = key.split(".")
        return np.array([value(by[s, stream], m, field) for s in subset])

    motion = {s: decisions[names[s], "motion"] for s in dates}
    active = [s for s in dates if motion[s]["target"] is not None]
    valid = [s for s in active if motion[s]["amounts"]["target"] is not None]
    thinned = [s for s in dates if len(plans[names[s]]["ids"]["motion"]) < 60]
    distinct = [s for s in valid if s in thinned and all(motion[s]["amounts"][m] is not None for m in k.GRID)
                and any(motion[s][m] != motion[s]["target"] for m in k.GRID)]
    stats, tests = {}, {}
    fields = METRICS + (("rest", "gt_rest", "jump", "signed", "moving") if kind == "stop" else ())
    for stream in k.STREAMS:
        for m in DISPLAY:
            key = stream + "." + m
            stats[key] = {f: float(values(key, f).mean()) for f in fields}
    for label, (a, b) in PAIRS.items():
        def paired(field, subset):
            return contrast(values(a, field, subset), values(b, field, subset), subset) if subset else None

        d = tests[label] = paired("rpe", dates)
        d.update(active=paired("rpe", active), distinct=paired("rpe", distinct))
        if kind == "stop":
            d.update(jump=paired("jump", dates), moving=paired("moving", dates), rest=paired("rest", dates))
    return dict(n=len(dates), target=len(active), valid=len(valid), distinct=len(distinct),
                thinned=len(thinned),
                triggers={st: sum(decisions[names[s], st]["native"] is not None for s in dates)
                          for st in k.STREAMS}, stats=stats, tests=tests)


def checks(stop, slow):
    eligible = bool(stop and stop["thinned"] >= 5 and stop["valid"] >= .8*stop["n"] and stop["distinct"] >= 5)
    tests = stop["tests"] if stop else {}

    def wins(key):
        d = tests[key]
        return robust(d) and 3*d["wins"] >= 2*stop["n"]

    def safe(d):
        return d is not None and d["relative"] is not None and d["relative"] <= .02 and d["worst"] <= .10

    result = dict(
        coverage=eligible,
        residual=eligible and wins("query") and robust(tests["query"]["jump"])
        and robust(tests["query"]["moving"]),
        placement=eligible and wins("placement") and tests["placement"].get("distinct") is not None
        and robust(tests["placement"]["distinct"]),
        fixed=eligible and robust(tests["constant"]) and robust(tests["calibrated"]),
        dense=eligible and all(robust(tests[m]) for m in ("vs_old", "vs_dense", "vs_full")),
        sampling=eligible and robust(tests["vs_even"]) and robust(tests["vs_dense_query"]),
        slow=bool(slow and slow["n"] >= 5 and all(safe(slow["tests"][m]) and
                  (not slow["target"] or safe(slow["tests"][m]["active"]))
                  for m in ("query", "vs_dense", "vs_full"))))
    return {name: bool(ok) for name, ok in result.items()}


def generate(out, meta, clips, truth, folder):
    plans = read_json(out / "schedule.json")
    decisions = {(d["clip"], d["stream"]): d for d in read_json(out / "decisions.json")}
    with np.load(out / "predictions.npz", allow_pickle=False) as z, np.load(
            folder / "predictions.npz", allow_pickle=False) as source:
        rows, gap = score(clips, truth, z, decisions, source)
        if meta["batch"] == "W28":
            with np.load(folder / "adjusted.npz", allow_pickle=False) as old:
                for c in clips:
                    name = c["clip"]
                    error = np.abs(z[f"{name}_dense_native"] - old[f"new_{name}_projected_edges"])
                    check(error.shape == (59, 4, 4) and np.isfinite(error).all(), "Invalid W28 replay")
                    gap = max(gap, float(error.max()))
    summary = dict(batch=meta["batch"], max_replay_error=gap)
    for kind in ("stop", "slow"):
        group = [r for r in rows if r["kind"] == kind]
        if group:
            summary[kind] = summarize(kind, group, decisions, plans)
    summary["checks"] = checks(summary.get("stop"), summary.get("slow"))
    summary["candidate"] = meta["batch"] == "W28" and gap <= 1e-5 and all(summary["checks"].values())
    write_table(out / "tracks.csv", rows)
    atomic_json(out / "summary.json", summary)
    lines = describe(out, meta, clips, plans, decisions, rows, summary)
    (out / "W29_RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def describe(out, meta, clips, plans, decisions, rows, summary):
    checks = summary["checks"]
    review = meta["batch"] == "W26"
    replay = "hard/full" if review else "hard/full/native"
    if review:
        verdict = "W26 回顾性诊断，不能据此升级为候选。"
    elif summary["candidate"]:
        verdict = "通过本轮筛选，值得在独立数据复验。"
    elif not checks["coverage"] or summary.get("slow", {}).get("n", 0) < 5:
        verdict = "有效日期或对照不足。"
    else:
        verdict = "至少一项筛选或历史回放未通过。"
    if not summary["candidate"]:
        verdict += " 当前证据不足。"
    lines = ["# ReViT W29 关键帧与等预算跨段查询", "", verdict, "",
             f"- 提交 {meta['commit']}，来源 {meta['batch']} 的 {meta['count']} 条，{meta['source']}",
             f"- 来源提交 {meta['source_commit']}，来源清单 SHA-256 {meta['source_files']['manifest.json']}",
             f"- 关键帧清单 SHA-256 {meta['schedule_sha256']}",
             f"- 冻结预测 SHA-256 {meta['frozen']['predictions.npz']}",
             f"- 输出 {out}，dense 的 {replay} 回放最大绝对差 {summary['max_replay_error']:.3g}，上限 1e-5",
             f"- {meta['gpu']}，峰值显存 {meta.get('peak_mib', 0.):.1f} MiB，选帧 {meta['selection_sec']:.1f} s，"
             f"推理阶段含读写及复用 {meta['wall_sec']:.1f} s",
             f"- 实验请求 {meta['windows']} 窗，历史读取 {meta['historical']}，W29 缓存 {meta['cached']}，"
             f"片段内复用 {meta['memory']}，实际新推理 {meta['inferred']}。该计时不能直接用于比较算法速度。",
             "- 筛选项 " + "，".join(f"{k}={'通过' if v else '未通过'}" for k, v in checks.items()),
             "", "dense 原 60 帧，motion 图像去冗余，even 等帧数均匀采样。各自恢复到相同的 59 条边。"
             "表中窗数为每条方法的名义成本。native 为重检后的 W28。raw 为无标注校准的跨段修正。"
             "grid 取三处与目标窗索引跨度相同的位置，实际时间跨度可不同。分数均值表示随机选其中一个的期望，保留重合位置。",
             "", "同组内每日期一票。差值为前者减后者，负值表示误差降低。区间按日期重采样 2 万次，"
             "仅作描述。去优指去掉最有利的一日。历史日期可重复出现，不能外推为跨数据集结论。"]
    for kind, title in (("stop", "停车"), ("slow", "低速行驶")):
        g = summary.get(kind)
        lines += ["", f"## {title}", ""]
        if not g:
            lines.append("来源中没有该组片段，证据不足。")
            continue
        lines += [f"{g['n']} 日，实际删帧 {g['thinned']} 日，motion 选中 {g['target']} 日，"
                  f"测量有效 {g['valid']} 日，实际删帧、四处测量均有效且位置有差异 {g['distinct']} 日。"
                  f"native 触发数 {g['triggers']}。"]
        header = "方法|平移 RPE (m)|ATE (m)|路长对齐 RPE|边 p90|旋转误差|窗数"
        fields = METRICS
        if kind == "stop":
            header += "|段内路程 (m)|尺度跳变绝对值|段外 RPE (m)"
            fields += ("rest", "jump", "moving")
            lines += [f"低运动段参考路程均值 {g['stats']['motion.hard']['gt_rest']:.6f} m。"
                      "尺度跳变取段后和段前预测路程与真值路程比的对数差的绝对值。"]
        lines += table(header, [[key] + [r[f] for f in fields] for key, r in g["stats"].items()])
        results = []
        for key, (a, b) in PAIRS.items():
            r = g["tests"][key]
            def diff(field):
                return r[field]["delta"] if r.get(field) else None

            results.append([a + " − " + b, r["delta"], percent(r["relative"]), r["wins"], r["drop"],
                            r["lower"], r["upper"], r["worst"], r["worst_date"], diff("active"),
                            diff("distinct"), diff("jump"), diff("moving")])
        lines += table("平移 RPE 比较|差 (m)|相对差|胜日|去优|95% 下|95% 上|最差|最差日期|"
                       "选中日差|位置可比日差|跳变差|段外差", results)
        by = {(r["clip"], r["stream"]): {} for r in rows if r["kind"] == kind}
        for r in rows:
            if r["kind"] == kind:
                by[r["clip"], r["stream"]][r["method"]] = r
        daily = []
        for c in clips:
            if c["kind"] != kind:
                continue
            name = c["clip"]
            d = decisions[name, "motion"]
            motion = by[name, "motion"]
            daily.append([c["seq"], name, len(plans[name]["ids"]["motion"]), str(d["target"]),
                          d["amounts"]["target"], by[name, "dense"]["hard"]["rpe"],
                          by[name, "even"]["hard"]["rpe"], motion["hard"]["rpe"], motion["raw"]["rpe"],
                          value(motion, "grid", "rpe"), motion["raw"]["jump"], motion["hard"]["jump"]])
        lines += table("日期|片段|保留帧|目标窗对|修正量|dense.hard|even.hard|motion.hard|"
                       "motion.raw|motion.grid|raw 跳变|hard 跳变", daily)
    return lines
