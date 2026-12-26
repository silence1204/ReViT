"""Check a specific W12 archive and generate the Markdown reply for that run."""
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from itertools import product
from pathlib import Path

from scripts.w12_policy import NEW_BATCHES, NEW_SEQS


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def render(archive, job, rev, gpu):
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, "ZIP 校验失败")
        def read(name):
            return json.loads(z.read(name))
        meta, hw = read("run.json"), read("future/gpu.json")
        require(meta["commit"] == rev and not meta["history_only"] and meta.get("finished_utc"),
                "版本不符或实验未完成")
        require(hashlib.sha256(z.read("future/choices.csv")).hexdigest() == meta["choices_sha256"],
                "选择记录哈希不一致")
        require(hashlib.sha256(z.read("future/timeline.json")).hexdigest() == meta["timeline_sha256"],
                "时间轴记录哈希不一致")
        audit = read("future/timeline.json")["batches"]
        wanted = {(r["seq"], r["batch_id"]) for r in audit if r["eligible"]}
        require(meta["protocol"] == "W12-R1" and len(audit) == 6
                and wanted == set(product(NEW_SEQS, NEW_BATCHES))
                and sorted(wanted) == [tuple(pair) for pair in meta["batches"]],
                "时间轴与实际执行批次不一致")
        n = 5 * len(wanted)
        stats = read("future/inference.json")
        require(stats["n_clips"] == n and stats["n_action_windows"] == 2 * n
                and stats["status_counts"] == {"ok": 5 * n},
                "候选窗或动作记录不全")
        summary = read("future/summary.json")
        metrics = list(csv.DictReader(io.StringIO(z.read("future/metrics.csv").decode("utf-8-sig"))))
        subsets = {k: read("future/" + k + "/summary.json") for k in ("original20", "extension10")}
        hist = {k: read("lodo/" + k + "/summary.json") for k in ("w9", "w11")}
        random = next(r for r in read("future/random.json") if r["date"] == "ALL")
    results = {r["policy"]: r for r in summary["overall"]}
    controls = ["A", "fixed_T", "low_confidence", "geometry_risk", "matched_scale", "oracle_gain"]
    require(set(controls + ["gain_rank"]) <= results.keys(), "主方法或对照缺失")
    for name, row in results.items():
        expected = 0 if name in ("A", "matched_scale") else 3 * len(wanted)
        require(row["n"] == n and row["calls"] == expected and math.isfinite(row["mean_m"]),
                "片段数、预算或误差异常 " + name)
    batches = [r for r in metrics if r["scope"] == "batch" and r["policy"] == "gain_rank"]
    require({(r["seq"], int(r["batch_id"])) for r in batches} == wanted
            and len(batches) == len(wanted) and
            all(int(r["n"]) == 5 and int(r["calls"]) == 3 for r in batches), "批次预算错误")
    lines = [f"# ReViT {meta['protocol']} 实验回执", "",
             f"**已核验 {len(wanted)}/6 批，{n}/30 段，覆盖 {len({s for s, _ in wanted})}/2 个新时段日期。**", "",
             f"- 提交：{rev}", f"- 完成时间：{meta['finished_utc']}",
             f"- GPU：{gpu}，{hw['device']}，PyTorch {hw['torch']}",
             f"- 本轮新推候选窗：{stats['newly_inferred']}，复用：{stats['cache_hits']}",
             f"- 原始 ZIP：{archive}", f"- 日志：{job}/run.log",
             "", "## 推理前时间轴检查", "",
             "|日期|总帧数|批次|起止帧|处理|",
             "|---|---:|---:|---|---|"]
    for r in audit:
        reason = "纳入" if r["eligible"] else "排除 " + ", ".join(r["reasons"])
        lines.append(f"|{r['seq']}|{r['rows']}|{r['batch_id']}|{r['start']}..{r['end']}|"
                     f"{reason}|")
    lines += ["", f"## 新时段 {n} 段", "",
             "|策略|平移 RPE 均值 m|P90 m|固定尺度 m|ATE m|旋转 °|获益|受损|额外窗|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        values = [format(r[k], ".6f") for k in ("mean_m","p90_m","fixed_scale_m","ate_m","rot_deg")]
        lines.append("|" + "|".join([name] + values + [str(r[k]) for k in ("helped","harmed","calls")]) + "|")
    lines += ["", f"随机策略精确期望均值为 {random['mean_rpe_trans']:.6f} m。",
              "", "## 主方法减去对照，负值表示主方法误差更低", "",
              "|对照|全体差值 m|去最大收益段差值 m|逐批胜/平/负|逐日期胜/平/负|",
              "|---|---:|---:|---|---|"]
    for name in controls:
        d = summary["gain_rank_minus_control_m"][name]
        counts = ["/".join(str(d[s][k]) for k in ("wins","ties","losses")) for s in ("batch","date")]
        lines.append(f"|{name}|{d['all']:.6f}|{d['drop_max']:.6f}|{counts[0]}|{counts[1]}|")
    lines += ["", "剔除记录：" + json.dumps(summary["removed"], ensure_ascii=False),
              "", "## 逐批平移 RPE 均值，单位 m", "",
              "|日期|批次|主方法|A|固定 T|低置信度|免费重定标|", "|---|---|---:|---:|---:|---:|---:|"]
    for b in batches:
        rows = {r["policy"]: float(r["mean_m"]) for r in metrics if r["scope"] == "batch"
                and (r["seq"],r["batch_id"]) == (b["seq"],b["batch_id"])}
        vals = [f"{rows[k]:.6f}" for k in ("gain_rank","A","fixed_T","low_confidence","matched_scale")]
        lines.append("|" + "|".join([b["seq"],b["batch_id"]] + vals) + "|")
    lines += ["", "## 分段检查，平移 RPE 均值，单位 m", "",
              "|范围|主方法|A|固定 T|低置信度|免费重定标|", "|---|---:|---:|---:|---:|---:|"]
    for name, h in subsets.items():
        subset = {r["policy"]: r for r in h["overall"]}
        count = 20 if name == "original20" else 10
        require(subset["gain_rank"]["n"] == count, "子集规模错误")
        vals = [f"{subset[k]['mean_m']:.6f}" for k in
                ("gain_rank", "A", "fixed_T", "low_confidence", "matched_scale")]
        lines.append("|" + name + "|" + "|".join(vals) + "|")
    lines += ["", "## 历史日期留一复核，单位 m", "",
              "|数据|主方法|A|固定 T|低置信度|", "|---|---:|---:|---:|---:|"]
    for name, h in hist.items():
        old = {r["policy"]: r["mean_m"] for r in h["overall"]}
        lines.append("|" + name + "|" + "|".join(f"{old[k]:.6f}" for k in
                     ("gain_rank","A","fixed_T","low_confidence")) + "|")
    lines += ["", "新时段只覆盖两条开发路线，12 月 18 日仅用于历史数据。不能据此推断独立路线表现。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    archive, job, rev, gpu = sys.argv[1:]
    dest = Path(job) / "W12_RESULT.md"
    dest.write_text(render(archive, job, rev, gpu), encoding="utf-8")
    print("成功，请回传", dest)
