"""One Markdown receipt for the server operator. All values come from the replay."""
import numpy as np


def write_report(out, commit, main, scores, losses, groups, weights, totals, gaps):
    keys = sorted(scores)
    batches = {pair: [c["key"] for c in items] for pair, items in groups.items()}
    dates = sorted({k[0] for k in keys})

    def mean(method, subset):
        return float(np.mean([scores[k][method]["rpe"] for k in subset]))

    def gain(k):
        return scores[k]["A"]["rpe"] - scores[k][main]["rpe"]

    removed = max(keys, key=lambda k: losses[k]["A"] - min(losses[k]["H"], losses[k]["T"]))
    best = max(keys, key=gain)
    lines = ["# ReViT W13 缓存回放回执", "", f"- 提交：{commit}", f"- 输出：{out}",
             "- W12-R1 的 150 条动作核验通过。复用两条路线的 30 段，没有新增 GPU 推理。",
             f"- 预定主方法：{main}。负差值代表主方法误差较低。",
             "", "## 策略对比", "",
             "|策略|平移 RPE m|P90 m|固定尺度 m|ATE m|旋转 °|获益|受损|最差收益 m|预算|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in totals.items():
        values = [format(r[m], ".6f") for m in ("mean", "p90", "fixed", "ate", "rot")]
        values.extend([str(r["helped"]), str(r["harmed"]), f"{r['worst']:.6f}", str(r["calls"])])
        lines.append("|" + "|".join([name] + values) + "|")
    lines += ["", "## 分配与权重", "", "|选法|H|T|权重为 0|中间权重|权重为 1|平均权重|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name in gaps:
        records = [r for r in weights if r["selector"] == name]
        h = sum(r["side"] == "H" for r in records)
        a = np.array([r["alpha"] for r in records])
        lines.append(f"|{name}|{h}|{len(a)-h}|{sum(a==0)}|{sum((a>0)&(a<1))}|"
                     f"{sum(a==1)}|{a.mean():.4f}|")
    lines += ["", "## 硬替换误差分解，单位 m", "",
              "先固定已选片段并让真值选侧，再允许真值重新选段。后两列为单独诊断。",
              "", "|选法|原误差|同段最优侧|全最优|选侧损失|选段损失|事后拒绝有害动作|只选 T 最优段|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, d in gaps.items():
        vals = [f"{d[m]:.6f}" for m in ("raw", "best_side", "oracle", "side_gap",
                                         "selection_gap", "oracle_keep", "best_tail")]
        lines.append("|" + "|".join([name] + vals) + "|")
    controls = ["A", "fixed_T_hard", "gain_rank_hard", "fixed_T_adaptive",
                "gain_rank_adaptive", "motion_hard", "motion_half", "motion_smooth", "motion_scale"]
    lines += ["", "## 主方法减去对照，单位 m", "",
              f"原动作最大收益段为 {removed}。主方法相对 A 最佳段为 {best}。各自剔除一次，不补位。",
              "", "|对照|全体|去原最大|去主方法最佳|胜/平/负（批）|日期一|日期二|",
              "|---|---:|---:|---:|---|---:|---:|"]
    for control in controls:
        def diff(subset):
            return mean(main, subset) - mean(control, subset)
        deltas = np.array([diff(v) for v in batches.values()])
        wins = f"{sum(deltas < -1e-10)}/{sum(abs(deltas) <= 1e-10)}/{sum(deltas > 1e-10)}"
        subset_diffs = [diff([k for k in keys if k != x]) for x in (None, removed, best)]
        by_date = [diff([k for k in keys if k[0] == d]) for d in dates]
        lines.append("|" + "|".join([control] + [f"{v:.6f}" for v in subset_diffs] +
                                    [wins] + [f"{v:.6f}" for v in by_date]) + "|")
    lines += ["", "## 逐批平移 RPE，日期按时间排序，单位 m", "",
              "|日期|批次|主方法|A|固定 T|W12|等权平移|免费平滑|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (seq, b), subset in batches.items():
        values = [f"{mean(m, subset):.6f}" for m in (main, "A", "fixed_T_hard",
                                                   "gain_rank_hard", "motion_half", "motion_smooth")]
        lines.append("|" + "|".join([seq, str(b)] + values) + "|")
    lines += ["", "## 主方法实际调用（按相对 A 收益从低到高）", "",
              "|日期|批|起点|侧|权重|A 误差 m|硬替换收益 m|融合收益 m|免费平滑收益 m|",
              "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    chosen = {(r["seq"], r["group"], r["stride"], r["base"]): r
              for r in weights if r["selector"] == "motion"}
    for k in sorted(chosen, key=gain):
        r = chosen[k]
        a = scores[k]["A"]["rpe"]
        lines.append(f"|{k[0]}|{r['batch_id']}|{k[3]}|{r['side']}|{r['alpha']:.4f}|{a:.6f}|"
                     f"{a-scores[k]['motion_hard']['rpe']:.6f}|{gain(k):.6f}|"
                     f"{a-scores[k]['motion_smooth']['rpe']:.6f}|")
    lines += ["", "本轮使用已经查看过的开发样本。硬替换真值上限仅针对原动作集合，"
              "不约束融合结果。若免费平滑表现相当，不能据此主张额外推理带来收益。"]
    (out / "W13_RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
