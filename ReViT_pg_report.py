"""汇总 w6 开发集/留出集结果，输出逐段配对 CSV 与统计 JSON。"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

DEV = (
    "boreas-2020-11-26-13-58",
    "boreas-2020-12-01-13-26",
    "boreas-2020-12-18-13-44",
)
HOLD = (
    "boreas-2021-01-15-12-17",
    "boreas-2021-02-02-14-07",
    "boreas-2021-03-02-13-38",
)
GROUP_BASE = {0: 1000, 4: 2200, 8: 3400, 12: 4600, 16: 5800}
STRIDES = (1, 5, 20)
STATIC_SEQ = "boreas-2021-02-02-14-07"
STATIC_GROUP = 4
METHODS = ("B0_fixed", "B2_equal", "PG-adj", "PG0")
SLUG = {"B0_fixed": "B0", "B2_equal": "B2", "PG-adj": "PG_adj", "PG0": "PG0"}
COMPARISONS = (
    ("B2_minus_B0", "B2_equal", "B0_fixed"),
    ("PG_adj_minus_B2", "PG-adj", "B2_equal"),
    ("PG0_minus_PG_adj", "PG0", "PG-adj"),
    ("PG0_minus_B2", "PG0", "B2_equal"),
)
VALUE_FIELDS = ("ate", "rpe_rot", "rpe_trans", "sim3_scale", "runtime_sec")
INT_FIELDS = ("solver_nfev", "solver_status")


def expected_keys(sequences):
    return {(seq, group, stride, base)
            for seq in sequences
            for group, base in GROUP_BASE.items()
            for stride in STRIDES}


def key_text(key):
    return f"{key[0]} g{key[1]} s{key[2]} b{key[3]}"


def optional_float(value):
    return float(value) if value not in (None, "") else None


def load_result(directory, dataset, sequences):
    csv_path = os.path.join(directory, "pose_graph_per_clip.csv")
    json_path = os.path.join(directory, "pose_graph_summary.json")
    with open(csv_path, newline="") as f:
        raw_rows = list(csv.DictReader(f))
    with open(json_path) as f:
        summary = json.load(f)
    expected = expected_keys(sequences)
    rows = {}
    methods = defaultdict(dict)
    actual_keys = set()
    for raw in raw_rows:
        key = (raw["seq"], int(raw["group"]), int(raw["stride"]), int(raw["base"]))
        method = raw["method"]
        if method not in METHODS:
            raise ValueError(f"{dataset}: 未知方法 {method}")
        if (key, method) in rows:
            raise ValueError(f"{dataset}: 重复行 {key_text(key)} {method}")
        row = {"key": key, "method": method}
        for field in VALUE_FIELDS:
            row[field] = optional_float(raw.get(field))
        for field in INT_FIELDS:
            value = raw.get(field)
            row[field] = int(value) if value not in (None, "") else None
        success = raw.get("solver_success")
        row["solver_success"] = (success in ("True", "true", "1")
                                 if success not in (None, "") else None)
        rows[(key, method)] = row
        methods[method][key] = row
        actual_keys.add(key)
    extra = sorted(actual_keys - expected)
    coverage = {}
    print(f"\n[{dataset}] 目录: {os.path.abspath(directory)}")
    print(f"计划片段 {len(expected)}, 实际行 {len(raw_rows)}, 额外片段 {len(extra)}")
    for method in METHODS:
        missing = sorted(expected - set(methods[method]))
        failed = sorted(key for key, row in methods[method].items()
                        if key in expected and method.startswith("PG")
                        and row["solver_success"] is not True)
        coverage[method] = {
            "coverage": len(expected & set(methods[method])),
            "expected": len(expected),
            "missing": [key_text(key) for key in missing],
            "failed": [key_text(key) for key in failed],
        }
        print(f"  {method:<10} coverage={len(expected & set(methods[method]))}/{len(expected)} "
              f"missing={len(missing)} failed={len(failed)}")
    for key in extra:
        print(f"  额外片段: {key_text(key)}")
    print(f"  噪声尺度: {summary.get('noise_scales')}")
    print(f"  尺度来源: {summary.get('noise_scales_source')}")
    print(f"  求解器: {summary.get('solver')}, max_nfev={summary.get('max_nfev')}, "
          f"tol={summary.get('tol')}")
    return {
        "dataset": dataset, "directory": os.path.abspath(directory),
        "expected": expected, "rows": rows, "coverage": coverage,
        "extra": [key_text(key) for key in extra], "summary": summary,
    }


def method_converged(row):
    return not row["method"].startswith("PG") or row["solver_success"] is True


def aggregate(values):
    if not values:
        return {"mean": None, "median": None, "p90": None}
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()), "median": float(np.median(array)),
            "p90": float(np.percentile(array, 90))}


def comparison_stats(pairs, method, reference):
    deltas = [current["ate"] - baseline["ate"] for current, baseline in pairs]
    wins = [current["ate"] < baseline["ate"] for current, baseline in pairs]
    return {
        "n": len(pairs),
        "mean_delta_mm": float(np.mean(deltas) * 1000) if deltas else None,
        "median_delta_mm": float(np.median(deltas) * 1000) if deltas else None,
        "win_rate": float(np.mean(wins)) if wins else None,
        "method": method,
        "reference": reference,
        "method_ate": aggregate([current["ate"] for current, _ in pairs]),
        "reference_ate": aggregate([baseline["ate"] for _, baseline in pairs]),
    }


def print_stats(title, stats):
    print(f"\n{title}")
    print(f"{'比较':<20}{'n':>4}{'均值差mm':>12}{'中位差mm':>12}{'胜率':>8}"
          f"{'方法ATE':>11}{'参照ATE':>11}{'方法P90':>11}{'参照P90':>11}")
    for name, _, _ in COMPARISONS:
        r = stats[name]
        if not r["n"]:
            print(f"{name:<20}{0:>4}")
            continue
        print(f"{name:<20}{r['n']:>4}{r['mean_delta_mm']:>12.4f}"
              f"{r['median_delta_mm']:>12.4f}{r['win_rate']:>8.3f}"
              f"{r['method_ate']['mean']:>11.6f}{r['reference_ate']['mean']:>11.6f}"
              f"{r['method_ate']['p90']:>11.6f}{r['reference_ate']['p90']:>11.6f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--holdout")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    results = [load_result(args.dev, "dev", DEV)]
    if args.holdout:
        results.append(load_result(args.holdout, "holdout", HOLD))

    fields = ["dataset", "seq", "group", "stride", "base", "subset"]
    for method in METHODS:
        slug = SLUG[method]
        fields.extend([f"{slug}_{field}" for field in VALUE_FIELDS])
        fields.extend([f"{slug}_{field}" for field in INT_FIELDS])
        fields.append(f"{slug}_solver_success")
    fields.extend([f"delta_{name}_m" for name, _, _ in COMPARISONS])
    output_rows = []
    report = {"datasets": {}, "comparisons": {}}
    for result in results:
        dataset = result["dataset"]
        subsets = ("all", "motion", "static") if dataset == "holdout" else ("all",)
        dataset_rows = []
        for key in sorted(result["expected"]):
            seq, group, stride, base = key
            subset = "static" if seq == STATIC_SEQ and group == STATIC_GROUP else "motion"
            out = {"dataset": dataset, "seq": seq, "group": group,
                   "stride": stride, "base": base, "subset": subset}
            for method in METHODS:
                slug = SLUG[method]
                row = result["rows"].get((key, method))
                for field in VALUE_FIELDS + INT_FIELDS + ("solver_success",):
                    out[f"{slug}_{field}"] = row[field] if row is not None else None
            for name, method, reference in COMPARISONS:
                current = result["rows"].get((key, method))
                baseline = result["rows"].get((key, reference))
                out[f"delta_{name}_m"] = (current["ate"] - baseline["ate"]
                                               if current and baseline else None)
            dataset_rows.append((key, subset, out))
            output_rows.append(out)
        report["datasets"][dataset] = {
            "directory": result["directory"], "coverage": result["coverage"],
            "extra": result["extra"], "noise_scales": result["summary"].get("noise_scales"),
            "noise_scales_source": result["summary"].get("noise_scales_source"),
            "solver": result["summary"].get("solver"),
            "max_nfev": result["summary"].get("max_nfev"),
            "tol": result["summary"].get("tol"),
        }
        report["comparisons"][dataset] = {}
        for subset in subsets:
            selected = [item for item in dataset_rows
                        if subset == "all" or item[1] == subset]
            report["comparisons"][dataset][subset] = {}
            for mode in ("all_pairs", "converged_pairs"):
                stats = {}
                for name, method, reference in COMPARISONS:
                    pairs = []
                    for key, _, _ in selected:
                        current = result["rows"].get((key, method))
                        baseline = result["rows"].get((key, reference))
                        if current is None or baseline is None:
                            continue
                        if mode == "converged_pairs" and not (method_converged(current)
                                                              and method_converged(baseline)):
                            continue
                        pairs.append((current, baseline))
                    stats[name] = comparison_stats(pairs, method, reference)
                report["comparisons"][dataset][subset][mode] = stats
                print_stats(f"{dataset} / {subset} / {mode}", stats)

    if len(results) == 2:
        dev, hold = results
        scale_names = ("rot_rad", "trans_normalized")
        scale_match = all(dev["summary"]["noise_scales"][name] == hold["summary"]["noise_scales"][name]
                          for name in scale_names)
        solver_match = all(dev["summary"].get(name) == hold["summary"].get(name)
                           for name in ("solver", "max_nfev", "tol"))
        frozen_source = "当前输入" not in str(hold["summary"].get("noise_scales_source"))
        report["holdout_freezing"] = {
            "scale_match": scale_match, "solver_match": solver_match,
            "external_noise_source": frozen_source,
            "passed": scale_match and solver_match and frozen_source,
        }
        print(f"\n留出集冻结检查: {report['holdout_freezing']}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)
    summary_path = os.path.splitext(args.out)[0] + "_summary.json"
    with open(summary_path, "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"\n输出: {os.path.abspath(args.out)}")
    print(f"统计: {os.path.abspath(summary_path)}")


if __name__ == "__main__":
    main()
