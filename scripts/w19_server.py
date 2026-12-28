"""W19 CPU-only analysis of reference bias and scale error propagation."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from infer.cache import file_sha256
from scripts import w17_report as metrics
from scripts import w18_reference as ref
from scripts import w18_report as past
from scripts import w18_server as old
from scripts import w19_archive as archive
from scripts import w19_bias as bias
from scripts import w19_report as report
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check

EXPECTED = {
    "W17": {name: past.ARCHIVE[key] for name, key in archive.ORIGINAL.items()},
    "W18": {"s0": (3.315436, 24.732786),
            "s1": (2.515616, 20.254362),
            "s2": (1.676187, 12.605031),
            "s3": (1.601842, 15.769778),
            "s4": (1.507955, 15.322253),
            "s5": (1.329648, 12.295874),
            "s6": (2.672806, 25.953546),
            "s7": (4.256459, 35.995015)},
}


def check_means(batch, tracks):
    for method, expected in EXPECTED[batch].items():
        rows = [r for r in tracks if r["method"] == method]
        observed = [np.mean([r[k] for r in rows]) for k in ("rpe", "ate")]
        check(len(rows) == 6 and np.allclose(observed, expected, atol=5.1e-7, rtol=0),
              f"Mean mismatch {batch}/{method}: {observed}")


def analyze(batch, records, truth, transfer):
    nodes = archive.NODES[batch]
    methods = tuple(archive.ORIGINAL)+archive.EXTRA if batch == "W17" else ref.SLOTS
    result = dict(tracks=[], windows=[], swaps=[], matches=[], transfer=[])
    for seq, gt in sorted(truth.items()):
        states, scores = {}, {}
        for name in methods:
            windows, x, edges = records[seq, name]
            state = states[name] = bias.factor(windows, x, gt, nodes, "path")
            m = scores[name] = metrics.long_metrics(edges, gt, nodes)
            result["tracks"].append(dict(seq=seq, method=name, **m, **bias.propagation(state)))
            for i, (valid, offset) in enumerate(zip(state["valid"], state["residual"])):
                eligible = valid and i > 0 and state["valid"][i-1]
                result["windows"].append(dict(seq=seq, method=name, window=i, valid=int(valid),
                    log_scale=float(x[i]), base_log=float(state["base"][i]),
                    centered_residual=float(offset) if valid else None,
                    signed_increment=float(offset-state["residual"][i-1]) if eligible else None))
        for norm in ("path", "rms"):
            pair = [states[n] if norm == "path" else bias.factor(*records[seq, n][:2], gt, nodes, norm)
                    for n in ("s0", "s3")]
            split = bias.swap(*pair, gt)
            check(np.allclose([split["e00"], split["e33"]], [scores[n]["rpe"] for n in ("s0", "s3")],
                              atol=1e-7, rtol=1e-7), f"Diagonal failed {batch}/{seq}/{norm}")
            result["swaps"].append(dict(seq=seq, norm=norm, **split))
        if batch == "W18":
            matched = bias.distance_profile([states[n] for n in ref.SLOTS])
            result["matches"].extend(dict(seq=seq, **r) for r in matched)
        if transfer is not None:
            for n in ("s0", "s3"):
                for variant in ("native", "correct", "reverse"):
                    m = scores[n] if variant == "native" else metrics.long_metrics(
                        transfer[f"{seq}_{n}_{variant}"], gt, nodes)
                    result["transfer"].append(dict(seq=seq, method=n, variant=variant, **m))
        print(f"W19 scored {batch} {seq}", flush=True)
    check_means(batch, result["tracks"])
    return {key: rows for key, rows in result.items() if rows}


def process(folder, batch, root, out, meta, calibration):
    records, adjusted, prior, count = archive.prepare(folder, batch, calibration)
    meta["sources"][batch] = dict(folder=str(folder), commit=prior["commit"], windows=count,
                                  predictions_sha256=prior["predictions_sha256"], gt=prior["gt"],
                                  cache_version=prior["cache_version"])
    print(f"W19 replay OK {batch} {count} windows", flush=True)
    if calibration is not None:
        check(batch == "W18" and len(adjusted) == 24, "Bad transfer plan")
        np.savez_compressed(out/"transfer.npz", **adjusted)
        meta["transfer_sha256"] = file_sha256(out/"transfer.npz")
    atomic_json(out/"run.json", meta)
    # All target interventions that do not require GT are now frozen on disk.
    truth = old.load_truth(root, prior["gt"])
    if calibration is None:
        result = analyze(batch, records, truth, None)
    else:
        with np.load(out/"transfer.npz", allow_pickle=False) as transfer:
            result = analyze(batch, records, truth, transfer)
    for key, rows in result.items():
        write_table(out/f"{batch}_{key}.csv", rows)
    return result


def verify(out, meta, results):
    for batch, tables in results.items():
        dates = set(archive.PINS[batch][3])
        n = 42 if batch == "W17" else 48
        sizes = dict(tracks=n, windows=n*27, swaps=12)
        if batch == "W18":
            sizes["matches"] = len(tables["matches"])
            if "W17" in results:
                sizes["transfer"] = 36
        check(set(tables) == set(sizes), "Output tables missing")
        for key, count in sizes.items():
            with (out/f"{batch}_{key}.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            check(len(rows) == count and {r["seq"] for r in rows} == dates, f"Incomplete {batch}/{key}")
    for key, name in (("transfer", "transfer.npz"), ("calibration", "calibration.json")):
        if key+"_sha256" in meta:
            check(file_sha256(out/name) == meta[key+"_sha256"], f"Changed {name}")
    check(meta["commit"] in (out/"W19_RESULT.md").read_text(encoding="utf-8"), "Missing revision")
    summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
    check(set(summary) == set(results), "Incomplete report")


def run(args):
    out = args.out_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W19 output", out, flush=True)
    root = args.boreas_root.resolve()
    meta = dict(protocol="W19", commit=old.revision(), sources={})
    results, calibration = {}, None
    check(set(archive.PINS["W17"][3]).isdisjoint(archive.PINS["W18"][3]), "Date overlap")
    if args.w17_dir is not None:
        results["W17"] = process(args.w17_dir.resolve(), "W17", root, out, meta, None)
        calibration = bias.calibrate(results["W17"]["tracks"])
        atomic_json(out/"calibration.json", calibration)
        meta["calibration_sha256"] = file_sha256(out/"calibration.json")
    if args.w18_dir is not None:
        results["W18"] = process(args.w18_dir.resolve(), "W18", root, out, meta, calibration)
    check(results, "Provide --w17-dir and/or --w18-dir")
    atomic_json(out/"run.json", meta)
    report.generate(out, meta, results, calibration)
    verify(out, meta, results)
    print("W19 verified", "+".join(results), flush=True)
    print("W19 complete. Return", out/"W19_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w17-dir", type=Path)
    parser.add_argument("--w18-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--boreas-root", type=Path, default=Path("/var/tmp/ljq2/data/boreas"))
    run(parser.parse_args())
