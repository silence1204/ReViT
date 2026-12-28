"""W21. Replay immutable W20 predictions on the CPU and score after freezing all variants."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from infer.cache import file_sha256
from scripts import w18_server as old
from scripts import w19_archive as archive
from scripts import w21_report as report
from scripts import w21_transport as t
from scripts.w9_action_manifest import atomic_json
from scripts.w12_policy import write_table
from scripts.w13_server import check

SOURCE = "8ece3e4777eabf2628270b539fb3f3b3817b17cb"
DIGEST = "46fbf3ba3dbe9b8c81b3097addb2f2333aa43ec01c55f3a528859eaf58a01a6d"


def read_history(folder):
    meta = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    dates = {s for group in archive.PINS.values() for s in group[3]}
    check(meta["protocol"] == "W20" and meta["stage"] == "validate" and meta["commit"] == SOURCE
          and len(dates) == 12 and set(meta["gt"]) == dates, "Wrong W20 run or dates")
    check(file_sha256(folder/"predictions.npz") == meta["frozen"]["predictions.npz"] == DIGEST,
          "Wrong W20 predictions")
    return meta["gt"]


def freeze(folder, out):
    products, links = {}, []
    with np.load(folder/"predictions.npz", allow_pickle=False) as data:
        for batch, pin in archive.PINS.items():
            for seq in pin[3]:
                for mode, slot in t.SLOTS.items():
                    key = f"{seq}_{mode}_"
                    rec = {k: data[key+k] for k in ("vectors", "edges", "x", "extra")}
                    predictions, rows = t.predict(rec, slot)
                    links.extend(dict(batch=batch, seq=seq, mode=mode, **r) for r in rows)
                    products[key+"vectors"] = rec["vectors"]
                    for name in t.variants(mode):
                        x, edges = predictions[name]
                        products[key+name+"_x"] = x
                        products[key+name+"_edges"] = edges
                # Separate diagnostic products. Never feed swapped paths to a method.
                for a, b in t.PAIRS:
                    for local, donor in ((a, b), (b, a)):
                        cur, other = f"{seq}_{local}_", f"{seq}_{donor}_"
                        for name in ("chain", "full"):
                            products[cur+name+"_swap"] = t.exchange(
                                products[cur+"vectors"], products[cur+name+"_edges"],
                                products[other+"vectors"], products[other+name+"_x"],
                                t.SLOTS[local], t.METHODS[name][1])
                print(f"W21 replay {batch} {seq}", flush=True)
    check(len(links) == 1248 and file_sha256(folder/"predictions.npz") == DIGEST, "W20 replay failed")
    np.savez_compressed(out/"predictions.npz", **products)
    write_table(out/"transport.csv", links)
    return {k: file_sha256(out/k) for k in ("predictions.npz", "transport.csv")}


def verify(out, meta):
    for key, value in meta["frozen"].items():
        check(file_sha256(out/key) == value, f"Changed {key}")
    days = {(batch, s) for batch, pin in archive.PINS.items() for s in pin[3]}
    orders = {(b, s, a, n) for b, s in days for a, _ in t.PAIRS for n in ("chain", "full")}
    tracks = {(b, s, m, n) for b, s in days for m in t.SLOTS for n in t.variants(m)}
    links = {(b, s, m, str(i)) for b, s in days for m in t.SLOTS for i in range(26)}

    def rows(key):
        with (out/(key+".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    for name, expected in (("tracks", tracks), ("orders", orders), ("transport", links)):
        found = [(r["batch"], r["seq"], r["mode"], r["link" if name == "transport" else "method"])
                 for r in rows(name)]
        check(len(found) == len(expected) and set(found) == expected, f"Incomplete {name}")
    intervals = rows("intervals")
    keys = [(r["batch"], r["seq"], r["mode"], r["method"]) for r in intervals]
    check(set(keys) == orders, "Missing order intervals")
    for row in rows("orders"):
        key = tuple(row[k] for k in ("batch", "seq", "mode", "method"))
        pairs = [(int(r["start"]), int(r["end"])) for k, r in zip(keys, intervals) if k == key]
        check(len(pairs) == int(row["valid_windows"])-1 and all(0 <= i < j < 27 for i, j in pairs)
              and all(a[1] == b[0] for a, b in zip(pairs, pairs[1:])), "Incomplete order intervals")
    summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
    check(set(summary) == set(archive.PINS) and meta["commit"] in (out/"W21_RESULT.md").read_text(
        encoding="utf-8"), "Incomplete W21 report")


def run(args):
    out = args.out_dir.resolve()/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print("W21 output", out, flush=True)
    folder = args.w20_dir.resolve()
    gt = read_history(folder)
    meta = dict(protocol="W21", commit=old.revision(), source=SOURCE, folder=str(folder),
                predictions_sha256=DIGEST, gt=gt, frozen=freeze(folder, out))
    atomic_json(out/"run.json", meta)
    print("W21 frozen 12 dates, 48 source tracks, 1248 links", flush=True)
    truth = old.load_truth(args.boreas_root.resolve(), gt)
    report.generate(out, meta, truth)
    verify(out, meta)
    print("W21 verified W17+W18", flush=True)
    print("W21 complete. Return", out/"W21_RESULT.md", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w20-dir", required=True, type=Path)
    parser.add_argument("--boreas-root", type=Path, default=Path("/var/tmp/ljq2/data/boreas"))
    parser.add_argument("--out-dir", required=True, type=Path)
    run(parser.parse_args())
