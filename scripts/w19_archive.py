"""Read-only W17/W18 cache replay. No inference, network, or cache repair."""
import json

import numpy as np

from infer.cache import file_sha256
from scripts import w14_inference as inf
from scripts import w17_graph as graph
from scripts import w17_server as w17
from scripts import w18_reference as ref
from scripts import w18_server as w18
from scripts import w19_bias as bias
from scripts.w13_server import check, sha
from scripts.w16_server import cache_version

PINS = {
    "W17": (w18.SOURCE, w18.PREDICTIONS, w17.PATH_DIGEST, w17.DATES),
    "W18": ("cb9821a01ba5dcfa847e857c5ca7a5d897017e33",
            "f50ea9f79b713e90daa91e243bc96e6d247a2a38202bd4f934d26956883fdf2e", w18.PATH_DIGEST, w18.DATES),
}
NODES = {"W17": graph.NODES, "W18": ref.NODES}
# W17 and W18 use different names for identical schedules.
ORIGINAL = {"s0": "A_chain", "s3": "mid_chain", "center_chain": "center_chain",
            "center_ls": "center_ls", "center_graph": "center_graph"}
EXTRA = ("center_spread", "center_huber")


def read_window(path, version, name, ids, frames):
    expected = sha(json.dumps([version, name, ids, [frames[str(i)] for i in ids]],
                              sort_keys=True).encode())
    check(path.is_file(), f"Missing window cache {path}")
    with np.load(path, allow_pickle=False) as z:
        check(str(z["signature"]) == expected, f"Incorrect window signature {path}")
        w = dict(frame_idxs=ids, T_wc=z["T_wc"])
    check(inf.valid(w, False), f"Bad window {path}")
    return w


def inputs(folder, batch):
    commit, digest, path_hash, dates = PINS[batch]
    meta = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    check(meta["stage"] == "validate" and meta["protocol"] == batch and meta["commit"] == commit
          and set(meta["gt"]) == set(dates) and meta["paths_sha256"] == path_hash,
          f"Incorrect {batch} archive")
    check(file_sha256(folder/"predictions.npz") == meta["predictions_sha256"] == digest,
          f"Changed {batch} predictions.npz")
    check(file_sha256(folder/"images.json") == meta["images_sha256"], f"Changed {batch} images.json")
    images = json.loads((folder/"images.json").read_text(encoding="utf-8"))
    version = cache_version(meta)
    check(version == meta["cache_version"], f"Incorrect {batch} cache version")
    if batch == "W17":
        names = {k for n in ("A", "mid", "center") for k in graph.ORDERS[n]}
        orders = {b: {k: ids for k, ids in graph.orders(b).items() if k in names} for b in graph.BASES}
    else:
        orders = ref.orders()
    data = {}
    for seq in dates:
        for b, calls in orders.items():
            root = folder.parent/"cache"/version/seq/str(b)
            data[seq, b] = {k: read_window(root/(k+".npz"), version, k, ids, images[seq])
                            for k, ids in calls.items()}
    count = sum(map(len, data.values()))
    check(count == (378 if batch == "W17" else 1296), f"Incomplete {batch} cache")
    return data, meta, count


def prepare(folder, batch, calibration=None):
    """Reconstruct historical edges before looking at any target ground truth."""
    data, meta, count = inputs(folder, batch)
    nodes = NODES[batch]
    plans = tuple(ORIGINAL)+EXTRA if batch == "W17" else ref.SLOTS
    records, adjusted = {}, {}
    with np.load(folder/"predictions.npz", allow_pickle=False) as frozen:
        for seq in sorted(meta["gt"]):
            for name in plans:
                if batch == "W17":
                    order, mode = ORIGINAL.get(name, name).split("_")
                    windows = [data[seq, b][k] for b in graph.BASES for k in graph.ORDERS[order]]
                else:
                    windows = [data[seq, b][name[1:]] for b in ref.STARTS]
                    mode = "chain"
                edges, info, rows = graph.fuse(windows, mode, nodes=nodes)
                check(info["extra_components"] == 0, f"Disconnected {batch}/{seq}/{name}")
                if name not in EXTRA:
                    target = frozen[f"{seq}_{ORIGINAL.get(name, name)}" if batch == "W17" else f"{seq}_{name}"]
                    check(target.shape == edges.shape and np.allclose(edges, target, atol=1e-7, rtol=1e-7),
                          f"Replay mismatch {batch}/{seq}/{name}")
                # Consecutive constraints precede all skip links in W17.
                check(all((r["i"], r["j"]) == (i, i+1) for i, r in enumerate(rows[:26])),
                      "Unexpected scale link order")
                x = np.array([rows[0]["log_scale_i"]]+[r["log_scale_j"] for r in rows[:26]])
                records[seq, name] = (windows, x, edges)
                if calibration is not None and name in calibration:
                    for variant, sign in (("correct", 1), ("reverse", -1)):
                        adjusted[f"{seq}_{name}_{variant}"] = bias.adjust(windows, x, nodes, sign*calibration[name])
    return records, adjusted, meta, count
