"""生成并核查 W9 开发集首尾补窗清单；--fetch 只下载清单中的缺图。"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEV_SEQS = (
    "boreas-2020-11-26-13-58",
    "boreas-2020-12-01-13-26",
    "boreas-2020-12-18-13-44",
)
GROUPS = (0, 4, 8, 12, 16)
STRIDE = 20
REF_OFFSET = 2
ACTION_SPECS = {
    "H": {
        "rel_idxs": (0, 10, 20, 30, 40, 60, 80, 100),
        "replace_edges": (0, 1),
        "anchor_edges": (2, 3, 4),
        "source_offset": 0,
        "target_nodes": (0, 1, 2),
    },
    "T": {
        "rel_idxs": (120, 140, 160, 180, 190, 200, 210, 220),
        "replace_edges": (9, 10),
        "anchor_edges": (6, 7, 8),
        "source_offset": 4,
        "target_nodes": (9, 10, 11),
    },
}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def atomic_lines(path, lines):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.writelines(line + "\n" for line in lines)
    os.replace(tmp, path)


def image_timeline(boreas_root, seq):
    path = Path(boreas_root) / seq / "applanix" / "camera_poses.csv"
    with path.open(newline="") as f:
        return [int(row["GPSTime"]) for row in csv.DictReader(f)]


def select_original_windows(manifest):
    expected = {(seq, group, offset) for seq in DEV_SEQS for group in GROUPS
                for offset in (0, 2, 4)}
    found = {}
    for row in manifest:
        key = (row["seq"], int(row["group"]), int(row["offset"]))
        if int(row["stride"]) != STRIDE or key not in expected:
            continue
        if key in found:
            raise ValueError(f"重复原窗口：{key}")
        found[key] = row
    missing = sorted(expected - set(found))
    if missing:
        raise ValueError(f"缺少 {len(missing)} 个原窗口：{missing[:5]}")
    for key, row in found.items():
        if not row.get("ready", True):
            raise ValueError(f"原窗口未就绪：{key}")
    return found


def build_records(manifest, boreas_root):
    originals = select_original_windows(manifest)
    records = []
    checked_original_frames = 0
    for seq in DEV_SEQS:
        timeline = image_timeline(boreas_root, seq)
        for group in GROUPS:
            sample = originals[(seq, group, 0)]
            base = int(sample["base_idx"])
            for offset in (0, 2, 4):
                original = originals[(seq, group, offset)]
                expected_idxs = [base + offset * STRIDE + k * STRIDE for k in range(8)]
                if [int(v) for v in original["frame_idxs"]] != expected_idxs:
                    raise ValueError(f"原窗口帧索引不符：{seq} g{group} off{offset}")
                expected_ts = [timeline[i] for i in expected_idxs]
                if [int(v) for v in original["timestamps"]] != expected_ts:
                    raise ValueError(f"原窗口时间戳不符：{seq} g{group} off{offset}")
                checked_original_frames += len(expected_idxs)
            for action, spec in ACTION_SPECS.items():
                frame_idxs = [base + rel for rel in spec["rel_idxs"]]
                if frame_idxs[-1] >= len(timeline):
                    raise IndexError(f"{seq} g{group} {action} 末帧超出完整时间轴")
                timestamps = [timeline[i] for i in frame_idxs]
                paths_rel = [f"{seq}/camera/{ts}.png" for ts in timestamps]
                records.append({
                    "seq": seq,
                    "group": group,
                    "stride": STRIDE,
                    "base_idx": base,
                    "action": action,
                    "stage": "pilot" if group == 0 else "expand",
                    "frame_idxs": frame_idxs,
                    "timestamps": timestamps,
                    "paths_rel": paths_rel,
                    "replace_edges": list(spec["replace_edges"]),
                    "anchor_edges": list(spec["anchor_edges"]),
                    "target_nodes": list(spec["target_nodes"]),
                    "source_offset": spec["source_offset"],
                    "ref_offset": REF_OFFSET,
                })
    if len(records) != 30 or checked_original_frames != 360:
        raise AssertionError("W9 清单规模或原窗口核查数量异常")
    return records


def missing_paths(records, boreas_root):
    root = Path(boreas_root)
    return sorted({p for row in records for p in row["paths_rel"]
                   if not (root / p).is_file()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, help="原 bgroup_manifest.json")
    ap.add_argument("--boreas-root", default="/var/tmp/ljq2/data/boreas")
    ap.add_argument("--out", default=str(ROOT / "ReViT_W9_dev15_actions.json"))
    ap.add_argument("--fetch", action="store_true", help="从 Boreas S3 原子下载缺图并校验 PNG")
    args = ap.parse_args()
    with open(args.manifest) as f:
        manifest = json.load(f)
    records = build_records(manifest, args.boreas_root)
    atomic_json(args.out, records)

    out = Path(args.out)
    missing = {}
    for stage in ("pilot", "all"):
        subset = [r for r in records if stage == "all" or r["stage"] == "pilot"]
        missing[stage] = missing_paths(subset, args.boreas_root)
        atomic_lines(out.with_name(f"w9_missing_{stage}.txt"), missing[stage])
        files = {p for r in subset for p in r["paths_rel"]}
        print(f"{stage}: windows={len(subset)} files={len(files)} missing={len(missing[stage])}")

    if args.fetch and missing["all"]:
        from ReViT_prepare_holdout import download
        with ThreadPoolExecutor(max_workers=4) as pool:
            for n, _ in enumerate(pool.map(
                    lambda key: download(key, root=args.boreas_root), missing["all"]), 1):
                if n % 4 == 0 or n == len(missing["all"]):
                    print(f"已核查下载 {n}/{len(missing['all'])}", flush=True)
        for stage in ("pilot", "all"):
            subset = [r for r in records if stage == "all" or r["stage"] == "pilot"]
            missing[stage] = missing_paths(subset, args.boreas_root)
            atomic_lines(out.with_name(f"w9_missing_{stage}.txt"), missing[stage])
    if missing["all"]:
        raise SystemExit(f"仍有 {len(missing['all'])} 张缺图，见 {out.with_name('w9_missing_all.txt')}")
    print(f"清单与图像核查通过：{args.out}")


if __name__ == "__main__":
    main()
