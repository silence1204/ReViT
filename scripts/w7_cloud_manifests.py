"""合并/拆分 w7 点云窗口清单，供 prepare 与 eval 复现使用。"""
import argparse
import json
import os

OFFSETS = (0, 2, 4)


def load(path):
    with open(path) as f:
        return json.load(f)


def write(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def merge(paths, out):
    merged, seen = [], set()
    for path in paths:
        for record in load(path):
            key = (record["seq"], int(record["group"]), int(record["stride"]),
                   int(record["offset"]))
            if key in seen:
                raise ValueError(f"重复窗口 {key} 来自 {path}")
            seen.add(key)
            merged.append(record)
    write(out, merged)
    print(f"合并 {len(paths)} 个清单 -> {len(merged)} 窗: {out}")


def split(cloud_manifest, dev_seqs, holdout_seqs, out_dir):
    records = load(cloud_manifest)
    os.makedirs(out_dir, exist_ok=True)
    for name, seqs in (("dev9", dev_seqs), ("holdout9", holdout_seqs)):
        subset = [r for r in records if r["seq"] in seqs and int(r["group"]) == 0]
        clips = {(r["seq"], int(r["stride"]), int(r["base_idx"])) for r in subset}
        offsets = {}
        for record in subset:
            offsets.setdefault((record["seq"], int(record["stride"]),
                                int(record["base_idx"])), set()).add(int(record["offset"]))
        if any(values != set(OFFSETS) for values in offsets.values()):
            raise ValueError(f"{name}: 存在 offset 不完整的片段")
        path = os.path.join(out_dir, f"cloud_manifest_{name}.json")
        write(path, subset)
        print(f"{name}: {len(clips)} 段 / {len(subset)} 窗 -> {path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    merge_parser = sub.add_parser("merge", help="合并 bgroup_manifest 列表")
    merge_parser.add_argument("--inputs", nargs="+", required=True)
    merge_parser.add_argument("--out", required=True)
    split_parser = sub.add_parser("split", help="按日期拆分 cloud_manifest")
    split_parser.add_argument("--cloud-manifest", required=True)
    split_parser.add_argument("--dev-seqs", nargs="+", required=True)
    split_parser.add_argument("--holdout-seqs", nargs="+", required=True)
    split_parser.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if args.command == "merge":
        merge(args.inputs, args.out)
    else:
        split(args.cloud_manifest, args.dev_seqs, args.holdout_seqs, args.out_dir)


if __name__ == "__main__":
    main()
