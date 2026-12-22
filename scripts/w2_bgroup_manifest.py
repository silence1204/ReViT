"""
scripts/w2_bgroup_manifest.py — 生成 B 组多窗 manifest

帧索引直接对应 applanix/camera_poses.csv 去表头后的 0-based 行号，
timestamp 从 GPSTime 列精确读取整数，禁止用旧 manifest 的稀疏索引集合或时间插值。

协议：
  double: offset 0/1，9 个节点；默认目录 experiments/bgroup_t6
  triple: offset 0/2/4，12 个节点；默认目录 experiments/bgroup_triple

只生成清单并检查 PNG 文件与解码，不运行推理、不修改既有逐窗缓存。
"""
import argparse
import csv
import json
import os

from PIL import Image

SRC_MANIFEST = "/var/tmp/ljq2/data/boreas/window_manifest.json"
SEQ_DIR = "/var/tmp/ljq2/data/boreas"
TARGET_GROUPS = [0, 4, 8, 12, 16]
TARGET_STRIDES = [1, 5, 20]
PROTOCOLS = {
    "double": {"offsets": (0, 1), "default_dir": "/var/tmp/ljq2/experiments/bgroup_t6"},
    "triple": {"offsets": (0, 2, 4), "default_dir": "/var/tmp/ljq2/experiments/bgroup_triple"},
}


def load_camera_timestamps(seq, seq_dir=SEQ_DIR):
    path = os.path.join(seq_dir, seq, "applanix", "camera_poses.csv")
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if "GPSTime" not in (reader.fieldnames or []):
            raise ValueError(f"{path} 缺少 GPSTime 列")
        timestamps = [int(row["GPSTime"]) for row in reader]
    if not timestamps:
        raise ValueError(f"{path} 没有帧记录")
    return timestamps


def _png_status(path, image_cache):
    """文件存在且 PIL 能完成解码才算 ready；同一路径只检查一次。"""
    if path in image_cache:
        return image_cache[path]
    result = False
    if os.path.isfile(path):
        try:
            with Image.open(path) as image:
                image.load()
            result = True
        except (OSError, ValueError):
            result = False
    image_cache[path] = result
    return result


def expand_bgroup(src_windows, seq_dir=SEQ_DIR, offsets=(0, 1), protocol="double"):
    bases = {}
    for w in src_windows:
        if w["group"] not in TARGET_GROUPS or w["stride"] not in TARGET_STRIDES:
            continue
        base_idx = int(w["frame_idxs"][0])
        key = (w["seq"], int(w["group"]), int(w["stride"]), base_idx)
        if key not in bases:
            bases[key] = base_idx

    timelines = {seq: load_camera_timestamps(seq, seq_dir)
                 for seq in sorted({key[0] for key in bases})}
    image_cache = {}
    windows = []
    clips = []

    for seq, group, stride, base_idx in sorted(bases):
        timeline = timelines[seq]
        clip_windows = []
        for offset in offsets:
            start = base_idx + offset * stride
            frame_idxs = [start + k * stride for k in range(8)]
            if frame_idxs[-1] >= len(timeline):
                raise IndexError(
                    f"{seq} group={group} stride={stride} offset={offset}: "
                    f"末帧 {frame_idxs[-1]} 超出 CSV 行数 {len(timeline)}"
                )
            timestamps = [timeline[f] for f in frame_idxs]
            paths = [os.path.join(seq_dir, seq, "camera", f"{ts}.png")
                     for ts in timestamps]
            statuses = [_png_status(p, image_cache) for p in paths]
            ready = all(statuses)
            missing_paths = [p for p in paths if not os.path.isfile(p)]
            decode_failed_paths = [p for p, ok in zip(paths, statuses)
                                   if os.path.isfile(p) and not ok]
            row = {
                "seq": seq,
                "group": group,
                "stride": stride,
                "base_idx": base_idx,
                "offset": offset,
                "protocol": protocol,
                "frame_idxs": frame_idxs,
                "timestamps": timestamps,
                "paths": paths,
                "ready": ready,
                "missing_paths": missing_paths,
                "decode_failed_paths": decode_failed_paths,
            }
            clip_windows.append(row)
            windows.append(row)

        ready_offsets = [int(w["offset"]) for w in clip_windows if w["ready"]]
        clips.append({
            "seq": seq,
            "group": group,
            "stride": stride,
            "base_idx": base_idx,
            "protocol": protocol,
            "planned_offsets": list(offsets),
            "legal_offsets": ready_offsets,
            "complete": len(ready_offsets) == len(offsets),
        })
    return windows, clips


def _atomic_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _cache_present(out_dir, w):
    base = f"{w['seq']}__b{w['base_idx']}_s{w['stride']}/off{w['offset']}"
    return all(os.path.isfile(os.path.join(out_dir, base, name))
               for name in ("meta.json", "poses.npz", "scores.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=sorted(PROTOCOLS), default="double")
    ap.add_argument("--src-manifest", type=str, default=SRC_MANIFEST)
    ap.add_argument("--seq-dir", type=str, default=SEQ_DIR)
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    protocol = PROTOCOLS[args.protocol]
    out_dir = args.out_dir or protocol["default_dir"]
    os.makedirs(out_dir, exist_ok=True)
    with open(args.src_manifest) as f:
        src = json.load(f)
    windows, clips = expand_bgroup(
        src, seq_dir=args.seq_dir, offsets=protocol["offsets"], protocol=args.protocol
    )

    manifest_path = os.path.join(out_dir, "bgroup_manifest.json")
    _atomic_json(manifest_path, windows)
    clips_path = os.path.join(out_dir, "clip_manifest.jsonl")
    tmp = clips_path + ".tmp"
    with open(tmp, "w") as f:
        for clip in clips:
            f.write(json.dumps(clip, allow_nan=False) + "\n")
    os.replace(tmp, clips_path)

    missing_path = os.path.join(out_dir, "missing_images.csv")
    tmp = missing_path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seq", "frame_idx", "timestamp", "path", "reason"])
        writer.writeheader()
        seen_missing = set()
        for w in windows:
            for frame, ts, path in zip(w["frame_idxs"], w["timestamps"], w["paths"]):
                reason = ("missing" if path in w["missing_paths"] else
                          "decode_failed" if path in w["decode_failed_paths"] else None)
                if reason is not None and path not in seen_missing:
                    writer.writerow({"seq": w["seq"], "frame_idx": frame,
                                     "timestamp": ts, "path": path, "reason": reason})
                    seen_missing.add(path)
    os.replace(tmp, missing_path)

    ready_windows = sum(w["ready"] for w in windows)
    cached_windows = sum(_cache_present(out_dir, w) for w in windows)
    complete_clips = sum(c["complete"] for c in clips)
    print(f"B 组 {args.protocol} 清单:")
    print(f"  计划: {len(clips)} clips, {len(windows)} windows")
    print(f"  文件与解码齐全: {ready_windows}/{len(windows)} windows, "
          f"{complete_clips}/{len(clips)} clips")
    print(f"  缓存文件齐全: {cached_windows}/{len(windows)} windows")
    print(f"  输出: {manifest_path}, {clips_path}")
    print(f"  缺失/解码失败图像: {len(seen_missing)}，明细 {missing_path}")
    for stride in TARGET_STRIDES:
        stride_windows = [w for w in windows if w["stride"] == stride]
        stride_clips = [c for c in clips if c["stride"] == stride]
        print(f"  stride {stride}: ready {sum(w['ready'] for w in stride_windows)}/"
              f"{len(stride_windows)} windows, complete {sum(c['complete'] for c in stride_clips)}/"
              f"{len(stride_clips)} clips")


if __name__ == "__main__":
    main()
