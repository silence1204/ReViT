"""
scripts/w2_bgroup_manifest.py — 生成 B 组多窗 manifest (T6)

原始 window_manifest 每个 (seq, group, stride) 只给一个 8 帧窗口。
B 组扩展: 对每个 base 窗口, 生成 offset 滑窗 (offset × stride 物理索引偏移)
但必须确保所有滑窗末帧都在 camera 目录真实帧范围内 (用原始 manifest 所有 stride
联合覆盖的 frame 集合做上界)。

T6 试跑: 3 seq × group[0,4,8,12,16] × stride[1,5,20] × 2 offsets (W0/W1)
  = 45 clips × 2 窗 = 90 窗

共享帧: W0∩W1 = 7 帧 (stride 任意, W0 末帧 = base+7×stride, W1 首帧 = base+stride)

输出:
  <out_dir>/bgroup_manifest.json   所有合法窗口
  <out_dir>/clip_manifest.jsonl     每个 clip 的元数据 + 合法窗口列表
"""
import os, json, argparse, bisect

SRC_MANIFEST = "/var/tmp/ljq2/data/boreas/window_manifest.json"
SEQ_DIR = "/var/tmp/ljq2/data/boreas"

# T6 试跑配置
TARGET_GROUPS = [0, 4, 8, 12, 16]
TARGET_STRIDES = [1, 5, 20]
N_OFFSETS = 2  # W0 (offset=0), W1 (offset=1)


def build_frameset(src_windows):
    """所有 stride 联合覆盖的 (seq -> set[frame_idx])。"""
    frameset = {}
    for w in src_windows:
        seq = w["seq"]
        frameset.setdefault(seq, set())
        for f in w["frame_idxs"]:
            frameset[seq].add(int(f))
    return frameset


def build_fmap(src_windows):
    """所有 stride 联合 frame_idx -> timestamp 精确映射。"""
    fmap = {}
    for w in src_windows:
        seq = w["seq"]
        fmap.setdefault(seq, {})
        for f, t in zip(w["frame_idxs"], w["timestamps"]):
            fmap[seq][int(f)] = float(t)
    return fmap


def frame_to_ts(seq, frame_idx, fmap):
    m = fmap.get(seq, {})
    if frame_idx in m:
        return m[frame_idx]
    idxs = sorted(m.keys())
    if len(idxs) < 2:
        raise ValueError(f"{seq} frame map too small")
    i = bisect.bisect_left(idxs, frame_idx)
    if i == 0:
        lo, hi = idxs[0], idxs[1]
    elif i == len(idxs):
        lo, hi = idxs[-2], idxs[-1]
    else:
        lo, hi = idxs[i - 1], idxs[i]
    t_lo, t_hi = m[lo], m[hi]
    return t_lo + (frame_idx - lo) * (t_hi - t_lo) / (hi - lo)


def expand_bgroup(src_windows):
    frameset = build_frameset(src_windows)
    fmap = build_fmap(src_windows)

    # 每个 base clip
    bases = {}  # (seq,group,stride) -> base_idx
    for w in src_windows:
        if w["group"] not in TARGET_GROUPS or w["stride"] not in TARGET_STRIDES:
            continue
        key = (w["seq"], w["group"], w["stride"])
        if key not in bases:
            bases[key] = int(w["frame_idxs"][0])

    windows = []
    clips = []

    for (seq, group, stride), base_idx in sorted(bases.items()):
        legal_windows = []
        for offset in range(N_OFFSETS):
            start = base_idx + offset * stride
            frame_idxs = [start + k * stride for k in range(8)]
            # 必须所有 frame 都在 frameset 里
            if not all(f in frameset.get(seq, set()) for f in frame_idxs):
                continue
            timestamps = [frame_to_ts(seq, f, fmap) for f in frame_idxs]
            paths = [f"{SEQ_DIR}/{seq}/camera/{int(ts)}.png" for ts in timestamps]
            legal_windows.append({
                "seq": seq,
                "group": group,
                "stride": stride,
                "offset": offset,
                "frame_idxs": frame_idxs,
                "timestamps": [int(t) for t in timestamps],
                "paths": paths,
            })

        if len(legal_windows) >= 1:
            clips.append({
                "seq": seq,
                "group": group,
                "stride": stride,
                "base_idx": base_idx,
                "legal_offsets": [w["offset"] for w in legal_windows],
            })
            windows.extend(legal_windows)

    return windows, clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str,
                    default="/var/tmp/ljq2/experiments/bgroup_t6")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    src = json.load(open(SRC_MANIFEST))
    windows, clips = expand_bgroup(src)

    manifest_path = os.path.join(args.out_dir, "bgroup_manifest.json")
    json.dump(windows, open(manifest_path, "w"), indent=2)

    clips_path = os.path.join(args.out_dir, "clip_manifest.jsonl")
    with open(clips_path, "w") as f:
        for c in clips:
            f.write(json.dumps(c) + "\n")

    ready_windows = sum(1 for w in windows
                        if all(os.path.exists(p) for p in w["paths"]))

    print(f"B 组 T6 manifest 生成:")
    print(f"  clips: {len(clips)}  (目标 45)")
    print(f"  windows: {len(windows)} (ready={ready_windows}/{len(windows)})")
    print(f"  输出: {manifest_path}, {clips_path}")

    # 共享帧统计
    print()
    print("各 stride W0∩W1 共享帧数 (理论):")
    for s in TARGET_STRIDES:
        if not clips:
            break
        first = [c for c in clips if c["stride"] == s][0]
        base = first["base_idx"]
        w0 = set(range(base, base + 8 * s, s))
        w1 = set(range(base + s, base + 9 * s, s))
        shared = sorted(w0 & w1)
        fit = "✓" if len(shared) > 0 else "✗"
        print(f"  stride={s} {fit}: 共享 {len(shared)} 帧 {shared}")


if __name__ == "__main__":
    main()
