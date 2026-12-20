"""
scripts/w1_window_plan.py — 生成多序列实验窗口清单

按 GPT 方案:
- 每序列 20 个独立时间段(不重叠)
- 每时间段构造 stride=1/2/5/10/20 五种窗口(8帧)
- 复用相同图片
- 输出 JSON 窗口清单 + 按需下载缺失图片

用法:
  python3 scripts/w1_window_plan.py            # 只生成清单, 不下载
  python3 scripts/w1_window_plan.py --fetch     # 生成清单 + 下载缺失图片
"""
import os, sys, csv, json, argparse, subprocess, time

DATA_ROOT = "/var/tmp/ljq2/data/boreas"
S3 = "https://boreas.s3.us-west-2.amazonaws.com"
SEQS = [
    "boreas-2020-11-26-13-58",
    "boreas-2020-12-01-13-26",
    "boreas-2020-12-18-13-44",
]
STRIDES = [1, 2, 5, 10, 20]
WINDOW_LEN = 8
GROUPS_PER_SEQ = 20
# 时间段间隔: 相邻 group 之间跳过多少帧(保证不重叠)
# stride=20 的窗口占 20*7=140 帧, group 间隔取 300 保证不重叠
GROUP_STRIDE = 300


def load_gt_timestamps(seq):
    """读 camera_poses.csv 的时间戳列"""
    gt_path = os.path.join(DATA_ROOT, seq, "applanix/camera_poses.csv")
    if not os.path.exists(gt_path):
        print(f"[ERROR] {seq} GT 不存在")
        return []
    ts = []
    with open(gt_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts.append(int(row["GPSTime"]))
    return ts


def list_available_images(seq):
    """列出已下载的图片文件名(时间戳)"""
    cam_dir = os.path.join(DATA_ROOT, seq, "camera")
    imgs = {}
    if os.path.isdir(cam_dir):
        for f in os.listdir(cam_dir):
            if f.endswith(".png"):
                # 文件名格式: <timestamp>.png
                ts = int(f.replace(".png", ""))
                imgs[ts] = os.path.join(cam_dir, f)
    return imgs


def plan_windows(seq, gt_ts):
    """为一条序列生成窗口清单"""
    n = len(gt_ts)
    windows = []
    # 从索引 1000 开始(跳过开头不稳), 每 GROUP_STRIDE 取一个 group
    start_idx = 1000
    for g in range(GROUPS_PER_SEQ):
        base = start_idx + g * GROUP_STRIDE
        # 最后一个 group 需要能容纳 stride=20 的 8 帧
        if base + (WINDOW_LEN - 1) * 20 >= n:
            break
        for stride in STRIDES:
            frame_idxs = [base + k * stride for k in range(WINDOW_LEN)]
            timestamps = [gt_ts[i] for i in frame_idxs]
            windows.append({
                "seq": seq,
                "group": g,
                "stride": stride,
                "frame_idxs": frame_idxs,
                "timestamps": timestamps,
            })
    return windows


def fetch_images(seq, windows, available):
    """按需下载缺失图片"""
    cam_dir = os.path.join(DATA_ROOT, seq, "camera")
    os.makedirs(cam_dir, exist_ok=True)
    missing = set()
    for w in windows:
        for ts in w["timestamps"]:
            if ts not in available:
                missing.add(ts)
    print(f"  {seq}: 缺失 {len(missing)} 帧, 开始下载...")
    ok = 0
    for i, ts in enumerate(sorted(missing)):
        local = os.path.join(cam_dir, f"{ts}.png")
        url = f"{S3}/{seq}/camera/{ts}.png"
        r = subprocess.run(["curl", "-s", "-o", local, url], capture_output=True)
        # 验证不是 XML 错误页
        if os.path.exists(local) and os.path.getsize(local) > 100000:
            available[ts] = local
            ok += 1
        else:
            if os.path.exists(local):
                os.remove(local)
        if (i + 1) % 20 == 0:
            print(f"    进度 {i+1}/{len(missing)}", flush=True)
    print(f"  {seq}: 下载完成 {ok}/{len(missing)}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--groups", type=int, default=GROUPS_PER_SEQ)
    args = ap.parse_args()

    all_windows = []
    for seq in SEQS:
        print(f"\n=== {seq} ===")
        gt_ts = load_gt_timestamps(seq)
        print(f"  GT 帧数: {len(gt_ts)}")
        available = list_available_images(seq)
        print(f"  已有图片: {len(available)}")

        windows = plan_windows(seq, gt_ts)
        print(f"  生成窗口: {len(windows)} ({GROUPS_PER_SEQ} 组 × 5 stride)")

        if args.fetch:
            fetch_images(seq, windows, available)

        # 填充图片路径
        for w in windows:
            w["paths"] = [available.get(ts, "") for ts in w["timestamps"]]
        all_windows.extend(windows)

    # 保存清单
    out = os.path.join(DATA_ROOT, "window_manifest.json")
    with open(out, "w") as f:
        json.dump(all_windows, f, indent=2)
    print(f"\n=== 清单已保存: {out} ===")
    print(f"总窗口数: {len(all_windows)}")
    n_ok = sum(1 for w in all_windows if all(w["paths"]))
    print(f"图片齐全窗口: {n_ok}/{len(all_windows)}")


if __name__ == "__main__":
    main()
