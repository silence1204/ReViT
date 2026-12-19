"""
scripts/w1_download_multi_seq.py — 下载多条 Boreas 序列（相机图 + GT + 标定）

保守版: 每条序列间隔采样 500 帧, 3 条序列 (~4.5 GB)
用法: python3 scripts/w1_download_multi_seq.py [--n-seqs 3] [--frames-per-seq 500]
"""
import os, sys, argparse, subprocess, time

# Boreas 公开 S3 桶
S3_BASE = "s3://boreas-data"
# 冬季序列（路况多样: 晴天/阴天/雪/城市/高速）
SEQUENCES = [
    "boreas-2020-11-26-13-58",  # 已有
    "boreas-2021-02-09-12-55",
    "boreas-2020-12-04-14-30",
    "boreas-2021-01-26-10-58",
    "boreas-2020-11-24-13-57",
]

DATA_ROOT = "/var/tmp/ljq2/data/boreas"


def run(cmd):
    print(f"[RUN] {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[WARN] {cmd}\n  stderr: {r.stderr[-500:]}", flush=True)
    return r.returncode == 0


def download_seq(seq, max_frames=500):
    seq_dir = os.path.join(DATA_ROOT, seq)
    os.makedirs(seq_dir, exist_ok=True)

    # 1. GT + 标定（小文件, 全量下载）
    for sub in ["applanix", "calib"]:
        s3_path = f"{S3_BASE}/{seq}/{sub}/"
        local = os.path.join(seq_dir, sub)
        if os.path.exists(local) and os.listdir(local):
            print(f"[SKIP] {sub} 已存在", flush=True)
            continue
        run(f"aws s3 sync --no-sign-request {s3_path} {local}")

    # 2. 相机图（大文件, 间隔采样）
    cam_dir = os.path.join(seq_dir, "camera")
    if os.path.exists(cam_dir) and len(os.listdir(cam_dir)) >= max_frames:
        print(f"[SKIP] camera 已有 {len(os.listdir(cam_dir))} 帧", flush=True)
        return

    # 先列文件, 间隔采样
    print(f"[LIST] 列出 {seq} 相机文件...", flush=True)
    r = subprocess.run(
        f"aws s3 ls --no-sign-request {S3_BASE}/{seq}/camera/ --recursive",
        shell=True, capture_output=True, text=True)
    files = []
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[-1].endswith(".png"):
            files.append(parts[-1])
    files.sort()
    print(f"[LIST] {seq} 共 {len(files)} 帧可用", flush=True)

    if not files:
        print(f"[ERROR] {seq} 无相机文件", flush=True)
        return

    # 间隔采样: 取等间距的 max_frames 帧
    step = max(len(files) // max_frames, 1)
    selected = files[::step][:max_frames]
    print(f"[SELECT] 间隔采样 {len(selected)}/{len(files)} 帧 (step={step})", flush=True)

    os.makedirs(cam_dir, exist_ok=True)
    for i, f in enumerate(selected):
        local = os.path.join(cam_dir, os.path.basename(f))
        if os.path.exists(local):
            continue
        ok = run(f"aws s3 cp --no-sign-request {S3_BASE}/{f} {local}")
        if not ok:
            print(f"[FAIL] {f}", flush=True)
        if (i + 1) % 50 == 0:
            print(f"  [进度] {i+1}/{len(selected)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seqs", type=int, default=3)
    ap.add_argument("--frames-per-seq", type=int, default=500)
    args = ap.parse_args()

    seqs = SEQUENCES[:args.n_seqs]
    # 跳过已下载的第一条（boreas-2020-11-26-13-58）
    seqs = [s for s in seqs if s != "boreas-2020-11-26-13-58"]

    print(f"[下载] 计划下载 {len(seqs)} 条序列, 每条 {args.frames_per_seq} 帧", flush=True)
    for s in seqs:
        print(f"  - {s}", flush=True)

    t0 = time.time()
    for i, seq in enumerate(seqs):
        print(f"\n=== [{i+1}/{len(seqs)}] {seq} ===", flush=True)
        download_seq(seq, args.frames_per_seq)
        elapsed = time.time() - t0
        print(f"[用时] 已下载 {elapsed/60:.1f} 分钟", flush=True)

    print(f"\n[完成] 全部下载完毕, 总用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
