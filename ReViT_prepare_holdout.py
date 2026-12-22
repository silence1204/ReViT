"""在 ReViT 根目录执行。默认只补齐三个 GT 文件并生成清单，--fetch 才下载图片。"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

from PIL import Image

SEQS = ("boreas-2021-01-15-12-17", "boreas-2021-02-02-14-07", "boreas-2021-03-02-13-38")
BASE = "https://boreas.s3.us-west-2.amazonaws.com/"
ROOT = Path("/var/tmp/ljq2/data/boreas")


def download(key, root=ROOT):
    path = Path(root) / key
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / path.name
        with urlopen(BASE + key, timeout=90) as src, part.open("wb") as dst:
            copyfileobj(src, dst)
        if path.suffix == ".png":
            with Image.open(part) as im:
                im.load()
        part.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="独立留出集的实验目录")
    parser.add_argument("--fetch", action="store_true", help="按时间戳补齐 450 张目标图中的缺图")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    planner = Path("scripts/w2_bgroup_manifest.py")
    if not planner.is_file():
        parser.error("请从 ReViT 仓库根目录运行")
    src, targets = [], set()
    for seq in SEQS:
        gt_key = f"{seq}/applanix/camera_poses.csv"
        download(gt_key)
        with (ROOT / gt_key).open(newline="") as f:
            ts = [int(r["GPSTime"]) for r in csv.DictReader(f)]
        print(seq, "GT rows", len(ts), flush=True)
        for g in (0, 4, 8, 12, 16):
            for stride in (1, 5, 20):
                ids = [1000 + 300 * g + k * stride for k in range(12)]
                src.append(dict(seq=seq, group=g, stride=stride, frame_idxs=ids[:8]))
                targets.update(f"{seq}/camera/{ts[i]}.png" for i in ids)
    srcfile = out / "holdout_source.json"
    srcfile.write_text(json.dumps(src, indent=2), encoding="utf-8")
    missing = [k for k in sorted(targets) if not (ROOT / k).exists()]
    print("Target PNGs", len(targets), "missing", len(missing), flush=True)
    if args.fetch:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for n, _ in enumerate(pool.map(download, missing), 1):
                if n % 30 == 0 or n == len(missing):
                    print("Fetched", n, "/", len(missing), flush=True)
    subprocess.run([sys.executable, str(planner), "--protocol", "triple",
                    "--src-manifest", str(srcfile), "--seq-dir", str(ROOT),
                    "--out-dir", str(out)], check=True)
    clips = [json.loads(line) for line in (out / "clip_manifest.jsonl").read_text().splitlines()]
    ready = sum(c["complete"] for c in clips)
    print("Complete clips", ready, "/ 45")
    if args.fetch and ready != 45:
        raise SystemExit(f"请查看 {out / 'missing_images.csv'}")


if __name__ == "__main__":
    main()
