"""为 w7 补推预定 6 段 18 窗，另存深度、置信度、RGB、K 与同源位姿。"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from geometry.pose import inv_se3, to_4x4
from infer.cache import cache_files, make_clip_id, make_window_id, weights_summary
from infer.vggt_runner import VGGTRunner, load_and_preprocess_images

DEV = {"boreas-2020-11-26-13-58", "boreas-2020-12-01-13-26", "boreas-2020-12-18-13-44"}


def atomic_json(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def select_windows(manifest):
    selected = [w for w in manifest if w["seq"] in DEV and int(w["group"]) == 0
                and int(w["stride"]) in (5, 20)]
    if len(selected) != 18:
        raise ValueError(f"需要18窗，实际{len(selected)}")
    expected = {(seq, stride, offset) for seq in DEV for stride in (5, 20)
                for offset in (0, 2, 4)}
    if {(w["seq"], w["stride"], w["offset"]) for w in selected} != expected:
        raise ValueError("18窗序列、步长或 offset 不符合预定选择")
    if not all(w.get("ready") and all(os.path.exists(p) for p in w["paths"]) for w in selected):
        raise ValueError("18窗图像未全部就绪")
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    with open(args.manifest) as f:
        manifest = json.load(f)
    selected = select_windows(manifest)
    os.makedirs(args.out_dir, exist_ok=True)
    weights = weights_summary()
    runner = VGGTRunner()
    records = []
    start = time.time()
    for index, w in enumerate(selected, 1):
        clip_id = make_clip_id(w["seq"], w["base_idx"], w["stride"])
        window_id = make_window_id(clip_id, w["offset"], w["timestamps"])
        directory = cache_files(args.out_dir, clip_id, window_id)["dir"]
        os.makedirs(directory, exist_ok=True)
        images = load_and_preprocess_images(w["paths"]).numpy().astype(np.float32)
        pred = runner.predict(w["paths"])
        depth = np.asarray(pred["depth"], dtype=np.float32)
        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        depth_conf = np.asarray(pred["depth_conf"], dtype=np.float32)
        rgb = np.transpose(images, (0, 2, 3, 1))
        if depth.shape != depth_conf.shape or depth.shape != rgb.shape[:3]:
            raise ValueError("深度、置信度与预处理图像形状不一致")
        T_wc = inv_se3(to_4x4(pred["T_cw"]))
        cloud_path = os.path.join(directory, "cloud.npz")
        tmp = cloud_path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez_compressed(
                f, T_wc=T_wc.astype(np.float64), K=np.asarray(pred["K"], dtype=np.float64),
                depth=depth, depth_conf=depth_conf, rgb=rgb,
                frame_idxs=np.asarray(w["frame_idxs"], dtype=np.int64),
                timestamps=np.asarray(w["timestamps"], dtype=np.int64),
                paths=np.asarray(w["paths"]), offset=np.asarray(int(w["offset"])))
        os.replace(tmp, cloud_path)
        record = {"seq": w["seq"], "group": int(w["group"]), "stride": int(w["stride"]),
                  "base_idx": int(w["base_idx"]), "offset": int(w["offset"]),
                  "frame_idxs": list(w["frame_idxs"]), "timestamps": list(w["timestamps"]),
                  "paths": list(w["paths"]), "cloud_path": cloud_path,
                  "weights_sha256": weights, "rgb_shape": list(rgb.shape)}
        atomic_json(os.path.join(directory, "cloud_meta.json"), record)
        records.append(record)
        print(f"[{index}/18] {w['seq']} s{w['stride']} off{w['offset']} "
              f"shape={depth.shape} elapsed={time.time() - start:.1f}s", flush=True)
    atomic_json(os.path.join(args.out_dir, "cloud_manifest.json"), records)
    print(f"完成 {len(records)}/18 窗，输出 {args.out_dir}，总用时 {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
