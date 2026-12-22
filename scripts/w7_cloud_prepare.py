"""为 w7 补推指定日期/group/stride 的窗口，另存深度、置信度、RGB、K 与同源位姿。

每段要求 offset 0/2/4 三窗完整。已有匹配缓存直接复用，只对新窗口推理。
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from geometry.pose import inv_se3, to_4x4
from infer.cache import cache_files, make_clip_id, make_window_id, weights_summary

OFFSETS = (0, 2, 4)


def atomic_json(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def split_csv(text, cast=str):
    return [cast(part.strip()) for part in text.split(",") if part.strip()]


def select_windows(manifest, seqs, groups, strides):
    expected = {(seq, group, stride, offset) for seq in seqs for group in groups
                for stride in strides for offset in OFFSETS}
    found = {}
    for w in manifest:
        key = (w["seq"], int(w["group"]), int(w["stride"]), int(w["offset"]))
        if key in expected:
            if key in found:
                raise ValueError(f"重复窗口 {key}")
            found[key] = w
    missing = sorted(expected - set(found))
    if missing:
        raise ValueError(f"缺少 {len(missing)} 个窗口: {missing[:5]}")
    if not all(found[key].get("ready") and all(os.path.exists(p) for p in found[key]["paths"])
               for key in expected):
        raise ValueError("所选窗口图像未全部就绪")
    return [found[key] for key in sorted(expected)]


def existing_record(directory, record_stub):
    cloud_path = os.path.join(directory, "cloud.npz")
    meta_path = os.path.join(directory, "cloud_meta.json")
    if not (os.path.exists(cloud_path) and os.path.exists(meta_path)):
        return None
    try:
        with open(meta_path) as f:
            record = json.load(f)
        with np.load(cloud_path, allow_pickle=False) as data:
            if [int(v) for v in data["frame_idxs"]] != record_stub["frame_idxs"]:
                return None
            if [int(v) for v in data["timestamps"]] != record_stub["timestamps"]:
                return None
            if record.get("weights_sha256") != record_stub["weights_sha256"]:
                return None
    except (OSError, KeyError, ValueError):
        return None
    record["cloud_path"] = cloud_path
    return record


def link_or_copy(source, target):
    tmp = target + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    try:
        os.link(source, tmp)
    except OSError:
        shutil.copyfile(source, tmp)
    os.replace(tmp, target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seqs", required=True, help="逗号分隔的序列名")
    ap.add_argument("--groups", default="0")
    ap.add_argument("--strides", required=True)
    ap.add_argument("--reuse-dir", action="append", default=[],
                    help="可复用缓存的目录，可多次指定")
    args = ap.parse_args()
    seqs = split_csv(args.seqs)
    groups = split_csv(args.groups, int)
    strides = split_csv(args.strides, int)
    with open(args.manifest) as f:
        manifest = json.load(f)
    selected = select_windows(manifest, seqs, groups, strides)
    os.makedirs(args.out_dir, exist_ok=True)
    weights = weights_summary()
    runner = None
    records, reused, copied, inferred = [], 0, 0, 0
    start = time.time()
    for index, w in enumerate(selected, 1):
        clip_id = make_clip_id(w["seq"], w["base_idx"], w["stride"])
        window_id = make_window_id(clip_id, w["offset"], w["timestamps"])
        directory = cache_files(args.out_dir, clip_id, window_id)["dir"]
        stub = {"frame_idxs": [int(v) for v in w["frame_idxs"]],
                "timestamps": [int(v) for v in w["timestamps"]],
                "weights_sha256": weights}
        record = existing_record(directory, stub)
        if record is not None:
            records.append(record)
            reused += 1
            continue
        for reuse_dir in args.reuse_dir:
            source_dir = cache_files(reuse_dir, clip_id, window_id)["dir"]
            source_record = existing_record(source_dir, stub)
            if source_record is None:
                continue
            os.makedirs(directory, exist_ok=True)
            link_or_copy(os.path.join(source_record["cloud_path"]),
                         os.path.join(directory, "cloud.npz"))
            record = dict(source_record)
            record["cloud_path"] = os.path.join(directory, "cloud.npz")
            atomic_json(os.path.join(directory, "cloud_meta.json"), record)
            records.append(record)
            copied += 1
            break
        if record is not None:
            continue
        if runner is None:
            from infer.vggt_runner import VGGTRunner
            runner = VGGTRunner()
        from infer.vggt_runner import load_and_preprocess_images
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
                  "frame_idxs": stub["frame_idxs"], "timestamps": stub["timestamps"],
                  "paths": list(w["paths"]), "cloud_path": cloud_path,
                  "weights_sha256": weights, "rgb_shape": list(rgb.shape)}
        atomic_json(os.path.join(directory, "cloud_meta.json"), record)
        records.append(record)
        inferred += 1
        print(f"[{index}/{len(selected)}] 推理 {w['seq']} s{w['stride']} g{w['group']} "
              f"off{w['offset']} elapsed={time.time() - start:.1f}s", flush=True)
    atomic_json(os.path.join(args.out_dir, "cloud_manifest.json"), records)
    print(f"完成 {len(records)}/{len(selected)} 窗（复用 {reused}，拷贝 {copied}，"
          f"推理 {inferred}），输出 {args.out_dir}，总用时 {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
