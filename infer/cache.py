"""
infer/cache.py — 逐窗缓存体系

按《ReViT 下一阶段开发与实验计划》第 4 节 (12/23) "每窗最小缓存":
  - clip_id = (seq, base_idx, stride)      — 同一物理片段
  - window_id = (clip_id, offset, timestamps) — 片段内的一个滑窗子窗
  - 缓存布局: <run_dir>/<clip_dir>/<window_dir>/{meta.json, poses.npz, scores.json}
  - 恢复时核对: 权重摘要、预处理版本、输入时间戳/路径, 任一不符即视为缺失

旧键 (seq, group, stride) 会把同一 clip 的 W0/W1/W2 当成同一窗, 已废弃。
"""
import hashlib
import json
import os
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 预处理版本: 改变任何预处理(尺寸/裁剪/通道/ dtype)时必须 bump
PREPROCESS_VERSION = "v1-bf16-8frame"
WEIGHTS_PATH = os.path.join(ROOT, "weights", "model.pt")


_WEIGHTS_CACHE = {}


def weights_summary(weights_path=WEIGHTS_PATH):
    """权重文件 sha256 (轻量: 1MB 分块读)。结果按路径缓存, 避免每窗重复读 5GB。"""
    if weights_path in _WEIGHTS_CACHE:
        return _WEIGHTS_CACHE[weights_path]
    h = hashlib.sha256()
    with open(weights_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _WEIGHTS_CACHE[weights_path] = digest
    return digest


def make_clip_id(seq, base_idx, stride):
    """clip_id = (seq, base_idx, stride)。"""
    return (str(seq), int(base_idx), int(stride))


def make_window_id(clip_id, offset, timestamps):
    """window_id = (clip_id, offset, tuple(timestamps))。"""
    return {
        "clip_id": list(clip_id),
        "offset": int(offset),
        "timestamps": tuple(float(t) for t in timestamps),
    }


def clip_dirname(clip_id):
    seq, base, stride = clip_id
    return f"{seq}__b{base}_s{stride}"


def window_dirname(window_id):
    return f"off{window_id['offset']}"


def cache_files(run_dir, clip_id, window_id):
    base = os.path.join(run_dir, clip_dirname(clip_id), window_dirname(window_id))
    return {
        "dir": base,
        "meta": os.path.join(base, "meta.json"),
        "poses": os.path.join(base, "poses.npz"),
        "scores": os.path.join(base, "scores.json"),
    }


def _atomic_write(path, writer):
    """同目录临时文件 + os.replace 原子落盘。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    writer(tmp)
    os.replace(tmp, path)


def _validate_arrays(n_frames, T_wc, K, depth_conf_pf, world_conf_pf):
    """缓存必须对应完整的同一八帧窗口，维度和数值全部有效。"""
    arrays = {
        "T_wc": (np.asarray(T_wc), (n_frames, 4, 4)),
        "K": (np.asarray(K), (n_frames, 3, 3)),
        "depth_conf_pf": (np.asarray(depth_conf_pf), (n_frames,)),
        "world_conf_pf": (np.asarray(world_conf_pf), (n_frames,)),
    }
    for name, (array, shape) in arrays.items():
        if array.shape != shape:
            raise ValueError(f"{name} shape={array.shape}, expected {shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"non-finite {name}")


def save_window_cache(run_dir, clip_id, window_id, frame_idxs, timestamps,
                      paths, T_wc, K, depth_conf_pf, world_conf_pf,
                      scores, infer_time, depth=None):
    """
    保存单个窗口的完整缓存。

    Args:
        clip_id/window_id: 见上
        frame_idxs: list[int], 物理帧索引
        timestamps: list[float], 帧时间戳
        paths: list[str], 输入图路径
        T_wc: [8,4,4] float64 相机到世界位姿
        K: [8,3,3] float64 内参
        depth_conf_pf / world_conf_pf: list[float] 逐帧置信度均值
        scores: dict, 风险分数 (D_CV/DC/G4 等, 不依赖 GT)
        infer_time: float
        depth: 可选 [8,H,W] float32 (暂不启用)
    """
    n_frames = len(frame_idxs)
    if not (len(timestamps) == len(paths) == len(window_id["timestamps"]) == n_frames):
        raise ValueError("frame_idxs/timestamps/paths/window_id 长度不一致")
    _validate_arrays(n_frames, T_wc, K, depth_conf_pf, world_conf_pf)
    files = cache_files(run_dir, clip_id, window_id)
    meta = {
        "clip_id": list(clip_id),
        "window_id": {"offset": window_id["offset"],
                      "timestamps": list(window_id["timestamps"])},
        "frame_idxs": [int(i) for i in frame_idxs],
        "timestamps": [float(t) for t in timestamps],
        "paths": [str(p) for p in paths],
        "preprocess_version": PREPROCESS_VERSION,
        "weights_sha256": weights_summary(),
        "infer_time": float(infer_time),
    }

    def write_meta(p):
        with open(p, "w") as f:
            json.dump(meta, f, indent=2, allow_nan=False)

    def write_poses(p):
        # 用文件对象写, 避免 np.savez 自动补 .npz 后缀导致临时文件名错位
        with open(p, "wb") as f:
            np.savez_compressed(
                f,
                T_wc=np.asarray(T_wc, dtype=np.float64),
                K=np.asarray(K, dtype=np.float64),
                depth_conf_pf=np.asarray(depth_conf_pf, dtype=np.float64),
                world_conf_pf=np.asarray(world_conf_pf, dtype=np.float64),
            )

    def write_scores(p):
        # 无效值写 null, 不用 0 代替
        clean = {k: (None if v is None or not np.isfinite(v) else float(v))
                 for k, v in scores.items()}
        with open(p, "w") as f:
            json.dump(clean, f, indent=2, allow_nan=False)

    _atomic_write(files["meta"], write_meta)
    _atomic_write(files["poses"], write_poses)
    _atomic_write(files["scores"], write_scores)
    return files["dir"]


def load_window_cache(run_dir, clip_id, window_id, expected=None):
    """
    加载缓存并核对完整身份、输入路径及全部数组。
    任一不符或残缺 → 返回 None（视为缺失，重新推理）。
    expected 可传清单行，额外核对 frame_idxs/timestamps/paths/offset。
    """
    files = cache_files(run_dir, clip_id, window_id)
    if not (os.path.exists(files["meta"])
            and os.path.exists(files["poses"])
            and os.path.exists(files["scores"])):
        return None
    try:
        with open(files["meta"]) as f:
            meta = json.load(f)
        n_frames = len(window_id["timestamps"])
        if n_frames == 0:
            return None
        if meta["clip_id"] != list(clip_id):
            return None
        if int(meta["window_id"]["offset"]) != int(window_id["offset"]):
            return None
        if tuple(meta["window_id"]["timestamps"]) != tuple(window_id["timestamps"]):
            return None
        if tuple(meta["timestamps"]) != tuple(window_id["timestamps"]):
            return None
        if len(meta["frame_idxs"]) != n_frames or len(meta["paths"]) != n_frames:
            return None
        if expected is not None:
            if [int(i) for i in meta["frame_idxs"]] != [int(i) for i in expected["frame_idxs"]]:
                return None
            if tuple(meta["timestamps"]) != tuple(float(t) for t in expected["timestamps"]):
                return None
            if [str(p) for p in meta["paths"]] != [str(p) for p in expected["paths"]]:
                return None
            if int(expected.get("offset", 0)) != int(window_id["offset"]):
                return None
        if meta["preprocess_version"] != PREPROCESS_VERSION:
            return None
        if meta["weights_sha256"] != weights_summary():
            return None
        npz = np.load(files["poses"], allow_pickle=False)
        _validate_arrays(n_frames, npz["T_wc"], npz["K"],
                         npz["depth_conf_pf"], npz["world_conf_pf"])
        with open(files["scores"]) as f:
            scores = json.load(f)
        if not isinstance(scores, dict):
            return None
        return {"meta": meta, "poses": npz, "scores": scores}
    except (KeyError, TypeError, ValueError, OSError, EOFError,
            json.JSONDecodeError, zipfile.BadZipFile):
        return None
