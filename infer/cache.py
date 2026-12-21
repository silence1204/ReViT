"""
infer/cache.py — 逐窗缓存体系

按《ReViT 下一阶段开发与实验计划》第 4 节 (12/23) "每窗最小缓存":
  - clip_id = (seq, base_idx, stride)        — 同一物理片段
  - window_id = (clip_id, offset, timestamps) — 片段内的一个滑窗子窗
  - 缓存布局: <run_dir>/<clip_dir>/<window_dir>/{meta.json, poses.npz, scores.json}

写入协议（防止中断后新旧文件混用）:
  1. 先删除 meta.json，作废上一版完成标记
  2. 原子写 poses.npz、scores.json
  3. 最后写 meta.json，其中 commit 块记录两者的 sha256
  读取时三者必须齐全，且摘要与 commit 一致才视为命中。

版本分离:
  PREPROCESS_VERSION  输入预处理，改变尺寸/裁剪/通道时 bump
  MODEL_CACHE_VERSION 模型输出（T_wc/K/置信度）语义，改变位姿定义时 bump
  SIGNAL_VERSION      信号算法（DC/CV/valid_ratio），改变算法时 bump
任一不符都不会复用旧统计值。
"""
import hashlib
import json
import os
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PREPROCESS_VERSION = "v1-bf16-8frame"
MODEL_CACHE_VERSION = "v1-vggt-8frame"
SIGNAL_VERSION = "v2-dc-cv"
WEIGHTS_PATH = os.path.join(ROOT, "weights", "model.pt")

# 缓存命中必须齐备的信号字段；缺失即视为无效缓存，避免下游 KeyError
REQUIRED_SCORE_KEYS = (
    "mean_valid_ratio",
    "min_valid_ratio",
    "mean_depth_consistency_error",
    "mean_valid_depth_ratio",
)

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


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
        scores: dict, 风险分数 (D_CV/DC 等, 不依赖 GT)
        infer_time: float
        depth: 可选 [8,H,W] float32 (暂不启用)
    """
    n_frames = len(frame_idxs)
    if not (len(timestamps) == len(paths) == len(window_id["timestamps"]) == n_frames):
        raise ValueError("frame_idxs/timestamps/paths/window_id 长度不一致")
    _validate_arrays(n_frames, T_wc, K, depth_conf_pf, world_conf_pf)
    files = cache_files(run_dir, clip_id, window_id)

    # 1) 先作废完成标记：任何后续中断都只会留下不完整目录，读取时判为缺失
    if os.path.exists(files["meta"]):
        os.remove(files["meta"])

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
        clean = {}
        for k, v in scores.items():
            try:
                clean[k] = None if v is None or not np.isfinite(float(v)) else float(v)
            except (TypeError, ValueError):
                clean[k] = None
        with open(p, "w") as f:
            json.dump(clean, f, indent=2, allow_nan=False)

    # 2) 写数据体
    _atomic_write(files["poses"], write_poses)
    _atomic_write(files["scores"], write_scores)

    # 3) 最后写完成标记，摘要绑定已落盘的两个文件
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
        "commit": {
            "model_version": MODEL_CACHE_VERSION,
            "signal_version": SIGNAL_VERSION,
            "poses_sha256": file_sha256(files["poses"]),
            "scores_sha256": file_sha256(files["scores"]),
        },
    }

    def write_meta(p):
        with open(p, "w") as f:
            json.dump(meta, f, indent=2, allow_nan=False)

    _atomic_write(files["meta"], write_meta)
    return files["dir"]


def _check_identity(meta, clip_id, window_id, expected, n_frames):
    if meta["clip_id"] != list(clip_id):
        return False
    if int(meta["window_id"]["offset"]) != int(window_id["offset"]):
        return False
    if tuple(meta["window_id"]["timestamps"]) != tuple(window_id["timestamps"]):
        return False
    if tuple(meta["timestamps"]) != tuple(window_id["timestamps"]):
        return False
    if len(meta["frame_idxs"]) != n_frames or len(meta["paths"]) != n_frames:
        return False
    if expected is not None:
        if [int(i) for i in meta["frame_idxs"]] != [int(i) for i in expected["frame_idxs"]]:
            return False
        if tuple(meta["timestamps"]) != tuple(float(t) for t in expected["timestamps"]):
            return False
        if [str(p) for p in meta["paths"]] != [str(p) for p in expected["paths"]]:
            return False
        if int(expected.get("offset", 0)) != int(window_id["offset"]):
            return False
    return True


def load_window_cache(run_dir, clip_id, window_id, expected=None, allow_legacy=False):
    """
    加载缓存并核对完整身份、提交摘要与全部数组。
    任一不符、残缺或版本不一致 → 返回 None（视为缺失，重新推理）。

    allow_legacy=True 时接受无 commit 块的旧缓存（仅做身份/维度/字段校验），
    迁移时应先调用 migrate_legacy_cache 补写摘要。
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
        if n_frames == 0 or not _check_identity(meta, clip_id, window_id, expected, n_frames):
            return None
        if meta["preprocess_version"] != PREPROCESS_VERSION:
            return None
        if meta["weights_sha256"] != weights_summary():
            return None

        commit = meta.get("commit")
        if commit is None:
            if not allow_legacy:
                return None
        else:
            if commit.get("model_version") != MODEL_CACHE_VERSION:
                return None
            if commit.get("signal_version") != SIGNAL_VERSION:
                return None
            if commit.get("poses_sha256") != file_sha256(files["poses"]):
                return None
            if commit.get("scores_sha256") != file_sha256(files["scores"]):
                return None

        npz = np.load(files["poses"], allow_pickle=False)
        _validate_arrays(n_frames, npz["T_wc"], npz["K"],
                         npz["depth_conf_pf"], npz["world_conf_pf"])
        with open(files["scores"]) as f:
            scores = json.load(f)
        if not isinstance(scores, dict):
            return None
        if any(k not in scores for k in REQUIRED_SCORE_KEYS):
            return None
        return {"meta": meta, "poses": npz, "scores": scores,
                "legacy": commit is None}
    except (KeyError, TypeError, ValueError, OSError, EOFError,
            json.JSONDecodeError, zipfile.BadZipFile):
        return None


def migrate_legacy_cache(run_dir, clip_id, window_id, expected=None):
    """
    把无 commit 块的旧缓存迁移为带摘要的新格式。

    只做可验证的核对（身份、数组维度、必需信号字段），不改写 poses/scores，
    补写 commit 后再读取即可通过新版校验。无法核对则返回 None。
    """
    files = cache_files(run_dir, clip_id, window_id)
    hit = load_window_cache(run_dir, clip_id, window_id, expected=expected,
                            allow_legacy=True)
    if hit is None or not hit["legacy"]:
        return None
    meta = dict(hit["meta"])
    meta["commit"] = {
        "model_version": MODEL_CACHE_VERSION,
        "signal_version": SIGNAL_VERSION,
        "poses_sha256": file_sha256(files["poses"]),
        "scores_sha256": file_sha256(files["scores"]),
        "migrated_from": "legacy-no-commit",
    }

    def write_meta(p):
        with open(p, "w") as f:
            json.dump(meta, f, indent=2, allow_nan=False)

    _atomic_write(files["meta"], write_meta)
    return meta
