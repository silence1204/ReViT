"""
experiments/w1_degraded_eval.py — §3.5 合成退化评估
对同一组 8 帧干净图像施加 5 档退化, 分别跑 VGGT, 对比原生置信度 vs 位姿误差。

目的: 验证 W1 止损前提 — 能否复现 "原生置信度仍高但位姿误差变大"。
"""
import os, sys
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from signals.degradation import degrade_frame, DEGRADATION_PROFILES
from geometry.pose import to_4x4, inv_se3, relative_pose

SEQ_CAM = "/var/tmp/ljq2/data/boreas/boreas-2020-11-26-13-58/camera"
OUT_ROOT = os.path.join(ROOT, "experiments", "degraded")

# 复用干净帧文件名
CLEAN_FRAMES = sorted([f for f in os.listdir(SEQ_CAM) if f.endswith(".png")])


def rot_deg(R1, R2):
    R = R1.T @ R2
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def make_degraded_images(profile_name, params):
    """把 8 帧干净图按 profile 退化, 存到 OUT_ROOT/<profile>/。"""
    d = os.path.join(OUT_ROOT, profile_name)
    os.makedirs(d, exist_ok=True)
    for f in CLEAN_FRAMES:
        img = np.array(Image.open(os.path.join(SEQ_CAM, f)).convert("RGB"))
        out = degrade_frame(img, **params)
        Image.fromarray(out).save(os.path.join(d, f))
    return d


def run_vggt(img_dir, out_dir):
    """调用 run_vggt.py 推理。"""
    os.makedirs(out_dir, exist_ok=True)
    code = f"""
import sys, os
sys.path.insert(0, {ROOT!r})
os.chdir({ROOT!r})
exec(open('infer/run_vggt.py').read().replace(
    'argparse.ArgumentParser()', 'argparse.ArgumentParser()'))
"""
    # 直接复用 subprocess 更稳
    import subprocess
    r = subprocess.run(
        [sys.executable, os.path.join(ROOT, "infer", "run_vggt.py"),
         "--img_dir", img_dir, "--out", out_dir],
        capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        print(r.stderr[-1000:])
        raise RuntimeError(f"VGGT failed for {img_dir}")
    return os.path.join(out_dir, "vggt_out.npz")


def eval_profile(profile_name, npz_path, gt_npz):
    """计算该退化档的 RPE 与置信度。"""
    d = np.load(npz_path, allow_pickle=True)
    g = np.load(gt_npz, allow_pickle=True)
    T_wc_pred = inv_se3(to_4x4(d["T_cw"]))
    T_wc_gt = g["T_wc_gt"]

    rpe_rot, rpe_trans = [], []
    for i in range(1, len(T_wc_pred)):
        Zp = relative_pose(T_wc_pred[i-1], T_wc_pred[i])
        Zg = relative_pose(T_wc_gt[i-1], T_wc_gt[i])
        rpe_rot.append(rot_deg(Zp[:3, :3], Zg[:3, :3]))
        rpe_trans.append(abs(np.linalg.norm(Zp[:3, 3]) - np.linalg.norm(Zg[:3, 3])))

    depth_conf = d["depth_conf"].mean()
    world_conf = d["world_conf"].mean()
    return {
        "profile": profile_name,
        "rpe_rot_mean": np.mean(rpe_rot),
        "rpe_trans_mean": np.mean(rpe_trans),
        "depth_conf": depth_conf,
        "world_conf": world_conf,
    }


def main():
    gt_npz = os.path.join(ROOT, "experiments", "w1_infer", "gt_camera_poses.npz")
    results = []
    for pname, params in DEGRADATION_PROFILES.items():
        print(f"\n===== {pname} {params} =====")
        img_dir = make_degraded_images(pname, params)
        out_dir = os.path.join(OUT_ROOT, pname + "_out")
        npz = run_vggt(img_dir, out_dir)
        res = eval_profile(pname, npz, gt_npz)
        results.append(res)
        print(f"  RPE rot={res['rpe_rot_mean']:.2f}°  trans={res['rpe_trans_mean']:.3f}m  "
              f"depth_conf={res['depth_conf']:.3f}  world_conf={res['world_conf']:.3f}")

    # 汇总表
    print("\n" + "=" * 75)
    print(f"{'profile':<10} {'RPE_rot(°)':<12} {'RPE_trans(m)':<14} {'depth_conf':<12} {'world_conf':<12}")
    print("-" * 75)
    for r in results:
        print(f"{r['profile']:<10} {r['rpe_rot_mean']:<12.2f} {r['rpe_trans_mean']:<14.3f} "
              f"{r['depth_conf']:<12.3f} {r['world_conf']:<12.3f}")
    print("=" * 75)

    np.savez(os.path.join(OUT_ROOT, "degradation_summary.npz"),
             **{f"{r['profile']}_{k}": v for r in results for k, v in r.items() if k != "profile"})


if __name__ == "__main__":
    main()
