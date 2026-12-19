"""
W1 启动清单第 4 步：VGGT bf16 推理 6 帧。
输出：T_cw（extrinsic）、intrinsic(K)、depth、world_points、conf，落盘到 experiments/。
按 §2.5.1 约定：VGGT 原生输出 T_cw（camera-from-world），位姿图用 T_wc = inv(T_cw)。
"""
import os, sys, argparse
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "vggt_repo"))

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights", "model.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "w1_infer"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(args.device)

    exts = (".png", ".jpg", ".jpeg")
    imgs = sorted([f for f in os.listdir(args.img_dir) if f.lower().endswith(exts)])
    img_paths = [os.path.join(args.img_dir, f) for f in imgs]
    print(f"[VGGT] {len(img_paths)} 帧: {imgs}")

    print(f"[VGGT] 加载权重: {args.weights}")
    model = VGGT()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model = model.to(dev)
    model.eval()

    images = load_and_preprocess_images(img_paths).to(dev)   # [1,S,3,H,W]
    print(f"[VGGT] 输入 shape: {images.shape}")

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(images)

    # pose encoding [1,S,9] -> extri T_cw [S,3,4], intri K [S,3,3]
    extra, intri = pose_encoding_to_extri_intri(out["pose_enc"], images.shape[-2:])
    extra = extra[0].float().cpu().numpy()     # [S,3,4] camera-from-world
    intri = intri[0].float().cpu().numpy()     # [S,3,3]
    depth = out["depth"][0].float().cpu().numpy()           # [S,H,W,1]
    depth_conf = out["depth_conf"][0].float().cpu().numpy() # [S,H,W]
    world_pts = out["world_points"][0].float().cpu().numpy()  # [S,H,W,3]
    world_conf = out["world_points_conf"][0].float().cpu().numpy()

    print(f"[VGGT] T_cw: {extra.shape}  K: {intri.shape}  depth: {depth.shape}  world_pts: {world_pts.shape}")

    res = {
        "image_files": np.array(imgs),
        "T_cw": extra.astype(np.float64),            # [S,3,4] camera-from-world
        "K": intri.astype(np.float64),               # [S,3,3]
        "depth": depth.astype(np.float32),           # [S,H,W,1]
        "depth_conf": depth_conf.astype(np.float32),
        "world_points": world_pts.astype(np.float32),# [S,H,W,3]
        "world_conf": world_conf.astype(np.float32),
    }
    np.savez_compressed(os.path.join(args.out, "vggt_out.npz"), **res)
    print(f"[VGGT] 已保存 -> {args.out}/vggt_out.npz")
    print("[VGGT] 首帧 T_cw (camera-from-world):")
    print(res["T_cw"][0])


if __name__ == "__main__":
    main()
