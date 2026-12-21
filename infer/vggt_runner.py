"""
infer/vggt_runner.py — VGGT 推理封装（模型只加载一次）

ChatGPT 建议：把推理从 subprocess 封装成可复用类，避免 100+ 窗口时重复加载权重。
"""
import os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "vggt_repo"))

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


class VGGTRunner:
    def __init__(self, weights=None, device="cuda"):
        weights = weights or os.path.join(ROOT, "weights", "model.pt")
        self.dev = torch.device(device)
        # 直接加载到目标设备, 避免 CPU 上驻留多份权重导致 OOM
        state = torch.load(weights, map_location=self.dev)
        self.model = VGGT().to(self.dev)
        self.model.load_state_dict(state)
        del state
        self.model.eval()

    @torch.no_grad()
    def predict(self, image_paths):
        """
        Args:
            image_paths: list[str], 图像绝对路径 (按顺序)
        Returns:
            dict: T_cw[S,3,4], K[S,3,3], depth[S,H,W,1], depth_conf[S,H,W],
                  world_points[S,H,W,3], world_conf[S,H,W], files=image_paths
        """
        images = load_and_preprocess_images(image_paths).to(self.dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(images)
        extra, intri = pose_encoding_to_extri_intri(out["pose_enc"], images.shape[-2:])
        return {
            "T_cw": extra[0].float().cpu().numpy(),
            "K": intri[0].float().cpu().numpy(),
            "depth": out["depth"][0].float().cpu().numpy(),
            "depth_conf": out["depth_conf"][0].float().cpu().numpy(),
            "world_points": out["world_points"][0].float().cpu().numpy(),
            "world_conf": out["world_points_conf"][0].float().cpu().numpy(),
            "files": np.array(image_paths),
        }
