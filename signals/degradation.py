"""
signals/degradation.py — §3.5 可控合成退化算子（可复现、参数化）

目标: 在干净帧上人工施加雾/弱光/模糊三类退化, 用于复现
  "原生置信度仍高但位姿误差变大" 的失效现象 (W1 止损前提)。

设计:
  - 全 numpy/torch 实现, 确定性 (给定 seed 可复现)
  - 每帧独立施加, 参数可调 (雾浓度, 亮度, 模糊半径)
  - 不修改原图, 输出到 experiments/degraded/
"""
import os
import numpy as np
from PIL import Image, ImageFilter


def apply_fog(img_arr, density=0.5, fog_color=220):
    """
    线性雾: I_out = I * (1-density) + fog_color * density
    模拟能见度下降。density=0 无雾, density=1 全白。
    """
    img = img_arr.astype(np.float32)
    out = img * (1 - density) + fog_color * density
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_dim(img_arr, brightness=0.3):
    """
    弱光/夜间: I_out = I * brightness
    brightness=1 不变, brightness=0.05 接近全黑。
    """
    out = img_arr.astype(np.float32) * brightness
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_blur(img_arr, radius=3):
    """高斯模糊: 模拟运动模糊/失焦。radius 像素半径。"""
    pil = Image.fromarray(img_arr)
    pil = pil.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.array(pil)


def degrade_frame(img_arr, fog=0.0, dim=1.0, blur=0):
    """串联退化: 先雾, 再暗, 再模糊。默认全 0/1/0 = 原样。"""
    out = img_arr
    if fog > 0:
        out = apply_fog(out, density=fog)
    if dim < 1.0:
        out = apply_dim(out, brightness=dim)
    if blur > 0:
        out = apply_blur(out, radius=blur)
    return out


# 预设退化场景 (§3.5)
DEGRADATION_PROFILES = {
    "clean":   dict(fog=0.0,  dim=1.0,  blur=0),     # 对照
    "foggy":   dict(fog=0.6,  dim=1.0,  blur=0),     # 中等雾
    "night":   dict(fog=0.0,  dim=0.15, blur=0),     # 弱光/夜间
    "blurry":  dict(fog=0.0,  dim=1.0,  blur=5),     # 失焦/运动模糊
    "severe":  dict(fog=0.5,  dim=0.25, blur=3),     # 复合严重退化
}
