# ReViT

**Re**liability-driven **Vi**sion-Transformer Inference **T**rust

基于 VGGT 的可靠性驱动多视图三维重建——重建"原生置信度失效"并设计多信号诊断替代方案。

## 项目定位

VGGT（2025 基础模型）在高重叠理想帧上表现优秀，但其原生置信度在低重叠、极端旋转、雾/弱光/模糊退化下会出现"越错越自信"。ReViT 要解决的核心问题：用多信号（几何闭合、深度一致性、位姿图收敛性）替代单一原生置信度。

## 核心约定（§2.5.1）

- `T_wc ∈ SE(3)`：相机系 → 世界系；`T_cw = T_wc⁻¹`
- VGGT 原生输出 `T_cw`（camera-from-world），位姿图用 `T_wc = inv(T_cw)`
- 相对位姿 `Z_ij = T_wc,i⁻¹ · T_wc,j`
- 扰动方向：左乘 `T_wc,i ← Exp(δ_i^) · T_wc,i`
- 全程 float64（GT 与优化），避免 ENU 大坐标量化

## 目录结构

```
ljq2/
├── geometry/        # 位姿约定 + Boreas GT 对齐
│   ├── pose.py          # T_cw/T_wc/Z_ij、SE(3) Log、恒等式断言
│   └── boreas_gt.py     # §3.7 四步对齐（外参链/时间同步/相对起点/Umeyama）
├── signals/         # §3.5 合成退化 + W2 多信号
│   └── degradation.py   # 雾/弱光/模糊参数化退化
├── infer/           # VGGT 推理封装
│   └── run_vggt.py
├── scripts/         # W1 启动清单实验脚本
│   ├── w1_gt_align.py
│   ├── w1_calib_vs_error.py
│   ├── w1_ate_rpe.py
│   └── w1_degraded_eval.py
├── data -> /var/tmp/ljq2/data            # Boreas 子序列（NVMe）
├── weights -> /var/tmp/ljq2/weights       # VGGT-1B 权重（NVMe）
└── experiments -> /var/tmp/ljq2/experiments # 推理产物（NVMe）
```

## 当前进度（W1 启动清单，§9.4）

| 步 | 内容 | 状态 |
|---|---|---|
| 1 | Boreas 子序列下载（相机图+GT+标定） | ✅ |
| 2 | GT 四步对齐 | ✅ |
| 3 | `T_cw→T_wc` + 恒等式断言（max err 3.3e-7） | ✅ |
| 4 | VGGT bf16 推理 8 帧 | ✅ |
| 5 | 置信度 vs 位姿误差散点 | ✅ |
| 6 | ATE/RPE 基线 | ✅ |
| 7 | §3.5 合成退化管线 | ✅（负面发现） |

## W1 基线数值（8 帧干净连续帧，P0 修复版）

- 时间跨度 0.35s（50ms/帧 × 7 步），轨迹长 2.42m，直行
- **Sim3 尺度 s = 21.73**（VGGT 输出非米制，已校正）
- ATE（Sim3 对齐）：RMSE 0.0164 m
- RPE 旋转：mean **0.06°/步**
- RPE 平移向量：mean **0.025 m**/步（含方向误差）
- RPE 平移方向角：mean 1.99°
- 原生置信度（统计值，非概率）：depth_conf ≈ 1.26 / world_conf ≈ 1.45

## 关键负面发现（措辞收紧）

在 Boreas 单个高重叠、短基线 8 帧窗口中，初步合成退化（雾/弱光/模糊）实验**未观察到明确的原生置信度失效现象**。后续将进一步考察几何条件变化（低重叠/大 Stride）与跨视图非一致性退化的影响。

> 注：此前版本曾错误调用外参链把 `camera_poses.csv`（已是相机位姿）再转换一次，导致 GT 轨迹方向错位、RPE 旋转虚高。已按 pyboreas 官方 `get_transform` 约定修复。
