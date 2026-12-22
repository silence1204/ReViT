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

## 多窗口位姿与点云复核（2026-12-22）

### 数据划分与当前决策

- 开发集：2020-11-26、2020-12-01、2020-12-18 三个日期；留出集：2021-01-15、2021-02-02、2021-03-02 三个日期。
- 每个日期取 5 个起点、stride 1/5/20，各 45 段。留出集 `2021-02-02 group 4` 的三段为推理前固定的近静止子集，其余 42 段为运动子集。
- 当前最佳主方法仍为 **B2 等权融合**。PG0 只在部分步长或片段改善，未复现稳定整体收益。
- 开发集拟合一次 `rot_rad=0.001058945844039821`、`trans_normalized=0.02333252031247782`；留出集直接读取该 JSON，不重新拟合。TRF、`max_nfev=100`、`tol=1e-6`，两套 PG 均 45/45 收敛。

| 数据子集 | B2 ATE 均值 (m) | PG-adj ATE 均值 (m) | PG0 ATE 均值 (m) | PG0−B2 (m) |
|---|---:|---:|---:|---:|
| 开发集 45 段 | 0.336126 | 0.336126 | 0.336520 | +0.0003945 |
| 留出集 45 段 | 0.870246 | 0.870680 | 0.883533 | +0.0132876 |
| 留出运动 42 段 | 0.932403 | 0.932869 | 0.946640 | +0.0142367 |

近静止 3 段的旋转 RPE 均值（B0/B2/PG0）为 0.036370/0.034766/0.037137°，Sim(3) 尺度均值为 0.046364/0.047441/0.054874；ATE 仅约 35 微米，不能解释为绝对高精度或 PG0 收益。

留出运动子集中，B2−B0 的平均 ATE 为 −0.006616 m、胜率 71.4%，但 P90 从 1.750320 m 略升至 1.752120 m，仍有 4/42 段退化超过 10%。PG0 的 P90 为 1.767126 m，高于 B2 的 1.752120 m。开发集 stride 20 的 PG0 平均差为 −0.004032 m，但留出集 stride 20 变为 +0.038002 m，不能宣称大间隔场景稳定受益。完整配对结果见 `report/pg/`；报告同时保留 `all_pairs` 与 `converged_pairs`，不剔除未收敛片段。

### 同源深度点云对照

首轮固定开发集三日期 `group 0` 的 stride 5/20，共 6 段、18 个八帧窗口。旧缓存没有逐像素深度，因此只补推这 18 窗，另存 depth、depth_conf、预处理 RGB、K 和同源 T_wc；新位姿/K 与旧缓存逐项一致。每个物理帧按 offset 2→0→4 选择唯一深度来源，三种方法共享深度、K、RGB 与有效掩码，仅改变轨迹。

| 方法 | 跨帧深度相对误差 ↓ | 有效重投影覆盖率 ↑ |
|---|---:|---:|
| B0 | 0.110826569 | 0.664824791 |
| B2 | 0.110699946 | 0.664753452 |
| PG0 | 0.110695622 | 0.664751464 |

PG0−B2 的误差均值差仅 −4.32×10⁻⁶，覆盖率均值差为 −1.99×10⁻⁶，不构成明确点云收益。6 段共 132 个双向帧对，无共同有效像素不足 32 的帧对。结果表、同视角图和示例 PLY 见 `report/cloud/`。这些指标只表示同源预测的跨视图一致性，**不代表绝对三维精度**；动态物体、遮挡和低重叠仍是失败条件。

### 评价修正与扩样（2026-12-22 第二轮）

**评价修正**：最近邻采样改为像素中心范围 `u >= -0.5`、`u < width - 0.5`，索引统一用 `floor(u + 0.5)`；目标端采样改为读取目标帧 `valid_mask`，不再只看深度。合成验收：32×32 恒等投影由 900 个共同像素变为 1024 个、误差为 0；源端全有效而目标端置信度全部低于阈值时共同像素为 0、覆盖率为 0、误差为空；单位深度平面上 PG0 相对 z 位移 0.1 的相对误差仍为 0.090909。

旧 18 窗回归（`report/cloud_fixed/`，逐段对照见 `fixed_vs_previous.csv`）：

| 方法 | 误差 修正前 | 误差 修正后 | 覆盖率 修正前 | 覆盖率 修正后 |
|---|---:|---:|---:|---:|
| B0 | 0.110826569 | 0.110892408 | 0.664825 | 0.665382 |
| B2 | 0.110699946 | 0.110767088 | 0.664753 | 0.665305 |
| PG0 | 0.110695622 | 0.110762911 | 0.664751 | 0.665307 |

修正只让边缘像素重新计入，平均误差上升约 6.6×10⁻⁵，覆盖率的微小上升与该解释一致。

**覆盖率必须拆方向**。旧 6 段的 B2 前向（i < j）覆盖率为 stride 5 `0.5190`、stride 20 `0.1608`，反向分别为 `0.9954`、`0.9861`。前向投影落在图内并不等于目标视角可见，因此逐段表同时给出前向/反向的覆盖率、共同有效像素占比与无重叠计数。

**扩样**：复用旧 18 窗并新推 36 窗（共 54 窗、18 段），覆盖开发与留出各三个日期、`group 0`、stride 1/5/20。

| 子集 | 段数 | B0 误差 | B2 误差 | PG0 误差 | B2−B0 | PG0−B2 |
|---|---:|---:|---:|---:|---:|---:|
| 开发 9 段 | 9 | 0.10281706 | 0.10272715 | 0.10275575 | −0.00008991 | +0.00002860 |
| 留出 9 段 | 9 | 0.12669632 | 0.12648782 | 0.12647874 | −0.00020850 | −0.00000908 |

前向/反向覆盖率（B2）：

| 子集 | stride 1 | stride 5 | stride 20 |
|---|---|---|---|
| 开发 9 段 前向 / 反向 | 0.8243 / 0.9982 | 0.5190 / 0.9954 | 0.1608 / 0.9861 |
| 留出 9 段 前向 / 反向 | 0.7268 / 1.0000 | 0.3938 / 0.9920 | 0.2070 / 0.9745 |

差异仍在 10⁻⁵ 量级，且前向、反向方向符号不一致（开发集前向 `+0.00006518`、反向 `−0.00024500`）。**本轮结论是同源预测内部一致性大体持平，不支持宣称点云或绝对几何质量提高。**

**GT 位姿离线诊断**：用同一深度与 K，仅把相对位姿换成 GT（平移统一用该段 B2 Sim(3) 尺度换到米制），GT 的深度相对误差反而比 B2 高：开发 9 段平均 `+0.007898`、留出 9 段平均 `+0.009987`。说明该指标反映的是同源预测深度与预测位姿的自洽性，GT 位姿并非严格上界。

### 难例逐边诊断

三个片段（`report/diagnosis/`）的 ATE 与正式结果一致：02-02 g8 s20 B2 `2.6532` m、02-02 g16 s20 B2 `14.9516` m（B0 `11.9399` m）、03-02 g16 s20 B2 `3.2292` m。

- 02-02 g16：4 条单来源边（offset 4）平移误差合计 `60.49` m，7 条多来源边旋转误差合计 `40.87°`、平移合计 `26.83` m；最大的单边误差是 `6000→6020` 的 `32.15` m。多窗口在该段共同失效，不是单独的融合权重问题。
- 离线替换（只改 7 条多来源边）：02-02 g8 由 `2.6532` 变为换 B0 旋转 `4.5901`、换 B0 平移 `3.7459`，均变差；02-02 g16 由 `14.9516` 变为 `13.7754` / `13.3307`，略好但仍差于全 B0 的 `11.9399`；03-02 g16 由 `3.2292` 变为 `3.0358` / `3.4382`，方向不一致。
- 因此**不根据单个留出案例改融合策略**；若要调整，需标注为探索性方案并用新日期验证。

### 复现命令

```bash
DEV_CACHE=/var/tmp/ljq2/experiments/triple_m6dPtt
HOLD_CACHE=/var/tmp/ljq2/experiments/holdout_bOlWlj
CLOUD_CACHE=/var/tmp/ljq2/experiments/cloud18_vH0El0
CLOUD_ALL=/var/tmp/ljq2/experiments/cloud_all_4vTKzn

python scripts/w6_pose_graph.py --manifest "$DEV_CACHE/bgroup_manifest.json" \
  --cache-dir "$DEV_CACHE" --out-dir report/pg/dev --solver trf --max-nfev 100 --tol 1e-6
python scripts/w6_pose_graph.py --manifest "$HOLD_CACHE/bgroup_manifest.json" \
  --cache-dir "$HOLD_CACHE" --out-dir report/pg/holdout --solver trf --max-nfev 100 --tol 1e-6 \
  --noise-scales report/pg/dev/pose_graph_summary.json
python ReViT_pg_report.py --dev report/pg/dev --holdout report/pg/holdout \
  --out report/pg/pg_paired.csv

# 逐边诊断（CPU，只读留出缓存）
python scripts/w8_edge_diagnosis.py --manifest "$HOLD_CACHE/bgroup_manifest.json" \
  --cache-dir "$HOLD_CACHE" --out-dir report/diagnosis

# 点云：prepare 需要 GPU，可复用已有窗口；eval 只需 CPU
python scripts/w7_cloud_prepare.py --manifest /var/tmp/ljq2/experiments/cloud_manifest_6dates.json \
  --out-dir "$CLOUD_ALL" --seqs "boreas-2020-11-26-13-58,boreas-2020-12-01-13-26,boreas-2020-12-18-13-44,boreas-2021-01-15-12-17,boreas-2021-02-02-14-07,boreas-2021-03-02-13-38" \
  --groups 0 --strides 1,5,20 --reuse-dir "$CLOUD_CACHE"
python scripts/w7_cloud_eval.py --cloud-manifest "$CLOUD_CACHE/cloud_manifest.json" \
  --noise-scales report/pg/dev/pose_graph_summary.json --out-dir report/cloud \
  --solver trf --max-nfev 100 --tol 1e-6
python scripts/w7_cloud_eval.py --cloud-manifest /var/tmp/ljq2/experiments/cloud_manifest_dev9.json \
  --noise-scales report/pg/dev/pose_graph_summary.json --out-dir report/cloud_dev9 \
  --solver trf --max-nfev 100 --tol 1e-6 --gt-diagnostic
python scripts/w7_cloud_eval.py --cloud-manifest /var/tmp/ljq2/experiments/cloud_manifest_holdout9.json \
  --noise-scales report/pg/dev/pose_graph_summary.json --out-dir report/cloud_holdout9 \
  --solver trf --max-nfev 100 --tol 1e-6 --gt-diagnostic
```

`cloud_manifest_dev9.json` 与 `cloud_manifest_holdout9.json` 由 `cloud_all` 清单按日期过滤得到，各 27 窗、9 段。
