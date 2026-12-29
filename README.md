# ReViT

**Re**liability-driven **Vi**sion-Transformer Inference **T**rust

基于 VGGT 的重叠多窗口重建与位姿评估流程：跨窗尺度同步、相对位姿融合、位姿图对照，以及同源深度的跨视图一致性评价。

## W30 固定补偿与跨日互换

W29 在 W26 已知片段上，去冗余后的跨段查询比不查询的停车误差低 30.24%，但比固定补偿高 4.96%。[W30 协议](report/w30_protocol.md)在服务器复用冻结窗口，按日期互换修正量，分开检验固定补偿的成本和查询量的事件信息。W26 仅供诊断，W28 新时间段单独复验。

## W29 删除静止冗余后，跨段查询还有多少价值

[W29 协议](report/w29_protocol.md)在相同的 60 个时刻比较原始采样、图像去冗余和等帧数均匀采样。选定区间的跨段查询与同预算的其他位置比较，分别检查静止期虚假位移、起步后尺度跳变和低速误修正。优先使用 W28 正式新片段，W26 仅供回顾性诊断。

## W28 锚窗共享画面时限制尺度修正

W27 停车平移误差比同条件固定补偿低 10.97%，但 1 像素筛选使低速组误差比不筛选时高 19.41%。[W28 协议](report/w28_protocol.md)在两端锚窗共享画面时，用运动与深度两条尺度路径的差限制修正方向和幅度。单独报告旧片段回放，在 24 个历史日期中排除已用时间段后检验低速风险和停车收益。

## W27 校准后的事件测量与低速保护

W26 的正序查询在 11 个停车日期上全部优于 hard，平均平移误差下降 38.58%，但比用 W25 真值校准的固定补偿高 6.91%。[W27 协议](report/w27_protocol.md)将相同的校准量用于查询和常数对照，检查当前事件的测量是否带来额外收益。用连续低视差筛选低速误触发，并在 21 个已知停车日期上按地点整组留出复核。本轮为服务器 CPU 回放。

## W26 起停修正量的跨日期检验

W25 的双向查询在停车段相对 hard 降低平移误差 26.96%，相对其他片段的典型修正仅降低 1.26%，去掉最佳日后优势消失。[W26 协议](report/w26_protocol.md)在与 W25 不同的 12 个候选日期上选新片段，比较单次正序查询与预先固定的补偿，逐个交换事件修正量，并在低速片段检查误触发风险。

## W25 用起停两侧运动估计跨段尺度

W24 的 peak 相对 hard 平均停车平移误差增加 9.88%，六项检查通过三项。hard 在 10 个停车日期中有 9 天出现后段相对尺度偏小。[W25 协议](report/w25_protocol.md)保留 hard，在持续低视差区间两侧各取四帧，用最多两次新增查询估计跨段尺度。对照包括单向查询、同预算深度估计和其他片段的典型修正量。复用 W23 的已知日期。

## W24 起停边界的运动证据与误差归因

W23 在 10 个同日配对中通过 6/7 项检查。停车段连续调权 gate 相对 full 的平均平移误差降低 53.98%，相对硬切换 hard 却高 6.30%。约 98.6% 的净增误来自同一停车地点的两个日期。[W24 协议](report/w24_protocol.md)在 CPU 上回放 W23 的逐窗缓存，检查起停边界仍有可用运动时能否改进尺度传递，用等次数对照和分区替换区分切换位置与误差传播。

## W23 停车再起步与连续行驶配对检验

W22 的 gate 在 W17 日期组平均降误 28.97%，仅赢了两个出现完整低运动区间的日期。W18 日期组平均降误 23.68%，相对 full 仅降 0.07%。[W23 协议](report/w23_protocol.md)固定 W22 参数，预先按真值位置选取新片段，同日配对停车和连续行驶场景，检验尺度跳变、平移精度和硬切换对照。模型只使用图像。

## W22 低视差下的跨窗尺度传递

W21 的 full 在 W17 日期组降误 3.71%，在 W18 日期组降误 23.62%。后者约 98% 的净收益来自一天，两批的机制对照均未通过。[W22 协议](report/w22_protocol.md)保留固定 s3 原链，检查用视差调节运动与深度的权重能否减小低运动区的尺度跳变。两种顺序共需 648 次 GPU 前向，八种方法共享预测。

## W21 首帧顺序敏感性与几何尺度传递

W20 在 W18 日期组中观察到寄存器标记的明显影响，但 W17 顺序误差比为 36.63%，超过预定的 25%。两批的内部读出均未通过尺度风险排序检查。[W21 协议](report/w21_protocol.md)利用 W20 冻结预测拆分顺序差异，并在固定第 4 帧参考上比较运动一致性与参考距离加权。服务器仅需 CPU。

## W20 首帧标记与尺度跳变

W19 用真值辅助的交叉替换发现，跨窗尺度项约占两批平均平移改善的 98.5% 和 68.1%。从 W17 迁移固定补偿斜率后，W18 的平均误差上升。[W20 实验协议](report/w20_protocol.md)分别移动相机与寄存器标记，用换序对照检查数值影响，同时比较分层读出与几何指标对尺度跳变的排序能力。两批日期均复用历史数据。

## W19 局部几何与跨窗尺度传播

[W17 连续轨迹验证](report/w17_protocol.md)的四项预设判断均未通过，其中固定第 4 帧作参考的链式对照值得复验。[W18 新日期验证](report/w18_protocol.md)锁定该方案后，六个日期平均平移 RPE 从 3.315436 m 降至 1.601842 m，五天改善。两个日期贡献约 92% 的净改善。跨窗共享参考帧的配平对照未通过。

[W19 分析协议与服务器入口](report/w19_protocol.md)使用 CPU 只读两批归档，分别测量局部几何误差、尺度残差传播和图优化的影响。交叉替换与清零使用真值，仅用于解释已有结果。

## W16 参考帧选择与尺度同步

W15 的 Token 收益策略未胜过固定换首帧和打乱分配。双端重排用三个窗将平均平移 RPE 从 0.870916 m 降至 0.765173 m，但在固定基线尺度下略有退化。W16 复核旧缓存，再用六个新日期独立比较首帧位置和重叠帧尺度估计。[W15 结果与 W16 验证方案](report/w16_protocol.md)

## W15 相机标记的跨日期验证

W14 的预设主方法平均平移 RPE 为 0.325832 m，基线为 0.326606 m。探索项 gain_token 为 0.317967 m，收益集中在一个日期。W15 用 W14 的 30 段训练，在另外 6 个日期的 60 段上验证，并与固定换首帧、打乱分配和零额外调用的输入重排比较。[W14 结果解读与 W15 验证协议](report/w15_protocol.md)

## W14 预测额外推理的位姿收益

在相同预算下比较按当前误差和按预计收益选择片段，检验加密采样、改变首帧和 VGGT 内部相机标记的作用。W14 与 W13 可独立运行，当前两日期仅用于开发诊断。[研究计划与 W14 服务器实验协议](report/w14_protocol.md)

## W13 局部运动约束与补窗收益分解

W12-R1 的新时段验证已完成。收益排序平移 RPE 为 0.326780 m，基线为 0.326606 m。W13 在服务器上复用已保存的预测，拆分选段与选侧误差，比较硬替换、约束融合和免费平滑。[W12 结果与 W13 运行协议](report/w13_protocol.md)

## W12-R1 服务器实验

论文分支 `w9-local-actions` 目前验证固定计算预算下的首尾补窗。W12 用历史动作的有符号收益学习选段与选侧，再与固定尾端、低置信度和同位置免费重定标对照。服务器核对帧数后，W12-R1 将新时段固定为两条长路线各 15 段，历史复核仍使用三个日期。[运行命令、冻结协议与结果字段](report/w12_protocol.md)

## 基线状态（2026-12-22）

- 数据：Boreas **6 个采集日期**；开发 3 天、留出 3 天，各 45 段轨迹（stride 1/5/20）。
- 主方法：**B2 等权融合**——同一物理帧对的多个窗口来源等权平均；B0（按 offset 2→0→4 固定选源）为参照，PG0 为位姿图对照。
- 可靠性排序中的 **Ridge 四信号只用于难例排序**，不参与 B2 轨迹融合；B2 的收益不能归因于 Ridge。
- **待检验问题**：原生置信度是否在几何退化下"越错越自信"。目前 depth_conf 全局 Recall 16.95%，低于全局随机 19.87%（59/297），但单凭这一项差异不足以给出结论。
- 已冻结的数据划分与噪声尺度不再改动；本轮只做报告与统计修正，未重跑推理。

### 1. 297 窗可靠性排序（Ridge 仅用于排序）

| 信号 | 全局 Recall（59/297） | 联合分组 平移 RPE |
|---|---:|---:|
| depth_conf（原生） | 16.95% | 13.3% |
| world_conf（原生） | 18.64% | 15.0% |
| min_valid_ratio | 55.93% | 40.0% |
| depth_consistency_error | 50.85% | 46.7% |
| stride（采样基线） | 55.93% | 20.2%（组内并列期望） |
| Ridge 四信号融合 | — | 50.0% |
| 随机期望 | 19.87% | 20.21% |

全局与分组的随机基线口径不同：全局为 59/297，分组为各组 k/n 的均值。完整表与逐项说明见 [report/core_experiments.md](file:///home/member/ljq2/report/core_experiments.md)。

### 2. 90 段轨迹评估（B2 等权融合）

留出集提前划出的 3 段近静止样本单列，下表为其余 **42 段运动片段**等权统计：

| 指标，越低越好 | B0 固定来源 | B2 等权融合 | B2 相对变化 | B2 改善段数 |
|---|---:|---:|---:|---:|
| 旋转 RPE 均值 | 0.523818° | 0.502540° | −4.06% | 32/42 |
| 平移 RPE 均值 | 0.582077 m | 0.540358 m | −7.17% | 31/42 |
| ATE 均值 | 0.939019 m | 0.932403 m | −0.70% | 30/42 |
| ATE P90 | 1.750320 m | 1.752120 m | +0.10% | — |

三个留出日期的两项 RPE 均值都改善；ATE 在两个日期改善，02-02 平均增加 0.03093 m，42 段中仍有 4 段退化超过 10%。米制误差使用真值做离线 Sim(3) 尺度对齐，不能据此声称模型直接输出绝对尺度。

同一日期、同步长的两个相反案例（整段 Sim(3) 对齐后俯视，GT 与 B0/B2 同尺度）：

- [02-02 g8 s20：B2 2.6532 m，B0 5.4124 m](computer:///home/member/ljq2/report/diagnosis/trajectory_boreas-2021-02-02-14-07__g8_s20.png)
- [02-02 g16 s20：B2 14.9516 m，B0 11.9399 m](computer:///home/member/ljq2/report/diagnosis/trajectory_boreas-2021-02-02-14-07__g16_s20.png)

### 3. 18 段同源点云对照

开发与留出各 9 段、共 36 个方向对表、396 条有向帧对；三种方法共享同一深度、K、RGB 与有效掩码，仅改变位姿：

| 子集 | B0 深度相对误差 | B2 | PG0 | B2−B0 | PG0−B2 |
|---|---:|---:|---:|---:|---:|
| 开发 9 段 | 0.10281706 | 0.10272715 | 0.10275575 | −0.00008991 | +0.00002860 |
| 留出 9 段 | 0.12669632 | 0.12648782 | 0.12647874 | −0.00020850 | −0.00000908 |

差异处于 10⁻⁴ 量级且方向不一致，结论是**同源预测内部一致性大体持平**，不宣称点云或绝对几何质量提高。详见下文与 `report/cloud_dev9/`、`report/cloud_holdout9/`。

## 核心约定（§2.5.1）

- `T_wc ∈ SE(3)`：相机系 → 世界系；`T_cw = T_wc⁻¹`
- VGGT 原生输出 `T_cw`（camera-from-world），位姿图用 `T_wc = inv(T_cw)`
- 相对位姿 `Z_ij = T_wc,i⁻¹ · T_wc,j`
- 扰动方向：左乘 `T_wc,i ← Exp(δ_i^) · T_wc,i`
- 全程 float64（GT 与优化），避免 ENU 大坐标量化

## 目录结构

```
ljq2/
├── geometry/        # 位姿约定 + Boreas GT 对齐 + 跨窗尺度同步
├── signals/         # 合成退化与多信号（深度一致性等）
├── infer/           # VGGT 推理封装与窗口缓存
├── eval/            # 可靠性指标、轨迹指标
├── scripts/
│   ├── w2_bgroup_manifest.py     # 窗口清单（三窗、offset 0/2/4）
│   ├── w3_bgroup_pair_observations.py
│   ├── w4_edge_scoring.py        # 相邻边候选与评分
│   ├── w5_trajectory_fusion.py   # B0/B1/B2/B3/R/T/B4/Oracle 轨迹
│   ├── w6_pose_graph.py          # PG-adj / PG0 位姿图
│   ├── w7_cloud_prepare.py       # 18 窗深度缓存（GPU）
│   ├── w7_cloud_eval.py          # 同源深度跨视图一致性评价（CPU）
│   ├── w7_cloud_manifests.py     # 点云清单合并/拆分
│   └── w8_edge_diagnosis.py      # 难例逐边诊断与替换对照
├── data -> /var/tmp/ljq2/data            # Boreas 子序列（NVMe）
├── weights -> /var/tmp/ljq2/weights       # VGGT-1B 权重（NVMe）
└── experiments -> /var/tmp/ljq2/experiments # 推理产物（NVMe）
```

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

差异在 10⁻⁴ 量级（开发 `−0.00008991`、留出 `−0.00020850`），且前向、反向方向符号不一致（开发集前向 `+0.00006518`、反向 `−0.00024500`）。**本轮结论是同源预测内部一致性大体持平，不支持宣称点云或绝对几何质量提高。**

**GT 位姿离线诊断**：用同一深度与 K，仅把相对位姿换成 GT。为使两条轨迹可比，把 GT 的**米制平移除以该段 B2 对齐尺度**，换算到预测单位后再计算残差。结果 GT 的深度相对误差反而比 B2 高：开发 9 段平均 `+0.007898`、留出 9 段平均 `+0.009987`，18 段全部上升。这说明该指标反映的是同源预测深度与预测位姿的自洽性，GT 位姿并非严格上界。

### 难例逐边诊断

三个片段（`report/diagnosis/`）的 ATE 与正式结果一致：02-02 g8 s20 B2 `2.6532` m、02-02 g16 s20 B2 `14.9516` m（B0 `11.9399` m）、03-02 g16 s20 B2 `3.2292` m。

02-02 g16 的 11 条相邻边按来源分成三段（`edge_diagnosis.csv` 只取 `source_kind=B2` 行）：

| 相邻边 | 来源 | 平移向量误差之和 | 说明 |
|---|---|---:|---|
| 5800→5820→5840 | 仅 offset 0 两条边 | 17.88 m | 单来源，B0/B2 使用同一观测；长度仅为真值的 60% / 52% |
| 5840→5980（7 条边） | 多来源 | 26.83 m | 旋转误差之和 40.87°，这里才有融合选择空间 |
| 5980→6000→6020 | 仅 offset 4 两条边 | 42.61 m | 末边长度为真值的 2.736 倍，方向误差 55.47° |

- 四条单来源边的平移误差合计 `60.49` m，**B0 与 B2 完全相同**，这解释了两种方法为何都差；B2 相对 B0 多出的 `3.01` m ATE 来自中间七条边融合后的轨迹变化与整体对齐。
- 各边误差范数之和不能当作 ATE 贡献率；末边只有一个来源，也无法判断其他窗口在该边的表现。
- 离线替换（只改 7 条多来源边）：02-02 g8 由 `2.6532` 变为换 B0 旋转 `4.5901`、换 B0 平移 `3.7459`，均变差；02-02 g16 由 `14.9516` 变为 `13.7754` / `13.3307`，略好但仍差于全 B0 的 `11.9399`；03-02 g16 由 `3.2292` 变为 `3.0358` / `3.4382`，方向不一致。
- 因此**不根据单个留出案例改融合策略**；若要调整，需标注为探索性方案并用新日期验证。

诊断图中的位置曲线为**整段 Sim(3) 对齐后逐帧位置残差**，旋转误差使用同一对齐的全局旋转；JSON 中 `step_rotation_threshold_deg=2` 的阈值只作用于单步旋转误差，不把对齐残差当作偏离。

### P1 探索性对照：大步长末端补窗（负结果，只在开发集）

受留出难例启发的一次性探索，**未在留出集验证**，也不能当作新方案的盲测。开发集 group 0、stride 20 三段，每段在 `b+190`、`b+210` 追加两帧，形成第 4 个 8 帧窗口（相对索引 120,140,160,180,190,200,210,220），共补 6 张图、推理 3 窗、额外 24 帧。

| 方案 | ATE 均值 | 平移 RPE | 旋转 RPE | 末两边方向误差 |
|---|---:|---:|---:|---:|
| A 原 B2 | **0.8529** | **0.6043** | 0.7361 | 2.004° |
| B 旧窗按锚定边重定标 | 0.8771 | 0.6189 | 0.7361 | 2.004° |
| C 新增八帧窗 | 0.8824 | 0.6120 | **0.7202** | **1.537°** |

- C 相对 A：ATE `+0.02951`、平移 RPE `+0.00770`（变差），旋转 RPE `−0.01591`、末两边方向误差 `−0.467°`（变好）。
- 分日期看只有 12-18 一项四项全改善（`−0.0392 / −0.0343 / −0.0352 / −1.12°`），11-26 与 12-01 的 ATE、平移 RPE 都变差。
- B 只缩放平移，方向误差与 A 完全相同，未体现独立收益。
- 预设停止条件要求 C 的方向误差与平移 RPE **同时**优于 A，实际只满足前者，故**记录负结果并停止**，未扩到 15 段。新窗推理 3 窗共 6.5 s。
- 定标只用预测位姿（三条锚定边的位移长度比中位数，本批 `0.9375 / 0.9679 / 0.9195`），不读取 GT。

产物：[逐段结果](computer:///home/member/ljq2/report/p1_tail/tail_per_clip.csv)、[汇总含分日期与停止条件](computer:///home/member/ljq2/report/p1_tail/tail_summary.json)、[脚本](file:///home/member/ljq2/scripts/w9_tail_window.py)。

### W9/W10 首尾对称局部重推与固定预算回放（2026-12-22）

本轮只在三个开发日期的 15 段 stride 20 片段上实验，不读取旧留出集。每段保留原 12 个输出节点，分别实施 H（补首端）、T（补尾端）、S-H/S-T（只重定标）。30 个新增八帧窗口全部推理成功；首次核查缺少的 24 张图已按整数 GPSTime 从 Boreas 官方存储补齐。pilot 的 T 动作在 10⁻⁶ 容差内复现上述 P1 旧结果，全量 A 与已提交 B2 配对表的 ATE、旋转 RPE、平移 RPE 逐段最大绝对差均为 0。

| 动作 | 平移 RPE (m) ↓ | 旋转 RPE (°) ↓ | ATE (m) ↓ | ATE P90 (m) | 目标边方向误差 (°) | 平移 RPE 损害率 |
|---|---:|---:|---:|---:|---:|---:|
| A 原 B2 | 0.526990 | 0.456578 | 0.752263 | 1.493443 | — | — |
| H 补首端 | 0.546199 | 0.447795 | 0.793832 | **1.456155** | 1.194 | 73.3% |
| T 补尾端 | **0.518896** | **0.442663** | 0.742477 | 1.514719 | 1.331 | 60.0% |
| S-H 只重定标 | 0.533153 | 0.456578 | 0.758057 | 1.515502 | 1.232 | 53.3% |
| S-T 只重定标 | 0.522461 | 0.456578 | **0.740613** | 1.491015 | 1.847 | 60.0% |

H/T 共 30 个候选动作中 20 个为负收益。T 的平移 RPE 优于 S-T，但 ATE 略逊于 S-T；H 的平移 RPE 弱于 S-H。因此结果不支持“局部重推全面优于只重定标”，只用于检验固定预算下是否存在选择空间。

训练标签已与全动作诊断分开：`best_action` 仍保留 H/T/S-H/S-T 的全动作诊断，新增 `best_ht`、有符号的 `gain_best_ht` 和 `best_ht_or_A` 只在付费 H/T 间择优，允许放弃时才加入 A。15 段中 `best_ht_or_A` 为 A/H/T 的数量分别为 5/4/6，负收益不截断。每段新增 `batch_id`，同一路线按时间顺序每五段为一批；特征和收益按 `(seq, group, stride, base)` 连接，批次键只用于预算分组。

每批 K=3（原三批共增加 9 窗，相对原 45 窗为 20%）的整体回放如下。随机均值由每批 80 种分配精确枚举得到；真值风险与真实收益仅为离线诊断，不是可部署方法。随机 P90 并列报告两种口径：先对 15 个逐段边际期望取 P90，以及每次先对完整 15 段分配取 P90、再对 80³ 种独立分配取期望。

| 策略 | 平移 RPE (m) ↓ | P90 (m) | 获益段数 | 受损段数 |
|---|---:|---:|---:|---:|
| 随机精确期望 | 0.530325 | 1.030098（边际期望）/ 1.024754（分配期望） | 3.0（期望） | 6.0（期望） |
| 均匀全 H / 全 T / 交替 | 0.532952 / 0.530459 / 0.538634 | — | — | — |
| 低置信度 | 0.522511 | 0.965430 | 3 | 6 |
| 几何风险 | **0.514447** | 0.955386 | 5 | 4 |
| 真值风险诊断 | 0.508135 | 0.955386 | 6 | 3 |
| 真实收益上限 | **0.497139** | 0.943558 | 9 | 0 |

| 第 6 节判据 | 实测证据 |
|---|---|
| 恰好 K 的理想降幅 | 5.664%（0.526990 → 0.497139 m），达到 5% |
| 相对随机的空间 | 6.297 个百分点（以 A 为分母），超过 2 个百分点 |
| 分日期理想值优于随机 | 3/3 日期 |
| 去最大收益段敏感性 | 删除 12-18 g12 的 T（单段收益 0.210147 m）后，剩余 14 段 Oracle 为 0.473435 m、随机为 0.497446 m；Oracle 相对保留段 A 仍降 3.461% |
| 几何规则对最大收益段的敏感性 | 固定原选择、不补位，剩余 14 段 A 为 0.490408 m、几何风险为 0.491979 m，反而增加 0.320%；原 9 次调用仅保留 8 次。这是敏感性分析，不是重分配预算后的公平比较 |
| 可放弃版本 | K=3 时与恰好 K 的理想值相同，实际仍调用 9 窗 |

固定现有动作输出，进一步拆分选段与选侧；每批仍恰好执行 3 次，后三项使用真值，仅是离线诊断：

| 选段规则 | 选侧规则 | 平移 RPE (m) ↓ | 相对 A |
|---|---|---:|---:|
| 几何风险 | 随机选侧的期望 | 0.527282 | +0.06% |
| 几何风险 | 几何风险 | 0.514447 | −2.38% |
| 几何风险 | 事后较好侧（真值） | 0.506221 | −3.94% |
| 按几何指定侧的实际收益择优（真值） | 几何风险 | 0.499931 | −5.13% |
| 事后按两侧较大收益择优（真值） | 事后较好侧（真值） | 0.497139 | −5.66% |

同位置重定标对照保留几何规则的 9 个选段与选侧，只把 H/T 换成 S-H/S-T，平移 RPE 为 0.529384 m（相对 A 增加 0.45%），不新增窗口。当前数据更支持优先研究“哪些片段值得追加计算”，不能据此宣称已有稳定部署收益。

这些开发集证据满足理想上限的扩样条件，但几何策略的收益对单个最大收益段敏感。下一步先冻结几何规则、低置信度对照和主指标，做分离批次复核，再决定是否训练；本轮未训练网络，也不把结果表述为独立测试或部署收益。30 窗累计单窗预测调用耗时 60.31 s，均值 2.010 s，计时包含图片预处理与结果传回 CPU，不含模型加载、离线枚举与候选预计算。全量运行实际新推 24 窗并复用 pilot 6 窗。预算回放的显存 0 表示纯 CPU 离线回放未测部署显存。

原 b24ce19 报告保留在 `report/w9_local_actions/` 与 `report/w10_budget_replay/`。新复现产物：[W9 动作表](report/w9_local_actions_review/actions.csv)、[逐边表](report/w9_local_actions_review/edges.csv)、[训练标签与收益表](report/w9_local_actions_review/gains.csv)、[W10 逐批预算表](report/w10_budget_replay_review/budget.csv)、[选择表](report/w10_budget_replay_review/selections.csv)、[敏感性表](report/w10_budget_replay_review/sensitivity.csv)、[选段选侧与重定标消融](report/w10_budget_replay_review/policy_ablations.csv)、[失败样本](report/w10_budget_replay_review/failure_cases.csv)、[预算曲线](report/w10_budget_replay_review/budget_curve.png)、[风险收益散点图](report/w10_budget_replay_review/risk_gain_scatter.png)、[完整汇总与决策证据](report/w10_budget_replay_review/summary.json)。新旧 7 张表的共有字段逐项一致。

### W11 冻结扩样预登记（2026-12-23）

本地没有未使用的新采集路线，因此下一批不使用旧留出集，而在三条原开发路线上选取旧片段之后的分离时段。每条路线固定 `base=6500+300*i (i=0..9)`，组成两个五段批次，`batch_id=1/2`；所有片段 stride 20，片段内部及新旧片段之间的时间轴均不重叠。选择只使用帧号和 GPSTime，未读取新片段位姿、预测或收益。

协议在任何新推理前冻结几何风险、初始低置信度和随机对照，主指标为 30 段平移 RPE 均值，并预登记逐批输赢、双 P90、去最大收益段、选段选侧、同位置重定标和失败样本分析。计划需要 90 个基线窗、60 个候选窗，共 150 窗；真实几何策略只新增 18 窗。预登记时基线缺图 336 张、候选缺图 453 张；冻结提交后已下载并校验 453 张唯一缺图，90 个基线窗和 60 个候选窗均推理成功，未改模型权重。最终测试仍须另留未查看路线。

冻结产物：[30 段清单](report/w11_frozen30/clips.json)、[基线源窗口](report/w11_frozen30/source_windows.json)、[60 个候选动作](report/w11_frozen30/actions.json)、[规则与代码哈希](report/w11_frozen30/preregistration.json)、[数据可用性](report/w11_frozen30/availability.json)。

冻结规则的新旧开发集对照如下；两组 A 难度不同，分别报告，不混合平均：

| 策略 | 原 15 段 RPE（相对原 A） | 新 30 段 RPE（相对新 A） |
|---|---:|---:|
| A | 0.526990 | 0.619582 |
| 随机精确期望 | 0.530325（+0.63%） | 0.617461（−0.34%） |
| 均匀全 T | 0.530459（+0.66%） | **0.583366（−5.85%）** |
| 低置信度 | 0.522511（−0.85%） | 0.614274（−0.86%） |
| 几何风险 | **0.514447（−2.38%）** | 0.617054（−0.41%） |
| 真值风险诊断 | 0.508135（−3.58%） | 0.566126（−8.63%） |
| 真实收益上限 | 0.497139（−5.66%） | 0.546234（−11.84%） |

新 30 段随机 P90 的两种口径分别为 1.316328 m（逐段边际期望）与 1.298894 m（完整分配期望；固定种子 20261223 抽样 100000 次）。均值仍为精确期望。逐批结果如下，括号内为相对该批 A 的变化：

| 路线 | 批次 | A | 低置信度 | 几何风险 | Oracle |
|---|---:|---:|---:|---:|---:|
| 2020-11-26 | 1 | 0.191835 | 0.180863（−5.72%） | 0.193198（+0.71%） | 0.178721（−6.84%） |
| 2020-11-26 | 2 | 0.374129 | 0.366949（−1.92%） | 0.375144（+0.27%） | 0.360406（−3.67%） |
| 2020-12-01 | 1 | 0.342082 | 0.361230（+5.60%） | 0.329881（−3.57%） | 0.322366（−5.76%） |
| 2020-12-01 | 2 | 0.570314 | 0.554444（−2.78%） | 0.536359（−5.95%） | 0.536352（−5.96%） |
| 2020-12-18 | 1 | 1.443582 | 1.426725（−1.17%） | 1.452490（+0.62%） | 1.407436（−2.50%） |
| 2020-12-18 | 2 | 0.795551 | 0.795432（−0.01%） | 0.815250（+2.48%） | 0.472126（−40.65%） |

几何策略仅在 2/6 新批次改善，低置信度在 5/6 批改善，Oracle 在 6/6 批改善。几何策略 18 次执行中 9 次获益、9 次受损；全部 60 个 H/T 动作中 33 个为负收益，10 段两个动作都有害。新训练标签 `best_ht_or_A` 的 A/H/T 数量为 10/4/16。

最大真实收益段为 12-18、batch 2、base 8900 的 H，单段收益 0.686119 m。固定原选择、不补位地删除该段后，剩余 29 段 A 为 0.607123 m，Oracle 为 0.554906 m（仍降 8.60%），几何风险为 0.604494 m（仅降 0.43%，保留 17 次调用）。因此理想选择空间不由单段独占，但实际几何收益依然很弱。

新批次消融同样固定每批 K=3：

| 选段与选侧 | 平移 RPE (m) ↓ | 相对新 A |
|---|---:|---:|
| 几何选段 + 随机侧期望 | 0.615205 | −0.71% |
| 几何选段 + 几何侧 | 0.617054 | −0.41% |
| 几何选段 + 事后较好侧（真值） | 0.575544 | −7.11% |
| 按几何指定侧收益择优选段（真值） | 0.596384 | −3.74% |
| 全 Oracle（真值） | 0.546234 | −11.84% |
| 几何选段与选侧 + 同位置只重定标 | 0.618356 | −0.20% |

结论是“选择空间仍然存在，但原几何选段规则没有稳定迁移”；固定全 T 和低置信度是后续方法必须超过的对照。本轮不启动训练。新候选 60 窗的预测调用累计 126.62 s、单窗均值 2.110 s；基线 90 窗与候选 60 窗全部成功。结果产物：[动作表](report/w11_frozen30_results/actions.csv)、[标签收益表](report/w11_frozen30_results/gains.csv)、[逐批预算](report/w11_frozen30_results/budget.csv)、[选择](report/w11_frozen30_results/selections.csv)、[敏感性](report/w11_frozen30_results/sensitivity.csv)、[消融](report/w11_frozen30_results/policy_ablations.csv)、[失败样本](report/w11_frozen30_results/failure_cases.csv)、[完整汇总](report/w11_frozen30_results/summary.json)。

### 复现命令

```bash
DEV_CACHE=/var/tmp/ljq2/experiments/triple_m6dPtt
HOLD_CACHE=/var/tmp/ljq2/experiments/holdout_bOlWlj
CLOUD_CACHE=/var/tmp/ljq2/experiments/cloud18_vH0El0
WORK=$(mktemp -d)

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

# 1) 合并开发与留出的 bgroup_manifest 列表，交给 prepare 按六个日期筛选
python scripts/w7_cloud_manifests.py merge \
  --inputs "$DEV_CACHE/bgroup_manifest.json" "$HOLD_CACHE/bgroup_manifest.json" \
  --out "$WORK/manifest_6dates.json"

# 2) 54 窗 = 6 日期 × group 0 × stride 1/5/20；已有旧 18 窗时只推理新增 36 窗
python scripts/w7_cloud_prepare.py --manifest "$WORK/manifest_6dates.json" \
  --out-dir "$WORK/cloud_all" --groups 0 --strides 1,5,20 \
  --reuse-dir "$CLOUD_CACHE" \
  --seqs "boreas-2020-11-26-13-58,boreas-2020-12-01-13-26,boreas-2020-12-18-13-44,boreas-2021-01-15-12-17,boreas-2021-02-02-14-07,boreas-2021-03-02-13-38"

# 3) 按原日期划分拆回开发 27 窗、留出 27 窗
python scripts/w7_cloud_manifests.py split --cloud-manifest "$WORK/cloud_all/cloud_manifest.json" \
  --dev-seqs boreas-2020-11-26-13-58 boreas-2020-12-01-13-26 boreas-2020-12-18-13-44 \
  --holdout-seqs boreas-2021-01-15-12-17 boreas-2021-02-02-14-07 boreas-2021-03-02-13-38 \
  --out-dir "$WORK"

# 旧 6 段（修正后的评价）写入新目录，历史结果保留在 report/cloud
python scripts/w7_cloud_eval.py --cloud-manifest "$CLOUD_CACHE/cloud_manifest.json" \
  --noise-scales report/pg/dev/pose_graph_summary.json --out-dir report/cloud_fixed \
  --solver trf --max-nfev 100 --tol 1e-6
python scripts/w7_cloud_eval.py --cloud-manifest "$WORK/cloud_manifest_dev9.json" \
  --noise-scales report/pg/dev/pose_graph_summary.json --out-dir report/cloud_dev9 \
  --solver trf --max-nfev 100 --tol 1e-6 --gt-diagnostic
python scripts/w7_cloud_eval.py --cloud-manifest "$WORK/cloud_manifest_holdout9.json" \
  --noise-scales report/pg/dev/pose_graph_summary.json --out-dir report/cloud_holdout9 \
  --solver trf --max-nfev 100 --tol 1e-6 --gt-diagnostic

# P1 探索性对照（需要 GPU；已缓存的新窗直接复用）
python scripts/w9_tail_window.py --manifest "$DEV_CACHE/bgroup_manifest.json" \
  --cache-dir "$DEV_CACHE" --tail-cache-dir /var/tmp/ljq2/experiments/tail_w9 \
  --out-dir report/p1_tail

# W9：生成清单并只下载缺图，先跑 pilot，再复用缓存跑全量
W9_EXP=/var/tmp/ljq2/experiments/w9_local_actions
python scripts/w9_action_manifest.py --manifest "$DEV_CACHE/bgroup_manifest.json" \
  --boreas-root /var/tmp/ljq2/data/boreas --fetch
python scripts/w9_local_actions.py --manifest "$DEV_CACHE/bgroup_manifest.json" \
  --cache-dir "$DEV_CACHE" --action-cache-dir "$W9_EXP/cache" \
  --out-dir "$W9_EXP/pilot" --stage pilot --device cuda:0
python scripts/w9_local_actions.py --manifest "$DEV_CACHE/bgroup_manifest.json" \
  --cache-dir "$DEV_CACHE" --action-cache-dir "$W9_EXP/cache" \
  --out-dir "$W9_EXP/all" --stage all --device cuda:0
python scripts/w9_evaluate.py --predictions-dir "$W9_EXP/all" --out-dir report/w9_local_actions_review

# W10：纯 CPU，不读取 GT 文件；随机均值与两种 P90 均按五段批次计算
python scripts/w10_budget_replay.py --actions report/w9_local_actions_review/actions.csv \
  --features report/w9_local_actions_review/features.csv --gains report/w9_local_actions_review/gains.csv \
  --out-dir report/w10_budget_replay_review

# W11：先提交冻结协议；随后下载缺图，GPU 空闲时才运行两条推理命令
W11_EXP=/var/tmp/ljq2/experiments/w11_frozen30
python scripts/w11_expansion_manifest.py --boreas-root /var/tmp/ljq2/data/boreas --fetch
python scripts/w2_bgroup_manifest.py --protocol triple \
  --src-manifest report/w11_frozen30/source_windows.json \
  --seq-dir /var/tmp/ljq2/data/boreas --out-dir "$W11_EXP"
python scripts/w1_multi_seq_eval.py --manifest "$W11_EXP/bgroup_manifest.json" \
  --output-dir "$W11_EXP" --gpu 0 --resume
python scripts/w9_local_actions.py --manifest "$W11_EXP/bgroup_manifest.json" \
  --cache-dir "$W11_EXP" --actions report/w11_frozen30/actions.json \
  --action-cache-dir "$W11_EXP/action_cache" --out-dir "$W11_EXP/all" \
  --stage all --device cuda:0
python scripts/w9_evaluate.py --predictions-dir "$W11_EXP/all" --paired "" \
  --out-dir report/w11_frozen30_results
python scripts/w10_budget_replay.py --actions report/w11_frozen30_results/actions.csv \
  --features report/w11_frozen30_results/features.csv --gains report/w11_frozen30_results/gains.csv \
  --out-dir report/w11_frozen30_results
```

`prepare` 需要 GPU，`eval` 与诊断只需 CPU。拆分后的两个清单与仓库内使用的一致：各 27 窗、9 段。
