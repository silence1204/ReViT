# W12 固定预算下的补窗收益排序

## 服务器运行

从仓库根目录运行。沿用 W11 的 Python、PyTorch、CUDA 和 VGGT 环境。全新克隆不会包含忽略的子目录，需要将服务器上原有的 VGGT 源码目录和权重目录分别链接为 `vggt_repo` 和 `weights`。以下命令假定从原 ReViT 工作目录开始，保留旧目录。

```bash
OLD="$PWD"
git clone --branch w9-local-actions --single-branch https://github.com/silence1204/ReViT.git ../ReViT-W12
cd ../ReViT-W12
ln -s "$OLD/vggt_repo" vggt_repo
ln -s "$OLD/weights" weights
```

已有本分支的服务器工作区可直接 `git pull --ff-only`。先确认 `vggt_repo/vggt/models/vggt.py` 与 `weights/model.pt` 存在。以下命令在服务器执行测试，通过后才会进入 GPU 实验。

```bash
python -m unittest discover -s tests -p 'test_w12_policy.py' -v && \
python -m scripts.w12_server --gpu 0 --fetch \
  --boreas-root /var/tmp/ljq2/data/boreas \
  --out-dir /var/tmp/ljq2/experiments/w12
```

- `--gpu` 按进程可见的 CUDA 编号选择。默认使用 0。若指定 `CUDA_VISIBLE_DEVICES=2`，对应参数为 `--gpu 0`。
- `--fetch` 从 Boreas 公共存储补齐缺失的相机位姿文件和图片，至多涉及三份 CSV 和 480 张 PNG。已有文件保留。离线环境可省略，缺文件时停止。
- 仅复核历史数据可运行 `python -m scripts.w12_server --history-only --out-dir /var/tmp/ljq2/experiments/w12`，仅需仓库表格、NumPy 与 Git。
- 输出按 UTC 时间分目录。同一输出根下复用逐窗缓存，中断后重跑相同命令。请勿并发共用缓存目录。若数据、权重或 VGGT 实现变更，使用新输出根。
- 完成后回传末行 `W12 complete. Return` 后的 ZIP。压缩包不含图像、模型或逐窗预测缓存。异常时保留报错和已生成的目录。

## 冻结设计

**问题**　初始窗口的可见信号能否预测额外一次局部推理的相对收益，并超过同预算下的简单规则？W11 上固定 T 的平均平移 RPE 优于原几何规则，且最大收益片段的 S-H 对照已能复现大部分改善。因此必须同时检查动作偏好、额外推理的净收益和极值依赖。

1. 历史开发集使用 W9 复核版 15 段和 W11 的 30 段。按采集日期留一，每折在其余两天的 30 段上拟合，用被留出的 15 段做预测。分别汇总 W9 和 W11。两组结果已用于方法设计，交叉验证属于开发诊断。
2. 时间外推使用同三个开发日期，固定 `base=9500+300*i`，每日期 `i=0..9`，stride 20，批次 3 和 4。每段 12 节点，最后一帧索引 12420，与 W9/W11 无帧重叠。时间轴不足、缺窗或动作失败时停止，禁止按结果替换样本。三条旧留出序列不进入此流程。独立测试需另留未查看的数据。
3. 主模型使用全部 45 段历史记录拟合。先推理 90 个基线窗。W1 同时计算基线评价，选择器仅读取原窗口预测及置信度。保存选择与哈希后才调用 W9 枚举 60 个 H/T 候选窗，再独立评价。对照所需的实际枚举成本为 150 窗，单策略按预算只需其中 90+18 窗。这里评估缓存回放，未测端到端部署加速。
4. 不更新 VGGT 权重。日期、批次、片段索引只用于分组、匹配和确定性破并列。选择器输入为侧别 T 指示量及初始目标节点的深度、世界点置信度和锚边平移方向、旋转分歧。四项连续量取 log1p。训练标签为 asinh((RPE_A − RPE_action) / 0.01 m)，保留负收益并压缩极端值。
5. 每批 5 段的 10 个动作共同减去批内特征均值，训练标签同样中心化。特征标准差仅由训练批次估计。岭回归最小化残差平方和加 10 倍系数平方和。分数仅用于排序。每段取较高分侧，并列选 H。按分数降序恰选 3 段，段间并列沿用 W10 键。未选段保留 A。

## 如何判断结果

主结果是 `future/summary.json` 中 30 段等权平均平移 RPE，单位米，越低越好。`gain_rank_minus_control_m` 为主方法减去各对照，负值有利。先看 A、固定 T 和低置信度，再看同位置免费重定标与去最大收益段。若只胜 A、移除单段后优势消失或免费对照已能解释收益，不能据此声称补窗选择有稳定优势。分日期和逐批输赢仅做描述，三日期不足以支持强泛化结论。

| 文件或策略 | 含义 |
|---|---|
| `run.json`、`future/gpu.json` | Git 版本、历史表与策略文件摘要、选择摘要、硬件与权重信息 |
| `lodo/<日期>/models.json`、`choices.csv` | 每折训练日期、参数、选择及分数 |
| `lodo/w9/`、`lodo/w11/`、`future/` | 各组独立的 summary.json、metrics.csv、per_clip.csv |
| `future/evaluation/`、`future/random.json` | 所有候选指标和 W10 随机精确均值、两种 P90 |
| `metrics.csv` | 批、日期、总体和去最大收益段的均值、P90、受益与受损数、ATE、旋转 RPE 和固定 A 尺度的 11 边平均误差 |
| `drop_max` | 删除本组全局最大真实 H/T 收益所在段，所有策略保持原选择，不补位 |
| `gain_rank`、`no_side`、`conf_only` | 主模型、去侧别、仅侧别与置信度 |
| `rank_segments_T`、`matched_scale` | 主模型同段固定 T、同段同侧只做免费重定标 |
| `oracle_gain` | 知道真实收益后的同预算上限，仅供诊断 |
