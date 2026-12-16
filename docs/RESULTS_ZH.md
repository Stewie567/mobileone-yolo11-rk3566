# 论文结果与复现指南

**Input handling and queue policy shape latency and frame coverage for YOLO11 on RK3566**

[逐图逐表索引](PAPER.md) · [六幅可编辑图](../examples/figures/paper/) · [逐帧记录](../realtime/records/) · [实验协议与中文报告](REALTIME_EXPERIMENT_REPORT_ZH.md)

## 先看两个问题

**同一个模型为什么会积压？** Hybrid-6 的 NPU 调用约为 38 ms。默认输入下，主机仅传入图像就要约 43 ms。采用查表归一化及绑定内存后，单帧平均处理时间由 85.520 ms 降至 47.543 ms，降幅 44.41%。在每秒 20 张、先进先出（FIFO）的三个 12 s 窗口内，720 次到达中在窗口关闭前完成的数量由 418 增至 720。详见[图 3](../examples/figures/paper/Figure_3.svg)和[逐轮记录](../realtime/results/stream_rounds.csv)。

**吞吐量接近，能按时返回多少结果？** 在每秒 30 张的三个 12 s 窗口内，绑定输入的 Hybrid-6 每种策略各有 1,080 次到达。FIFO 下 12 帧在各自入队后 100 ms 内返回结果。仅保留最新等待帧时，759 帧按时返回，321 帧被替换。完成帧的响应时间 P95 由 4,924.46 ms 降至 79.74 ms。按时覆盖率的分母包括被替换的帧。详见[图 4](../examples/figures/paper/Figure_4.svg)和[回放汇总](../realtime/results/stream_summary.csv)。

## 在本地核对

在仓库根目录执行以下命令。首条只依赖 Python 标准库。绘图建议在独立环境中运行，数据来自仓库已有记录，无需连接开发板。

```bash
python tools/check_paper.py
python -m pip install -r environments/paper-figures.txt
python analysis/plot_paper.py --formats svg --out runs/paper
```

论文图使用 Arial。脚本也支持 Liberation Sans 和 DejaVu Sans。仅生成指定图时，可在绘图命令末尾加 `--only 3 4`。旧版绘图脚本和记录保留在原路径。

## 数据和精度口径

输送带结果对应原有 234 张验证图像，共 1,557 个标注。训练集与验证集共享 169 个根据文件名识别的来源组。两个分区还存在两组字节完全相同的图像。配对置信区间在模型权重固定的条件下估计。NEU-DET 单独用于校准方法比较。详见[划分计数](../provenance/dataset_counts.json)和[配对分析](PROCESSING_AND_UNCERTAINTY.md)。

| 数据集 | 划分 | 图片/类别 | 模型与结果 |
|---|---|---|---|
| 输送带公开划分 | val | 234 / 4 | 两种架构的 FP、Normal、MMSE 和六种 MobileOne Hybrid，[共 12 种配置](../examples/results/Main_12_Configurations.csv) |
| NEU-DET | val | 180 / 6 | 两种架构各用 Normal 和 MMSE 校准，[共 4 种配置](../examples/results/neu_corrected_val180.csv) |

[输送带类别](../configs/conveyor_classes.txt) 0–3 依次为 block、crack、foreign、hole。另有 235 张测试图像未参与评估。[NEU-DET 类别](../configs/neu_classes.txt) 0–5 依次为 crazing、inclusion、patches、pitted_surface、rolled-in_scale、scratches。

输送带的 12 组预测均通过离线复核。NEU-DET 的 4 个既有 INT8 模型各处理 180 张验证图像，720 次推理全部完成。所有预测文件齐全，类别编号均在有效范围内，也没有图像触发 128 框截断。板端图片与原验证集逐字节一致，六类标注数依次为 71、112、83、42、58 和 64，共 430 个。详见[验证记录](../provenance/neu_full180_20261020.json)和[文件清单](../provenance/neu_full180_manifest.json)。

| NEU-DET 模型 | P | R | AP50 | AP50:95 |
|---|---:|---:|---:|---:|
| YOLO11n Normal | 0.71146 | 0.72440 | 0.70252 | 0.38384 |
| YOLO11n MMSE | 0.75217 | 0.72900 | 0.73333 | 0.39853 |
| MobileOne Normal | 0.71718 | 0.69739 | 0.70117 | 0.37609 |
| MobileOne MMSE | 0.73653 | 0.73773 | 0.74588 | 0.39692 |

精确率 P 和召回率 R 取各类别 F1 最大时的值，再对类别求宏平均。每类的置信度阈值可以不同。上表保留五位小数，计算差值时使用未舍入的数值。[Hybrid 编号表](../configs/paper_hybrid_label_map.csv)列出了论文编号与原文件编号的对应关系。

[补表 S1 的历史计时](../examples/results/neu_historical_calls.csv)只覆盖输入已就绪后的 `rknn_run` 调用。用 `model` 字段关联准确率表，`config_id` 对应论文中的简称。准确率复核沿用既有模型，未重测帧率。原始预测和模型文件不随代码分发。
