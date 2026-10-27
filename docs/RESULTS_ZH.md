# 当前有效结果与协议

公开仓库保留核验通过的结果。2026-10-27 新增完整 Hybrid 处理计时、配对 AP 区间和论文统一编号，见 [更新说明](UPDATE_20261027_ZH.md) 及 [详细协议](PROCESSING_AND_UNCERTAINTY.md)。下文原 benchmark 说明对应历史独立计时，不包含新增处理流程计时。

| 数据集 | 划分 | 图片/类别 | 模型与结果 |
|---|---|---|---|
| 传送带公开划分 | val | 234 / 4 | FP、Normal、MMSE六模型与六个MobileOne Hybrid，共12个工作点；examples/results/Main_12_Configurations.csv |
| NEU-DET-JF | val | 180 / 6 | 两种架构各Normal/MMSE，共4个工作点；examples/results/neu_corrected_val180.csv |

传送带类别ID0–3：block、crack、foreign、hole。NEU类别ID0–5：crazing、inclusion、patches、pitted_surface、rolled-in_scale、scratches。传送带test235不属于这些结果。

传送带12组预测严格重评通过。NEU使用固定六类程序和四个既有INT8模型完成全部720张次推理，成功率720/720；无类别越界、无缺失TXT、无128框截断。180张板端图片与Windows val逐字节一致，430个GT按类为71/112/83/42/58/64；模型与程序哈希已核对。回执及清单见provenance/neu_full180_20261020.json、neu_full180_manifest.json。

| NEU模型 | P | R | AP50 | AP50:95 |
|---|---:|---:|---:|---:|
| YOLO11n Normal | 0.71146 | 0.72440 | 0.70252 | 0.38384 |
| YOLO11n MMSE | 0.75217 | 0.72900 | 0.73333 | 0.39853 |
| MobileOne Normal | 0.71718 | 0.69739 | 0.70117 | 0.37609 |
| MobileOne MMSE | 0.73653 | 0.73773 | 0.74588 | 0.39692 |

P/R按类最大F1点取值后宏平均，不能理解为固定conf0.25。AP和差值都由未舍入数据计算，显示值保留5位小数。Hybrid显示标签与原文件编号的映射见configs/paper_hybrid_label_map.csv。

性能表示独立benchmark测得的纯rknn_run，不包括前后处理及通信。最新NEU准确率复测没有重测FPS；CSV的时间差来源列明确区分这两类测量。保留的传送带benchmark日志是真实可核查样例。FPS的统计应明确打印精度与时延反算方式，避免把舍入差异解释为性能变化。

没有训练、重新导出或重新构建RKNN/MMSE来生成本次NEU结果。发布结果不混入其他数据集、其他架构或另一划分。原始预测及模型不随代码分发。
