# 中文代码位置清单与调用关系

发布代码来自独立整理目录，现有实验文件保留在本地。逐文件原始来源、哈希和修改说明见provenance/file_origins.json。

| 环节 | 发布文件 | 调用关系与来源 |
|---|---|---|
| Windows导出 | export/export_official_rknn.py、onnx_contract.py | 指定部署工程的ultralytics.engine.exporter.export_rknn；先核对解释器与ultralytics.__file__，再导出九输出ONNX并检查实际opset/外部张量。兼容包装来自已核查的项目导出工具，不运行训练。 |
| 自定义模块 | export/compat/MobileOne.py | 用户指定训练树MobileOne.py兼容快照；基础块来源Apple MobileOne，stage封装有适配。与部署工程对应类匹配，许可证见NOTICE。 |
| 校准 | data/prepare_conveyor_calibration.py、prepare_neu_calibration.py、stage_calibration.py | conveyor_2300_4_deployment的prepare_dataset_and_calibration.py及NEU抽样代码参数化；train抽样500/seed42 → 清单/哈希 → WSL相对路径数据包。 |
| FP/INT8 | build/build_fp_variant.py、build_int8_variant.py | conveyor同名构建工具 → RKNN.config/load_onnx/build/export；Normal/MMSE只变algorithm，输入与清单固定。 |
| Hybrid | build/build_hybrid_family.py | build_mobileone_hybrid_family.py → 独立step1 → 检查边界 → custom_quantize_layers FP16 → 各step2；边界与图绑定。 |
| 诊断样本 | data/prepare_accuracy_samples.py | conveyor分层取样，源组代表、稀有类配额；不是多数框类别分组。 |
| 多图误差 | analysis/multiimage_accuracy_analysis_controlled.py | conveyor同名受控脚本 → accuracy_analysis → 按图层聚合；paired/compare为可选工具，不能当作已报告MMSE逐层结果。 |
| 板端 | board/src/、board/CMakeLists.txt | 从板端恢复batch/benchmark/decoder和依赖头；外接Model Zoo SDK/utils，显式NUM_CLASSES=4或6。 |
| 执行 | board/run_locked.sh、benchmark_rounds.sh、run_batch.sh | 锁频与纯run计时；另行读取原图、letterbox、九输出DFL/NMS、写归一化TXT。推理和性能分开记账。 |
| 评价 | evaluation/evaluate.py → eval_rknn_map.py | 原共用评价器保持指标数学，外层增加split/count/class/坐标/文件身份门禁；v2单独修正空预测类别边界情况。 |
| 算子 | board/src/rknn_operator_profile.cpp、analysis/operator_profile_rknn.py | RKNN_QUERY_PERF_DETAIL或Toolkit性能分析；属于可选分析，不能代替纯run性能。 |
| 可视化 | analysis/plot_calibration_differences.py | 当前有效CSV → 未舍入差值 → PNG/SVG/PDF，输出新目录。 |

公开划分的WSL FP/INT8/controlled脚本与Windows对应代码一致。Hybrid副本在output-prefix参数上有差别，但边界列表与SDK调用一致；发布版保留共同逻辑并显式传参。文件来源以哈希和实际内容核对，未按修改日期猜选。

主链：.pt → 指定Windows部署exporter → ONNX完整包 → WSL构建 → SCP → 板端独立程序 → 下载预测 → Windows严格评价。训练工程只提供模型结构和兼容参考，不能替代部署导出工程。

| 原文件ID | 前缀末节点 | 显示标签 |
|---|---|---|
| hybrid1 | conv2d | Hybrid-1 |
| hybrid6 | silu | Hybrid-2 |
| hybrid5 | relu | Hybrid-3 |
| hybrid4 | relu_1 | Hybrid-4 |
| hybrid3 | relu_2 | Hybrid-5 |
| hybrid2 | relu_3 | Hybrid-6 |

## 2026-10-27 新增入口

- `board/src/pipeline_timing.cc`、`board/src/rknpu2/yolo11_profiled.cc`：实际补实验使用的处理阶段计时源码。
- `board/prepare_quiet_utils.py`：从外部 Model Zoo 生成仅去除已核对信息打印的 utility 副本，不打包 SDK。
- `board/prepare_processing_manifest.py`、`board/run_processing.py`：按论文编号校验模型、生成本地清单并运行 smoke/formal；退出时恢复 governor。
- `analysis/bootstrap_ap.py`：五模型、三对比较的条件配对 AP 重抽样。
- `analysis/summarize_processing.py`、`analysis/plot_hybrid_processing.py`：从公开逐图计时复算汇总、从论文编号表生成图。
- `configs/hybrid_registry.json`、`configs/boundaries_paper.json`：统一编号和模型指纹。历史来源记录中的旧编号须结合映射读取。

完整命令与验证边界见 [新增实验说明](PROCESSING_AND_UNCERTAINTY.md)。
