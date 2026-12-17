# Components and provenance

The [project notice](../NOTICE.md) describes the scope of the [root license](../LICENSE). The files below identify the external components used to reconstruct the study. Only the MobileOne compatibility module and notices are included from the upstream sources. Install or obtain the remaining packages separately.

| Component | Version or source | Use |
|---|---|---|
| Ultralytics | [8.4.50](https://github.com/ultralytics/ultralytics/tree/7b3de51c2178d9e509b5431c0794ad20fab27a69), AGPL-3.0 | Model parser, training, EMA and CPU reference |
| Rockchip export adapter | [ultralytics_yolo11](https://github.com/airockchip/ultralytics_yolo11/tree/0692e9297670acf4cc6d0cec773d7a9493cb8a5f), 8.3.9, AGPL-3.0 | Rockchip export path with regression, classification and score-sum outputs |
| MobileOne | [Apple implementation](https://github.com/apple/ml-mobileone/tree/3cebdf04a1524c447ab5e44a5235524f8da46f8d) | Blocks, adapted stage construction and branch folding |
| RKNN-Toolkit2 | [2.3.2](https://github.com/airockchip/rknn-toolkit2/tree/42aa1d426c0a9e0869b6374edba009f7208a1926), [Rockchip terms](https://github.com/airockchip/rknn-toolkit2/blob/42aa1d426c0a9e0869b6374edba009f7208a1926/LICENSE) | Compiler, simulator and RKNN API |
| RKNN Model Zoo | [YOLO11 example](https://github.com/airockchip/rknn_model_zoo/tree/837db8e992815ff8647eadb709f07067f4bc3a71/examples/yolo11), Apache-2.0 | Decoder conventions and external SDK directory layout |
| COCO API | [pycocotools 2.0.10](https://pypi.org/project/pycocotools/2.0.10/), BSD terms | Independent bounding-box metric |
| OpenCV | [4.6.0](https://github.com/opencv/opencv/tree/4.6.0), Apache-2.0 | Board image handling |

The training and export installations used for measurement were local variants. Their complete source trees are external. The [adapter](../src/setup_packages.py) verifies fresh archives and makes narrowly scoped changes in an isolated directory. It registers the same MobileOne stage, allows branch folding and preserves the upstream detection head. The export wrapper sets ONNX opset 18 in the call to the underlying exporter. The computational syntax of the two block classes matches the cited Apple implementation after removal of docstrings. The full-stage wrapper is project specific.

A CPU comparison using two calibration images per dataset checked initialization, loss, gradients and predictions for each model. A separate export check using pilot checkpoints compared external parameters and the ONNX graph after removing documentation and provenance metadata. These checks concern the exercised computation. They do not guarantee bitwise repeatability of independent training or equivalence of unused features of the two software trees.

The optional standalone operator and tensor probes are retained for engineering use. The published measurements use the benchmark in [board/src](../board/src). Profiling runs and compiler cost estimates do not enter its measured timings.
