# Components and provenance

The [project notice](../NOTICE.md) describes the scope of the [root license](../LICENSE). The files below identify the external components used to reconstruct the study. The notices are reproduced from the parent project. Obtain external packages separately. The offline analysis uses only Python and NumPy.

| Component | Version or source | Use |
|---|---|---|
| Ultralytics | [8.4.50](https://github.com/ultralytics/ultralytics/tree/7b3de51c2178d9e509b5431c0794ad20fab27a69), AGPL-3.0 | Model parser, training, EMA and CPU reference |
| Rockchip export adapter | [ultralytics_yolo11](https://github.com/airockchip/ultralytics_yolo11/tree/0692e9297670acf4cc6d0cec773d7a9493cb8a5f), 8.3.9, AGPL-3.0 | Rockchip export path with regression, classification and score-sum outputs |
| MobileOne | [Apple implementation](https://github.com/apple/ml-mobileone/tree/3cebdf04a1524c447ab5e44a5235524f8da46f8d) | Blocks, adapted stage construction and branch folding |
| RKNN-Toolkit2 | [2.3.2](https://github.com/airockchip/rknn-toolkit2/tree/42aa1d426c0a9e0869b6374edba009f7208a1926), [Rockchip terms](https://github.com/airockchip/rknn-toolkit2/blob/42aa1d426c0a9e0869b6374edba009f7208a1926/LICENSE) | Compiler, simulator and RKNN API |
| RKNN Model Zoo | [YOLO11 example](https://github.com/airockchip/rknn_model_zoo/tree/837db8e992815ff8647eadb709f07067f4bc3a71/examples/yolo11), Apache-2.0 | Decoder conventions and external SDK directory layout |
| COCO API | [pycocotools 2.0.10](https://pypi.org/project/pycocotools/2.0.10/), BSD terms | Independent bounding-box metric |
| OpenCV | [4.6.0](https://github.com/opencv/opencv/tree/4.6.0), Apache-2.0 | Board image handling |
