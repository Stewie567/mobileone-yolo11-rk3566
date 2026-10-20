# Upstream dependencies and environment identities

The project acknowledges the three Rockchip repositories below. They cover different stages of the deployment chain; citing one does not identify the complete environment. This page records verified source identities without claiming an unknown archive revision or labelling every existing artifact as newly exported.

## 1. RKNN-Toolkit2 2.3.2: conversion and analysis

- Repository: [airockchip/rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2).
- Referenced distribution: [official v2.3.2 tag](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2).
- Verified tag commit: [`42aa1d426c0a9e0869b6374edba009f7208a1926`](https://github.com/airockchip/rknn-toolkit2/commit/42aa1d426c0a9e0869b6374edba009f7208a1926).
- Local Toolkit2 package metadata was checked as **2.3.2** in the Linux x86_64 WSL environment. Python 3.11.15, ONNX 1.18.0 and NumPy 1.26.4 were inspected alongside it.
- Used for ONNX loading, FP and INT8 building, Normal/MMSE calibration, hybrid step1/step2, accuracy analysis and optional performance analysis.

The official tag is a source/distribution reference. The installed wheel's exact hash is not recorded, so the tag must not be presented as proof of a byte-identical installed wheel. Use a compatible vendor wheel and retain the package/version record for each conversion run. Do not install the x86_64 Toolkit2 wheel into the aarch64 board environment.

## 2. RKNN Model Zoo: board inference and utilities

- Repository: [airockchip/rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo).
- Relevant example: [examples/yolo11](https://github.com/airockchip/rknn_model_zoo/tree/main/examples/yolo11). This is a navigation link to upstream main, not a pinned revision of the inspected archive.
- The deployment uses the nine-output YOLO11 decoding contract, original-image conversion/letterbox utilities, file helpers and external CMake/SDK dependencies from a compatible Model Zoo tree.
- This repository supplies adapted board sources and an explicit `ZOO_ROOT`; it does not redistribute the full SDK tree. Sources and modifications are mapped in [the Chinese code map](CODE_MAP_ZH.md) and `provenance/file_origins.json`.

The local Model Zoo tree was an archive without a verified Git revision. A fresh main-branch checkout must therefore be checked for compatibility rather than claimed to reproduce the archive exactly. Native/cross build commands are in [BOARD_BUILD.md](BOARD_BUILD.md).

Toolkit2, Runtime and the kernel driver are distinct components. The board Runtime used for the current NEU validation is identified by SHA-256 `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`. The full validation did not separately query Runtime/driver version strings; the Toolkit2 package version is not substituted for those queries. Vendor API/runtime and other third-party dependencies retain their own license terms.

## 3. Rockchip Ultralytics YOLO11: checkpoint-to-ONNX export

- Repository: [airockchip/ultralytics_yolo11](https://github.com/airockchip/ultralytics_yolo11).
- Export path: `ultralytics/engine/exporter.py`, `export_rknn` / `model.export(format="rknn")`.
- The local deployment checkout is called `rknn_ultralytics_yolo11-main`. **`yolo11_rknn` is its Conda environment name**, not a repository name or an exporter API.
- Inspected environment: Python 3.10.20, Torch 2.13.0+cpu, ONNX 1.22.0 and adapted Ultralytics 8.3.9. These describe the inspected environment; they are not inferred original export versions for every reused model artifact.
- Inspected exporter SHA-256: `de94702acf9856dadfaa969827a22c9c9728b93b0ff86ee654b9c89383639f23`.
- The local `RKOPT_README.md` declares upstream Ultralytics base commit [`50497218c25682458ea35b02dcc5d8a364f34591`](https://github.com/ultralytics/ultralytics/commit/50497218c25682458ea35b02dcc5d8a364f34591). This is a declared base, not a verified commit for the complete modified Rockchip checkout. Local file fingerprints are recorded in `provenance/upstream_components.json`.

The training checkout/environment is separate. It provides the trained checkpoints and custom model definitions; the deployment exporter loads compatible definitions and performs the Rockchip-specific nine-output export. The included MobileOne compatibility snapshot does not replace the full external exporter project. Verify `ultralytics.__file__` resolves inside the intended deployment checkout before export.

Use the wrapper in `export/export_official_rknn.py`. Do not substitute a generic `format="onnx"` export. Requested opset 12 is not proof of the saved graph's opset: inspected source ONNX artifacts use opset 18. Read the graph's actual opset and preserve every referenced external tensor file. Existing artifacts keep their recorded export-route label; this documentation update does not re-export or relabel them.

## Recording a reproduction environment

For a new run, keep the actual checkout commits or source hashes, interpreter/import path, Torch/ONNX versions, saved opset and external tensor identities, Toolkit2 package version/wheel hash, Runtime/driver version and library hash, compiler/decoder settings, dataset split and class order. Record measured timing separately from batch accuracy. [Machine-readable dependency references](../provenance/dependency_sources.json) summarize the verified references above; [installation instructions](REPRODUCIBILITY.md) describe the separate environments.

These acknowledgements do not change the project license or upstream component terms. See [NOTICE](../NOTICE.md) and [licensing](LICENSES.md).
