# MobileOne-YOLO11 deployment on RK3566

**Input handling and queue policy shape latency and frame coverage for YOLO11 on RK3566**

How many incoming images yield a timely detection when the accelerator takes about 38 ms per image? This repository provides the deployment code, measurements and plotting scripts for the study. The experiments used one RK3566 board and predecoded images with controlled arrival times.

[Figure and table guide](docs/PAPER.md) · [中文结果与复现指南](docs/RESULTS_ZH.md) · [Per-frame records](realtime/records/) · [Editable figures](examples/figures/paper/) · [Board setup](docs/BOARD_BUILD.md)

## What changed when the detector stayed fixed?

For the same compiled Hybrid-6 detector, normalizing pixel values with a lookup table and writing them into bound memory reduced mean processing time by **44.41%**. The accelerator call remained close to 38 ms. Both paths produced identical prediction text on all 234 validation images.

| Hybrid-6 input | NPU call (ms) | Processing time (ms) | Finished during the 20 images/s FIFO windows |
| --- | ---: | ---: | ---: |
| Default UINT8 | 38.015 | 85.520 ± 0.538 | 418 / 720 |
| Bound FP16 with lookup table | 38.004 | 47.543 ± 0.096 | 720 / 720 |

Processing runs started with decoded RGB images and ended after detection and cleanup. Processing times are means ± sample standard deviations across three rounds of 234 images. The last column sums the completions within three separate 12 s arrival windows. [Input measurements](realtime/results/input_summary.csv) · [Replay runs](realtime/results/stream_rounds.csv)

![Figure 3. Stage times for six ways of supplying the same compiled Hybrid-6 detector.](examples/figures/paper/Figure_3.svg)

## How many arrivals received a result within 100 ms?

With bound input at 30 images/s, the two policies delivered about 21 results per second during the arrival windows. Their response times and coverage differed.

| Queue policy | Results/s during arrivals | Response P95 (ms) | Within 100 ms of arrival | Replaced before processing |
| --- | ---: | ---: | ---: | ---: |
| First in, first out (FIFO) | 20.97 | 4,924.46 | 12 / 1,080 (1.11%) | 0 |
| Latest waiting frame | 21.00 | 79.74 | 759 / 1,080 (70.28%) | 321 (29.72%) |

The results combine three 12 s runs per policy. Response P95 is the mean of the run-specific 95th percentiles for completed frames, including those processed while the queue drained. Timely coverage counts every arrival in the denominator. The [60 s replays](examples/figures/paper/Figure_S1.svg) used the latest-frame policy and are reported separately.

[Queue measurements](realtime/results/stream_summary.csv) · [Replay protocol and source](realtime/README.md) · [中文实验记录](docs/REALTIME_EXPERIMENT_REPORT_ZH.md)

## Check the records and reproduce the figures

From the repository root, run the first command with the Python standard library. In a separate plotting environment, use the next two commands to render all six figures from the included records.

```bash
python tools/check_paper.py
python -m pip install -r environments/paper-figures.txt
python analysis/plot_paper.py --formats svg --out runs/paper
```

[Figure inputs and table definitions](docs/PAPER.md) cover all four main figures, two supplementary figures, four main tables and seven supplementary tables. The [experimental scope](configs/paper_scope.json) distinguishes the retained conveyor validation set (234 images) and the separate NEU-DET calibration comparison (180 validation images). [Reproduction guide](docs/REPRODUCIBILITY.md) covers the model and hardware dependencies for new deployments.

Project-authored code is licensed under **AGPL-3.0-only**. Rockchip and Apple-derived components retain their own terms. See [NOTICE](NOTICE.md) and [licenses](docs/LICENSES.md).

## Upstream projects and acknowledgements

This workflow builds on Rockchip's conversion, inference and model-export projects:

| Dependency | Version / source identity | Role in this project |
|---|---|---|
| [RKNN-Toolkit2](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2) | **2.3.2**, official tag `v2.3.2` | WSL ONNX-to-RKNN conversion, Normal/MMSE calibration, hybrid quantization and accuracy analysis. |
| [RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo) | Inspected local source archive; exact upstream revision unavailable | YOLO11 nine-output decoder, image/file utilities, board CMake dependencies and access to the compatible RKNN Runtime. Adapted source is identified in the code map and license notices. |
| [Rockchip Ultralytics YOLO11](https://github.com/airockchip/ultralytics_yolo11) | Inspected local adapted exporter; source hashes recorded | Windows checkpoint-to-ONNX export through `ultralytics/engine/exporter.py`, `export_rknn` / `format="rknn"`, with custom MobileOne compatibility. |

`yolo11_rknn` is the local **Conda environment name**, not another upstream repository. The inspected deployment checkout is named `rknn_ultralytics_yolo11-main`; the separate training checkout/environment supplies model definitions and checkpoints. The Toolkit2 version does not by itself identify the Model Zoo revision, board Runtime/driver version or export-fork revision. See [dependency identities and environment boundaries](docs/UPSTREAM_DEPENDENCIES.md) for the verified Toolkit2 tag, exporter fingerprint and reproduction limits.

## Accuracy and earlier processing measurements

- [Conveyor public val234, paper numbering](examples/results/Main_12_Configurations.csv): 12 FP/Normal/MMSE/Hybrid configurations with historical independent `rknn_run` timing.
- [Nine configurations with processing measurements](examples/results/Processing_9_Configurations.csv) and [all six Hybrid prefixes](examples/results/Hybrid_1_to_6.csv): three rounds of 234 images each; separate batch identities retained.
- [Paired AP intervals](examples/results/paired_AP_intervals.csv): fixed weights, 2,000 source-proxy-group and 2,000 image resamples; [protocol and limitations](docs/PROCESSING_AND_UNCERTAINTY.md).
- [NEU val180](examples/results/neu_corrected_val180.csv): four fixed INT8 models, full board inference and strict evaluation passed on 2026-10-20.
- [Paired calibration differences](examples/results/calibration_differences_corrected.csv): differences computed before rounding; timing columns identify their separate benchmark origin.
- [Chinese result/protocol guide](docs/RESULTS_ZH.md), [dataset scope](configs/paper_scope.json), and [model/artifact hashes](provenance/artifact_hashes.json).

Historical accelerator benchmarks time `rknn_run` with input already set. The default-input processing batches include preprocessing through cleanup. The later six-path input comparison and queue replays have separate run identifiers. FP denotes the unquantized conversion setting.

For the earlier measurements see the [2026-10-27 results and reproduction guide](docs/PROCESSING_AND_UNCERTAINTY.md) or [中文更新说明](docs/UPDATE_20261027_ZH.md). The earlier [compatibility CSV](examples/results/conveyor_public_val.csv) retains legacy artifact stems; its Hybrid display labels now use paper numbering. Original IDs are provenance only: **paper H1–H6 correspond to legacy hybrid1, hybrid6, hybrid5, hybrid4, hybrid3, hybrid2**.

![Hybrid stage costs](examples/figures/Hybrid_Processing_Breakdown.svg)

![Observed boundary results](examples/figures/Hybrid_Boundary_Observations.svg)

## Repository layout

```text
export/        required Rockchip export wrapper, compatibility and ONNX checks
data/          calibration and diagnostic sampling, staging
build/         FP, paired Normal/MMSE, continuous-prefix Hybrid compilation
board/         C++ source, external-SDK CMake, batch and benchmark runners
evaluation/    strict prediction gates and versioned metric implementations
analysis/      node diagnostics, benchmark/operator analysis and plotting
configs/       local examples, class orders and model-specific boundaries
environments/  separate dependency records
examples/      validated tables, paper figures and selected logs
realtime/      input and replay results, per-frame records and protocols
provenance/    hashes, licenses and current validation receipts
docs/          Chinese code map and reproduction/dependency instructions
```

## Workflow and environments

```text
trained .pt -> Windows export_rknn -> nine-output ONNX (+ external tensors)
            -> WSL Toolkit2 -> FP / Normal INT8 / MMSE INT8 / Hybrid RKNN
            -> SCP -> RK3566 -> pure rknn_run benchmark / batch predictions
            -> Windows strict evaluation -> P / R / AP50 / AP50:95
            -> optional multi-image node diagnostics / operator profiling
```

| Stage | Inspected environment |
|---|---|
| Windows export | Python 3.10.20; torch 2.13.0+cpu; ONNX 1.22.0; Rockchip-adapted Ultralytics 8.3.9 |
| WSL conversion | Python 3.11.15; RKNN Toolkit2 2.3.2; ONNX 1.18.0; NumPy 1.26.4 |
| Hardware | LubanCat 1 / RK3566 / aarch64 / Debian 12 / kernel 6.1.99-rk356x |
| Accuracy validation | Original metric implementation; NumPy 2.1.1 used for the current validation |

[Environment installation](docs/REPRODUCIBILITY.md) and [external dependencies/artifacts](docs/MISSING_ITEMS_ZH.md) describe the reproduction limits. This is a source-and-results release: datasets, trained weights, ONNX/external weights, RKNN, SDK binaries and bulk predictions are not provided. Their identities are recorded where available; obtain compatible artifacts separately. No automatic download or end-to-end scheduler is implied.

## Export on Windows

Copy `configs/local.example.ps1` to ignored `configs/local.ps1` and set the deployment exporter interpreter/project. Training and deployment export projects are separate. The designated deployment interpreter is the `yolo11_rknn` environment; do not substitute the `yolov11` training environment.

```powershell
. ./configs/local.ps1
& $ExportPython export/export_official_rknn.py --project $ExportProject `
  --expected-python $ExportPython --check-only
& $ExportPython export/export_official_rknn.py --project $ExportProject `
  --expected-python $ExportPython --weights $Weights `
  --output-dir artifacts/export/run01 --classes 4 --imgsz 640
```

The wrapper verifies `ultralytics.__file__`, exporter SHA, Torch version and interpreter; it calls `model.export(format="rknn")`. Do not use a generic `format="onnx"` export. Record actual graph opsets: requested opset 12 does not establish the saved graph's opset; inspected source artifacts use 18. Preserve every external tensor file named by ONNX together with its `.onnx` file.

The output order is `[box, class probability, class-probability sum]` at strides 8/16/32. At 640 pixels the channels are `64,C,1` for each branch; C=4 for conveyor, C=6 for NEU.

## Calibration and conversion

```powershell
& $ExportPython data/prepare_conveyor_calibration.py --dataset-root $DatasetRoot `
  --output runs/calibration --num-classes 4 --size 500 --seed 42
& $ExportPython data/stage_calibration.py `
  --input runs/calibration/calibration_500_seed42_windows.txt `
  --output artifacts/calibration
```

Calibration comes from training only. Copy the staged list/images and the complete ONNX bundle to fresh WSL directories. For NEU use `data/prepare_neu_calibration.py --help` and its separate dataset root.

```bash
PY=/path/to/tk2.3.2/bin/python
"$PY" build/build_fp_variant.py --onnx "$ONNX" --output "$WORK/model_fp.rknn"
"$PY" build/build_int8_variant.py --onnx "$ONNX" --dataset "$CAL_LIST"   --algorithm normal --output "$WORK/model_normal.rknn"
"$PY" build/build_int8_variant.py --onnx "$ONNX" --dataset "$CAL_LIST"   --algorithm mmse --output "$WORK/model_mmse.rknn"
"$PY" build/build_hybrid_family.py --help
```

Hybrid compilation uses fresh step1 outputs and the six [paper-numbered boundaries](configs/boundaries_paper.json) by default. New outputs are `MobileOne_Hybrid-1.rknn` through `MobileOne_Hybrid-6.rknn`, in increasing prefix depth. The [registry](configs/hybrid_registry.json) identifies measured artifacts; [legacy mapping](provenance/hybrid_legacy_mapping.json) retains their original IDs. Rebuilding does not imply byte-identical weights or reproduction of measured AP. Do not apply these node names to another exported graph without checking it.

## Build and run on the board

Use an external compatible Model Zoo/SDK. [Full build/dependency guide](docs/BOARD_BUILD.md).

```bash
cmake -S board -B runs/build-conveyor -DZOO_ROOT="$ZOO_ROOT"   -DNUM_CLASSES=4 -DCMAKE_BUILD_TYPE=Release
cmake --build runs/build-conveyor --target yolo11_batch_eval_conveyor4 --parallel 2
# For NEU use a separate build, NUM_CLASSES=6, target yolo11_batch_eval_neu6.
bash board/run_batch.sh "$RUNTIME" "$BINARY" "$MODEL" "$IMAGES_VAL"   "$NEW_OUTPUT" 234 configs/conveyor_classes.txt 4
```

The batch executable checks the nine-output contract and compiled class count. Confidence=0.001, class-wise NMS=0.45, maximum 128 boxes. Predictions are `class confidence xc yc width height`, normalized to the original image. NEU runs use 180 images and `configs/neu_classes.txt` with six classes. Each run requires a fresh output directory. Transfer models/images/results using your configured SSH/SCP identity; no credentials or personal host addresses are stored here.

Benchmark separately with `board/run_locked.sh` and `board/benchmark_rounds.sh`. The measurement protocol is CPU 1800000 kHz, NPU 900000000 Hz, DDR 1056000000 Hz, 20 warmups and 200 timed calls, three rounds. Benchmark summaries retain their own measurement provenance; batch execution time is not FPS.

## Evaluate and inspect

```powershell
& $ExportPython evaluation/evaluate.py --dataset-root $DatasetRoot `
  --dataset-id conveyor_public_split --split val --expected-images 234 `
  --num-classes 4 --preds $Predictions --model-id $ModelId `
  --metric-protocol historical-v1 --export-route historical_unverified `
  --output $NewEvaluationDir
```

For NEU change the dataset root/ID, expected images to 180, and classes to 6. Record the actual artifact export route; existing artifacts are not relabelled as newly exported models. The strict gate rejects invalid class IDs, missing/extra images, nonfinite values and malformed coordinates before metric computation.

AP uses ranked matching, IoU 0.50:0.05:0.95 and 101-point interpolation/integration. P/R are macro averages of each class's best-F1 point at IoU0.5, not a single fixed confidence threshold. `historical-v1` preserves the validated metric definition. `empty-class-fixed-v2` fixes its no-prediction-class edge case; every GT class has predictions in all published result sets, so that isolated correction leaves the published metrics unchanged. Keep the selected metric version in every run receipt.

Optional diagnostics: `analysis/multiimage_accuracy_analysis_controlled.py`, paired analysis, and operator profiling. These may rebuild diagnostic models or run on hardware; execute intentionally. The paper's node diagnostics use the fixed 35-image conveyor sample. Utilities are not evidence of unreported experiments.

```bash
python -m pip install -r environments/plotting.txt
python analysis/plot_calibration_differences.py   --input examples/results/calibration_differences_corrected.csv   --output-dir runs/calibration-figure
python tools/check_release.py
```

The six-class batch target was compiled on the board and validated on all 180 images for each of the four NEU models. Both timing batches used natively compiled processing code. Separate checks covered the public CMake timing target (build) and the other adapted C++ targets (syntax). The build receipt for the original conveyor binary is unavailable. The [Chinese code map](docs/CODE_MAP_ZH.md) lists file origins and call relationships.
