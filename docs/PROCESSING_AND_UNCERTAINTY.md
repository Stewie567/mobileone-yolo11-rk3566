# Processing measurements and conditional AP uncertainty

Release: 2026-10-27. All new analyses retain the original conveyor validation split and existing model artifacts. No training, ONNX export or RKNN model construction was repeated. NEU remains a separate six-class Normal/MMSE comparison; no NEU prefix scan or processing-time experiment is implied.

## Identities and result files

Use [Main_12_Configurations.csv](../examples/results/Main_12_Configurations.csv) for paper-numbered historical accuracy and independent run-only timing. Use [Processing_9_Configurations.csv](../examples/results/Processing_9_Configurations.csv) for new processing results: three INT8 configurations from the initial batch plus six prefixes from the completion batch. The initial batch also measured Hybrid-6 as a bridge. Do not combine its two batches into a six-round estimate.

| Paper ID | Prefix endpoint | FP16 nodes | Legacy artifact ID |
|---|---|---:|---|
| Hybrid-1 | conv2d | 1 | hybrid1 |
| Hybrid-2 | silu | 2 | hybrid6 |
| Hybrid-3 | relu | 4 | hybrid5 |
| Hybrid-4 | relu_1 | 6 | hybrid4 |
| Hybrid-5 | relu_2 | 8 | hybrid3 |
| Hybrid-6 | relu_3 | 10 | hybrid2 |

Each experiment retains a continuous FP16 prefix of one specific graph; this is not global mixed-precision optimization. [Registry](../configs/hybrid_registry.json), [boundaries](../configs/boundaries_paper.json) and [legacy mapping](../provenance/hybrid_legacy_mapping.json) define identities independently of filenames. The old compatibility CSV's `stem` is a legacy identifier; its `model` field now follows paper numbering. Numeric measurements were not changed by relabeling.

## Processing protocol

LubanCat-1/RK3566, Runtime 2.3.2, driver 0.9.8. CPU/NPU/DDR frequencies are 1.8 GHz/900 MHz/1.056 GHz under performance governors; original governors are restored after runs. Every model/round uses 20 excluded warmups followed by all 234 images in lexical order. There are three formal rounds with varied model order. The initial batch contains 2,808 formal and 936 smoke predictions; the six-prefix batch contains 4,212 formal and 1,404 smoke predictions. All match their historical prediction texts after line-ending normalization. Six Hybrid AP results also match historical full-precision stored metrics.

Timing starts with RGB images already decoded into memory and ends after detections and intermediate resource cleanup. Stages are preprocessing, `rknn_inputs_set`, `rknn_run`, `rknn_outputs_get`, postprocessing and cleanup. An outer steady clock measures total processing time directly. This excludes camera acquisition, input file reading/decoding, model initialization, prediction/log writes and display. Context flags are zero; output retrieval completes before postprocessing. Inputs are passed as UINT8 NHWC with `pass_through=0`. Confidence 0.001, class-wise NMS 0.45 and maximum 128 detections match AP evaluation, not a tuned field operating threshold. Preloading all inputs consumes about 274 MiB; this is not a peak-memory measurement.

Mean ± SD is the mean and sample SD of **three round means**. P50/P95 pool all 702 formal per-image observations per configuration within one batch. Processing throughput is `1000 / pooled_mean_ms`; it is not the arithmetic mean of per-image FPS. Timing SD is not AP uncertainty and P95 is not a hard deadline.

| Configuration | Processing mean ± round SD (ms) | P95 (ms) |
|---|---:|---:|
| MobileOne-Normal | 36.255 ± 0.220 | 39.238 |
| MobileOne-MMSE | 36.130 ± 0.174 | 38.917 |
| YOLO11n-MMSE | 47.051 ± 0.020 | 49.883 |
| Hybrid-1 | 82.317 ± 0.358 | 85.355 |
| Hybrid-2 | 85.062 ± 0.130 | 88.095 |
| Hybrid-3 | 84.344 ± 0.044 | 87.218 |
| Hybrid-4 | 85.408 ± 0.107 | 88.352 |
| Hybrid-5 | 85.056 ± 0.154 | 87.837 |
| Hybrid-6 | 85.728 ± 0.112 | 88.636 |

All six prefixes report FP16 model inputs and about 43.03–43.08 ms in input setting, whereas the measured INT8 cases use about 0.61 ms. The association does not isolate conversion, synchronization or driver mechanisms. The initial Hybrid-6 mean was 85.558 ms; the repeat is +0.170 ms (+0.199%). This bridge does not prove statistical equivalence between batches. AP across deeper prefixes is non-monotonic and differs between AP50 and AP50:95. No unmeasured mechanism or universal architecture law is inferred.

Raw timing tables: [initial batch](../examples/results/processing_initial_per_image_timings.csv), [six-prefix batch](../examples/results/processing_hybrids_per_image_timings.csv). Per-round summaries are adjacent files. [Experiment receipt](../provenance/processing_experiments_20261027.json) records source/binary/runtime identities and batch scope. The original per-prediction outputs and SDK/model binaries remain outside this public source-and-results release.

## Conditional paired AP bootstrap

Five fixed models are compared in three preselected pairs. Resampling uses 213 source-proxy groups defined by each image stem before `.rf.` (2,000 replicates; seed 20261026), with image resampling as sensitivity analysis (2,000; seed 20261027). Every replicate shares sampled units across models, keeps duplicate images as separate copies and recomputes full AP. Stable confidence ordering and historical-v1 matching/integration are preserved. Cached calculations match the reference evaluator on all five full datasets and two duplicate-containing samples per model (absolute tolerance 1e-12).

| Difference | AP50 point / group 95% interval | AP50:95 point / group 95% interval |
|---|---|---|
| YOLO11n MMSE − Normal | 0.00692 / [−0.02331, 0.03277] | 0.00121 / [−0.01054, 0.01231] |
| MobileOne MMSE − Normal | 0.10088 / [0.05923, 0.14045] | 0.06358 / [0.04264, 0.08202] |
| Hybrid-6 − MobileOne-MMSE | 0.00370 / [−0.02589, 0.02920] | 0.00376 / [−0.00730, 0.01672] |

Differences use unrounded metrics before display rounding. Image resampling gives the same zero-crossing pattern. These are pointwise percentile intervals without multiplicity correction, conditional on fixed weights, the current evaluation sample and the proxy grouping. They do not cover training randomness, model-selection uncertainty or cross-hardware generalization. The original split is retained; related-source overlap and duplicate-image concerns are not repaired by bootstrap, and grouping filenames is not proof of independent sources. An interval crossing zero does not establish equivalence. No adjacent-prefix AP intervals were measured. MMSE and MobileOne reparameterization remain existing methods.

The [group-level replicate differences](../examples/results/bootstrap_source_group_paired_differences.csv) and [image-level replicate differences](../examples/results/bootstrap_image_paired_differences.csv) allow interval endpoints to be checked without distributing detection predictions. [Release validation](../provenance/release_validation_20261027.json) includes the native build and 234-image Hybrid-1 regression check. That packaging check did not change governors or supply new paper timing results.

## Reproduce analysis from public timing tables

```bash
python analysis/summarize_processing.py --input examples/results/processing_hybrids_per_image_timings.csv --output runs/hybrid-summary.json
python analysis/plot_hybrid_processing.py --output-dir runs/hybrid-figures
```

Use NumPy 2.3.5 for the recorded bootstrap and a compatible Matplotlib for plotting. The bootstrap needs separately available original images, labels and five prediction directories. Copy/edit [the prediction map example](../configs/bootstrap_predictions.example.json) into an ignored local location; relative paths resolve against that JSON file. Preserve the historical metric version.

```bash
python analysis/bootstrap_ap.py --dataset-root "$DATASET" --predictions "$PREDICTION_MAP" --output-dir runs/ap-check --verify-only
python analysis/bootstrap_ap.py --dataset-root "$DATASET" --predictions "$PREDICTION_MAP" --output-dir runs/ap-bootstrap
```

The CLI deliberately requires 234 images, 213 proxy groups and reproduction of the five published point metrics. It is a reproduction utility for this fixed experiment, not a generic dataset evaluator. Generated manifests contain local paths and belong in ignored output directories.

## Build and rerun the measured conveyor path

Use the external compatible Model Zoo, RGA, turbojpeg and Runtime; see [board dependencies](BOARD_BUILD.md). The optional target generates a quiet utility copy in the build directory and removes only four inspected informational print calls. It rejects an unexpected external utility source. Ordinary batch targets retain their original utilities. The measured run used `DISABLE_RGA=OFF`, `DISABLE_LIBJPEG=OFF`, Release, four classes and default thresholds.

```bash
cmake -S board -B runs/build-processing -DZOO_ROOT="$ZOO_ROOT" -DNUM_CLASSES=4 -DBUILD_PIPELINE_TIMING=ON -DCMAKE_BUILD_TYPE=Release -DDISABLE_RGA=OFF -DDISABLE_LIBJPEG=OFF
cmake --build runs/build-processing --target pipeline_timing --parallel 2
python3 board/prepare_processing_manifest.py --model-root "$MODELS" --images "$IMAGES_VAL" --historical-root "$HISTORICAL_PREDICTIONS" --output runs/processing-inputs.json
sudo env LD_LIBRARY_PATH="$RUNTIME_LIB_DIR" python3 board/run_processing.py smoke --manifest runs/processing-inputs.json --output-dir runs/processing-repeat --binary runs/build-processing/pipeline_timing
sudo env LD_LIBRARY_PATH="$RUNTIME_LIB_DIR" python3 board/run_processing.py formal --manifest runs/processing-inputs.json --output-dir runs/processing-repeat --binary runs/build-processing/pipeline_timing
```

`MODELS` contains canonical `MobileOne_Hybrid-N.rknn` files; historical prediction subdirectories are `Hybrid-N`. The manifest utility checks registry hashes before execution. Smoke and formal use fresh subdirectories; formal rejects changes to the manifest or binary since smoke. Every run's predictions are compared with the supplied historical reference. Governors are restored in `finally`. Do not run concurrent workloads or disable Python assertions with `-O`. Runtime library selection remains the caller's responsibility; record the loaded library and compare the receipt when reproducing published measurements.

The published C++ timing and decoder texts match the measured sources. Public wrappers/CMake integration are parameterized release adaptations. Rebuilding code is separate from rerunning benchmarks and does not imply new AP or timing observations. This release provides no camera-to-output, energy, peak-memory, field-video or deadline-validation results.
