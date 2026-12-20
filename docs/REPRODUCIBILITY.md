# Reproducing the measurements

This page describes the top-level reference implementation and measurements. For the two-partition conveyor study, see the [article guide](PAPER.md) and [study package](../studies/conveyor-deployment/README.md).

## Recompute from published records

A clean clone, Python 3.10 and the packages in [analysis.txt](../environments/analysis.txt) suffice for numerical reconstruction and plotting. No images, models or board connection are required for this step. Run from the repository root. Do not use Python's optimization flag, which disables assertions.

```sh
python tools/check_release.py --git --require-clean
python src/test_protocol.py
python src/rebuild_data.py
python src/recompute.py --check --out generated/tables
python analysis/figures.py --tables generated/tables --out generated/figures
python tools/check_paper.py --tables generated/tables
```

The release checker is intended for a clean checkout before generating local files. With no source arguments, `rebuild_data.py` checks the manifests, group membership, class counts, calibration lists and stored perceptual hashes. Reading the original image archives requires the separate data preparation environment. The table program starts from [records](../records) and validates the experimental matrix. It compares the regenerated table inventory, cells and hashes with [results](../results). A separate implementation checks greedy matching statistics, precision interpolation, timing quantiles, means, sample standard deviations and paired changes. The [measurement definitions](MEASURES.md) give units and denominators. Figure inputs are listed in the [source index](../analysis/figure_sources.csv).

## Rebuild in a separate private working copy

Separate the immutable audit copy from the working directory used to train models. The file extraction programs in a private copy write a fresh set of records. Do not push that working copy. Data access, the GPU training environment, the two framework archives, the Rockchip compiler and the physical board are external requirements.

In Bash, create an empty directory outside the checkout and extract the sources. This keeps measured records and output tables from an earlier run out of the new calculation. Use this private directory as the root for the remaining steps.

```sh
set -eo pipefail
mkdir ../rk3566-private
git archive HEAD -- src board configs data protocol export/compat analysis/figures.py environments LICENSE NOTICE.md provenance | tar -xf - -C ../rk3566-private
cd ../rk3566-private
```

1. Follow [Data](DATA.md) to reproduce the split and label files with `--materialize`. The preparation script writes verified data to the private copy only when requested.
2. Set up separate training and export environments from the [observed versions](../environments). Match the GPU driver to the installed Torch build. The converter runs separately under Linux. The environments describe the measurements and distinguish the two different PyTorch installations.
3. Obtain the [Ultralytics 8.4.50 wheel](https://pypi.org/project/ultralytics/8.4.50/#files) and [Rockchip source ZIP](https://codeload.github.com/airockchip/ultralytics_yolo11/zip/0692e9297670acf4cc6d0cec773d7a9493cb8a5f). Use the exact archives. The setup script checks both file digests and the compatibility source before preparing local code. It refuses to overwrite an existing adapter.

```sh
python src/setup_packages.py train /path/to/ultralytics-8.4.50-py3-none-any.whl
python src/setup_packages.py export /path/to/rockchip.zip
python src/test_protocol.py
```

For PA100, obtain the official [YOLO11n COCO weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) and place the file at `external/yolo11n.pt`. Verify SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` before loading. The transfer code checks this digest and records each assignment. A pilot uses only 32 training images per dataset and writes to a separate directory. Run these commands in the training environment without optional Albumentations transforms.

```sh
python src/record.py pilot @py src/train_queue.py --smoke
python src/record.py full @py src/train_queue.py
```

The queue trains one model at a time on GPU 0. Use the [conveyor settings](../protocol/PA_training.json) and [steel settings](../protocol/train.json) with their [input hashes](../protocol/frozen.json). The conveyor loader applies the training transforms even though the general prediction option `augment` is false. Validation and the NEU-DET training loader use LetterBox and Format. The validation comparison selected a training recipe. The reported weights are the epoch-100 EMAs. The runner verifies the endpoint against the epoch log, state identity and training CSV. After a genuine interruption check the identity, process and last checkpoint before using `--resume`. Keep pilots separate. Hardware, software and checkpoint resumption can affect numerical results.

The reference and export jobs used three Torch threads, three OpenMP and MKL threads, and two OpenBLAS threads. For byte comparisons set the environment variables `OMP_NUM_THREADS=3`, `MKL_NUM_THREADS=3` and `OPENBLAS_NUM_THREADS=2` before starting Python. Parallel reductions can change the final digits of error norms. A check with one OpenBLAS thread gave identical reference tensors but slightly different relative norms.

For each of `belt_M`, `belt_Y`, `neu_M` and `neu_Y`, run the reference steps in the training environment, then the export in the CPU export environment. The example shows one tag. Only load your own verified local checkpoints.

```sh
python src/export_fixed.py belt_M ref
python src/cpu_reference.py belt_M
```

```sh
python src/export_fixed.py belt_M export
```

The exporter checks three training samples, the actual opset, grid sizes, external parameters and all nine outputs. Repeat for the other three tags. In the Linux Toolkit2 environment, use an isolated workspace with adequate space for calibration images and layer diagnostics. The working tree and export files must be visible to that environment. Use sufficient memory and swap for MMSE and reserve host storage for the system paging file. Avoid concurrent training and memory-intensive MMSE conversion. The environment variable `RKNN_WORK` can select a fresh native Linux directory for intermediate compiler files. The program validates input identities before each build.

```sh
python src/convert.py belt_M_FP belt_M_Normal belt_M_H1 belt_M_H2 belt_M_H3 belt_M_H4 belt_M_H5 belt_M_H6 belt_M_MMSE --attempt a1
python src/convert.py belt_Y_FP belt_Y_Normal belt_Y_MMSE --attempt a1
python src/convert.py neu_M_Normal neu_M_MMSE --attempt a1
python src/convert.py neu_Y_Normal neu_Y_MMSE --attempt a1
```

Compile each hybrid from its own fresh first step. The converter checks the ordered prefix, convolution groups and graph predecessors. It replaces only the empty custom-precision field, preserving every calibrated value byte for byte. The compiler operator table and native tensor attributes are distinct evidence from the requested settings. Each Normal conveyor build also produces 35 simulator reports on the same validation images.

Follow [the native run instructions](BOARD_BUILD.md) and import every completed batch. Use the correct compiler version, board device and library versions. Run the following extraction steps in the private host copy after importing the records. File hashes and receipts must belong to that experiment. Include the training-image score probes, the layout diagnostic and the new RGB digests in the transfers. These steps require the training environment with pycocotools and access to the private detection outputs.

```sh
python src/collect_detections.py
python src/check_detections.py --raw
python src/collect_board.py
python src/lineage.py --collect --output generated/new_tables
python src/accuracy_tables.py --output generated/new_tables
python src/node_tables.py --collect --output generated/new_tables
python src/score_tables.py --collect --output generated/new_tables
python src/tie_tables.py --collect --output generated/new_tables
python src/overlap_audit.py --collect --output generated/new_tables
python src/check_pixels.py --materialized --device board/rgb_digests.csv
python src/recompute.py --out generated/new_tables
python analysis/figures.py --tables generated/new_tables --out generated/new_figures
```

Retain `board/rgb_digests.csv` with the raw observations. For a self-contained record set, copy it to `records/board/rgb_digests.csv` in this new workspace after the checks. Private logs and models remain outside the public distribution. Each formal treatment uses one training seed. Three timing runs on one board measure repeatability of that setup.
