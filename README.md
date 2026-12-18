# Input handling and queue policy shape latency and frame coverage for YOLO11 on RK3566

This repository contains the code and measurement records for a single-board experiment. We timed three intervals separately. The first starts with the input supplied in advance. The second starts with a decoded RGB image and ends with detections. The third starts when a frame joins a queue and includes time spent waiting.

The central comparison holds one compiled MobileOne-YOLO11 model, Hybrid-6, fixed. One route submits interleaved UINT8 pixels. The other uses a lookup table to write FP16 pixels into a bound buffer, then synchronizes the buffer. A second comparison varies the waiting rule between FIFO and keeping only the newest waiting frame. The streams replay the same list of predecoded images.

## Recompute the results

Use Python 3.10 in a fresh environment at the root of a clean clone. Keep the environment outside the repository.

```sh
python -m pip install -r environments/analysis.txt
python tools/check_release.py --git --require-clean
python src/test_protocol.py
python src/recompute.py --out generated/tables --check
python tools/check_paper.py --tables generated/tables
python analysis/figures.py --tables generated/tables --out generated/figures
```

These commands work from the distributed records without a board, model downloads or dataset access. The checks compare the table inventory, source hashes, cell values, numerical expressions and rounding. Figure regeneration uses Matplotlib and the installed fonts. See [Reproduction instructions](docs/REPRODUCIBILITY.md) for the reference environments and external dependencies.

## Measurements

With Hybrid-6, processing time per image fell from **84.13 ± 0.08 ms** with default input to **46.15 ± 0.06 ms** with bound input. The reduction was 45.14%. The NPU call inside that interval took 37.69 and 37.60 ms, respectively. Raw outputs and detection text matched for all 222 test images. Each timing is a mean over three runs. The error term is the sample standard deviation of the run means.

### Hybrid-6 under periodic arrivals

| Arrivals/s | Input | Waiting rule | Arrivals | Completed in window | Replaced | Within 100 ms | Response P95 (ms) |
|---:|---|---|---:|---:|---:|---:|---:|
| 20 | Default | FIFO | 720 | 426 | 0 | 3 | 7,823.6 |
| 20 | Bound | FIFO | 720 | 720 | 0 | 720 | 46.8 |
| 30 | Bound | FIFO | 1,080 | 779 | 0 | 15 | 4,394.1 |
| 30 | Bound | Latest | 1,080 | 778 | 299 | 781 | 77.8 |

Counts sum three 12 s runs. Window completions exclude draining. Timely returns include the drain and use all arrivals as the denominator. Response P95 is the mean of the three 95th percentiles among completed frames. The [run records](results/stream_runs.csv) include the other rates, models, queues and time budgets.

### Scope of the evidence

- **Conveyor detection.** Both architectures used COCO initialization, augmentation and 100 epochs (PA100), selected on validation data. The public labels use 0 for material block, 1 for foreign object, 2 for hole and 3 for crack. Validation contains no holes. We evaluated all 12 compiled configurations on 222 test images with 448 boxes from seven scene groups. One group contains all test holes and cracks. Four-class test AP50 was 50.76% for YOLO11n and 43.81% for MobileOne in PyTorch. With MMSE calibration on RK3566, the corresponding scores were 51.51% and 44.71%. Hybrid-6 scored 41.99%. See [accuracy](results/accuracy.csv) for both AP definitions.
- **Steel surface detection.** Four INT8 configurations were evaluated separately on NEU-DET. The six-class test and validation sets each contain 180 images. Only detection and isolated call measurements are compared across the two calibration methods here.
- **Processing.** Three rounds cover nine default paths, two input-only controls and 18 model–input combinations. The UINT8 NCHW diagnostic failed the output check and remains in the accuracy records. That path was excluded from timing.
- **Replay.** The four implementations received 10, 20 or 30 images/s. There are 72 runs of 12 s and six of 60 s. Response percentiles include completed frames through drain. The denominator for timely coverage is all scheduled arrivals, including replacements. Repeated images do not represent additional independent scenes.

## Find a result

| Start here | Contents |
|---|---|
| [Results guide](docs/PAPER.md) | Figure and table cross-references, model names and units |
| [Data](docs/DATA.md) | Source attribution, access, fixed splits, label conversion, hashes and calibration |
| [Protocol](docs/PROTOCOL.md) | Prespecified comparisons, matrix, timing boundaries and deviations |
| [Measures](docs/MEASURES.md) | AP interpolation, support, score ties, queue accounting and annotation appearances |
| [Native build](docs/BOARD_BUILD.md) | External RKNN dependencies, board preparation and preflight checks |
| [Checks and limitations](docs/REVIEW.md) | Independent calculations, failed controls and the limits of reconstruction |
| [Run index](results/lineage.csv) | Model, executable and record digests for every board process |
| [Results](results) · [Records](records) | Full-precision tables and the de-identified observations behind them |
| [Code and dependency notices](NOTICE.md) · [Versions](docs/LICENSES.md) | Distribution scope and source licenses |
| [Change history](docs/CHANGELOG.md) · [File checksums](provenance/release_files.sha256) | Snapshot contents and SHA-256 inventory |

Rebuilding the models requires separate access to the data, the two framework distributions, a compatible GPU and RKNN-Toolkit2. New device measurements require the physical board and matching runtime. This checkout excludes images, annotation files, checkpoints, compiled models, vendor binaries and full prediction files. The [model register](records/models/models.csv) gives the identities of the measured builds.
