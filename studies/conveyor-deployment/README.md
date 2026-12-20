# Supplementary Data 2 · Conveyor deployment on RK3566

This package contains the measurement records, analysis code and plotting inputs for the study of YOLO11 input handling and queue policy. **Familiar** is the main evaluation. **Held-out** tests the same deployment comparisons with visual groups confined to separate splits. Both partitions use the same source collection. The two sets of models were trained and calibrated separately.

## Reproduce the analysis

Use an environment outside this folder. The numerical analysis was tested with Python 3.10 and NumPy 2.2.6. The inventory check uses only the Python standard library. With NumPy installed, these commands run offline from the folder containing this file.

```sh
python -B tools/check_release.py
python -B analysis/rebuild.py --out ../conveyor-results
```

Choose a new or empty output folder outside this study. The runner verifies the [file inventory](SHA256SUMS), recomputes the tables from the two data directories, checks the replay independently using integer event times and verifies the plotting data. A completed run writes `run.json`. The [reference extracts](checks/) provide numerical checks after reconstruction. They are excluded from the calculations.

| Output | What to inspect |
| --- | --- |
| `sheets/Contrasts.csv` | The paired differences for three Hybrid-6 (H6) comparisons under each protocol |
| `sheets/Queue.csv` and `sheets/Replay.csv` | Counts and timing by condition and by individual run |
| `sheets/Frames.csv` | All 56,160 scheduled arrivals, including replacements and drain completions |
| `sheets/Load.csv` and `validation_errors.csv` | Validation-based start fractions and errors for 24 familiar conditions |
| `sheets/Accuracy.csv` and `sheets/Classes.csv` | Use `coco_AP50` and `coco_AP5095` for the article's COCO results. Multiply by 100 for percentages. |
| `familiar/` and `held-out/` | Separate intermediate tables, including support, input checks, stage timing, evaluation ranks aggregated into scores and per-arrival records |
| `overlap.csv` | Source images shared by each pair of splits |
| `plot_data/` | Recalculated numerical inputs for the four figures |

The 15 CSV files under `sheets/` provide source columns for the data worksheets in Supplementary Data 1. The workbook adds a guide, formatting, formulas and display units. The CSVs retain additional audit fields. See the [article and workbook map](docs/SOURCES.md), [data guide](docs/DATA.md) and [measurement definitions](docs/MEASURES.md) for units, identifiers and limits.

## Reproduce the main figures

The [plotting guide](figures/README.md) gives the package versions and panel definitions. From this study folder, run the following with NumPy, Matplotlib and Pillow installed. Use a separate destination for plots.

```sh
python -B figures/plot_figures.py --out ../conveyor-plots
```

The plotter reads the supplied tables next to it. The analysis checks every supplied plot row against the reconstruction. No board, detector inference or network access is used for either command.

## Queue response and deadline coverage

The [queueing analysis](queue_model/README.md) reconstructs Supplementary Table S9 and Supplementary Fig. S1. It uses the validation measurements for the familiar setting to calculate the response of a finite single-server queue. The post hoc comparison covers all 52 conditions across the two partitions and evaluates a uniform-phase approximation in the 16 overloaded Latest cases. The estimates for held-out groups use the same familiar validation means as a transfer check.

```sh
python -B queue_model/recompute.py --out ../queue-results
python -B queue_model/plot_s1.py --out ../queue-figures
```

The [condition table](queue_model/conditions.csv) includes predictions, observations and absolute errors. The programs read the archived board logs directly. They can run separately from the analysis above.

## Measurement source and scope

The [board source](board/README.md) records the timing boundaries, memory handling, decoder, candidate probes, validation service and replay logic. A new hardware measurement requires the original images, compatible compiled models and an RK3566 runtime. The [parent project](https://github.com/Stewie567/mobileone-yolo11-rk3566/tree/95891ffbb4a3568e4b2561bf9ff281abacb44947) supplies the underlying training, export and board workflow. This folder contains the data required for its own offline analysis. It can be copied or extracted independently.

The supplied records allow recomputation of AP from matched ranks, fixed-threshold counts, timing and replay outcomes. Original images, annotation files, model weights, compiled detectors, vendor software, raw output tensors and box-level predictions are excluded. Reassigning individual matches or testing new confidence thresholds requires the corresponding original detections and labels. Requests for box-level predictions, trained weights or compiled models may be sent by email to the corresponding author listed in the article.

The [parent project notice](NOTICE.md) and [component acknowledgements](docs/LICENSES.md) identify the original sources. The article describes the use of OpenAI Codex (GPT-6) in implementation, analysis and verification.
