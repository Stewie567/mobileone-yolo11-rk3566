# Guide to the results

**Input handling and queue policy shape latency and frame coverage for YOLO11 on RK3566**

This project compares time spent in the accelerator call, work on a complete predecoded image, and response to periodically released frames. The controlled input comparison keeps a single compiled detector fixed. The queue comparison also fixes the arrival sequence and rate.

## Reading model names

A name such as `belt_M_H6` identifies the conveyor data, MobileOne-YOLO11 and the sixth mixed-precision boundary. The first token is `belt` or `neu`. The middle token is `M` for MobileOne-YOLO11 or `Y` for YOLO11n. FP denotes conversion without integer quantization. Normal and MMSE identify the two INT8 calibration methods. The six mixed-precision builds apply to conveyor MobileOne. Model identity is independent of input mode.

| Label in replay results | Model | Input mode |
|---|---|---|
| H6-D | belt_M_H6 | u8_nhwc |
| H6-B | belt_M_H6 | f16_bind_lut |
| M | belt_M_MMSE | u8_nhwc |
| Y | belt_Y_MMSE | u8_nhwc |

## Main figures and tables

| Item | Question | Evidence |
|---|---|---|
| Fig. 1 | Which boundaries and queue rules were tested? | [Matrix](../protocol/matrix.csv), [models](../protocol/models.csv) and [image manifest](../data/belt/manifest.csv) |
| Fig. 2 | How similar are the Normal graph outputs to their references? | [Plotted nodes](../results/plotted_nodes.csv), [all nodes](../results/nodes.csv) and [finite observations](../records/nodes) |
| Fig. 3 | Which part of processing changes across the six Hybrid-6 routes? | [Input summary](../results/input_summary.csv) and [output checks](../results/equivalence.csv) |
| Fig. 4 | How do response, replacement and timely coverage change with arrival rate? | [12 s runs and 60 s runs](../results/stream_runs.csv) and [condition means](../results/stream_summary.csv). Filter duration to 12 s. |
| Table 1 | How do detection scores and isolated calls vary by conversion? | [Detection scores](../results/accuracy.csv) and [call times](../results/call_summary.csv). Select conveyor test, board, default input. |
| Table 2 | Which classes account for the changes in AP? | [Same-image differences](../results/paired.csv) for MMSE minus Normal and Hybrid-6 minus MobileOne-MMSE |
| Table 3 | What time does each stage add for each Hybrid-6 path? | [Individual runs](../results/input_runs.csv) and [summaries](../results/input_summary.csv) |
| Table 4 | What reaches the consumer at 30 images/s? | [Stream summary](../results/stream_summary.csv), duration 12 s. Timely returns include the drain. |

## Supplementary items

| Item | Comparison | Source |
|---|---|---|
| Fig. S1 | Extended latest-frame traces, repetition 2 | [Arrival ledger](../records/board/stream.csv.gz) with identifiers from [stream runs](../results/stream_runs.csv) |
| Fig. S2 | Default input, time budgets and paired study and COCO AP50:95 | [Processing frames](../records/board/process.csv.gz), [job keys](../records/board/runs.csv), [means](../results/process_summary.csv) and [scores](../results/accuracy.csv) |
| Table S1 | Six-class NEU-DET test and validation, with independent calls | [Scores](../results/accuracy.csv) and [calls](../results/call_summary.csv) |
| Table S2 | First and subsequent submissions without inference | [Input-only runs](../results/micro_runs.csv) and [summary](../results/micro_summary.csv) |
| Table S3 | Hybrid-6 thread CPU time and frame percentiles | [Input summary](../results/input_summary.csv) |
| Table S4 | Default and bound paths for six hybrids | [Timing comparisons](../results/timing_contrasts.csv) and [prediction agreement](../results/equivalence.csv) |
| Table S5 | Waiting, queue depth and drain | [Replay summaries](../results/stream_summary.csv) at 30 images/s over 12 s |
| Table S6 | Individual extended runs | [Stream runs](../results/stream_runs.csv), duration 60 s |
| Table S7 | Nine default-input processing configurations | [Processing runs](../results/process_runs.csv) and [summary](../results/process_summary.csv) |
| Table S8 | Image and box support in each scene | [Group counts](../data/belt/support.csv) |
| Table S9 | Class AP, changes from FP and two scoring rules | [Class results](../results/per_class.csv), [paired changes](../results/paired.csv) and [macro averages](../results/accuracy.csv) |
| Table S10 | Sensitivity to omitting a scene | [Group comparisons](../results/group_paired.csv). Columns prefixed foreign_block use only the two shared classes. |
| Table S11 | Timely matched annotation appearances | [Stream runs](../results/stream_runs.csv) and [per-image match counts](../records/detection) |
| Supplementary Methods | Sensitivity to score ties, interpolation and overlap arithmetic | [Image order](../results/tie_order.csv), [achieved recall](../results/recall_support.csv) and [coordinate precision](../results/coordinate_check.csv) |
| Eqs. S1–S6 | Convolution, branch folding and reconstruction error | [Architecture files](../protocol/configs), [block implementation](../export/compat/MobileOne.py), [numerical checks](../records/models/head_checks.csv) and [compiler settings](../records/models/models.csv) |

## Tracing a number

The [number index](../analysis/paper_values.csv) maps result values to machine-readable expressions and rounding rules. It contains no manuscript text. A selector identifies a source row or a set of rows. Fields ending in `_pp` are differences in percentage points, while stored AP values are fractions. A blank indicates a quantity that is undefined or inapplicable. See [definitions and diagnostic analyses](MEASURES.md) for the distinction between the project and COCO calculations. The [panel index](../analysis/figure_sources.csv) gives series definitions and statistical units. The [render specification](../analysis/figure_spec.json) includes file hashes for the reference environment.

The per-frame files use short identifiers and SHA-256 digests. The detection records give matched ranks at each overlap threshold and counts for every image. These are sufficient to recompute the reported integrals, including zeros and undefined entries. Repeating the box matching from coordinates requires a new prediction run. Original images, annotation files, weights, compiled models, full predictions and submission documents are outside this distribution.
