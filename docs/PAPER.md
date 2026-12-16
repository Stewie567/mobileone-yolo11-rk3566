# Figure and table guide

**Input handling and queue policy shape latency and frame coverage for YOLO11 on RK3566**

[Overview](../README.md) · [中文指南](RESULTS_ZH.md) · [Data collection protocol](../realtime/PROTOCOL_20261028.md) · [Model identities](../configs/hybrid_registry.json)

## Read the results

**Processing time** starts with a decoded image in memory and spans preprocessing through cleanup. The NPU call is one part of that interval. The six input paths share a compiled detector. The two paths labelled default and bound in the paper correspond to `u8_nhwc` and `f16_bind_lut`. The identifier for Hybrid-6 in the timing CSVs is `MobileOne-Hybrid-6`.

**Window throughput** counts completions before arrivals stop, divided by the duration of that window. FIFO processes the backlog after arrivals stop. **Response time** runs from actual enqueue to completion. The latest-frame policy replaces the waiting frame when another arrives, leaving the frame in service uninterrupted. **Timely coverage** divides the number of results returned within a given budget by all arrivals, including replacements.

## Figures

The linked SVGs retain text and vector elements. Each row gives the input used by [the plotting script](../analysis/plot_paper.py).

| Figure | Source and selection |
| --- | --- |
| [1 · Controlled comparisons](../examples/figures/paper/Figure_1.svg) | The `figure_1` function depicts the [precision settings](../configs/paper_scope.json), six input paths and queue policies. A, B and C represent successive arrivals. |
| [2 · Node similarity](../examples/figures/paper/Figure_2.svg) | [MobileOne](../examples/results/mobileone_node_statistics.csv) and [YOLO11n](../examples/results/yolo11n_node_statistics.csv). Panel a selects the local and accumulated cosine means for `relu` through `relu_3`. Panel b selects the accumulated means for `matmul_1_mm` and `sigmoid`. The plotted sample sizes count finite values at each node. |
| [3 · Processing stages](../examples/figures/paper/Figure_3.svg) | [Input summary](../realtime/results/input_summary.csv), six Hybrid-6 rows. The total and its sample standard deviation come from the outer timer. Other stages comprise preprocessing, output retrieval, postprocessing and cleanup. |
| [4 · Response and frame replacement](../examples/figures/paper/Figure_4.svg) | [Stream summary](../realtime/results/stream_summary.csv), 24 rows with `duration_s = 12`. Each point summarizes three runs. The response axis uses a logarithmic scale. |
| [S1 · Extended replay](../examples/figures/paper/Figure_S1.svg) | Second 60 s run at 30 images/s for [bound Hybrid-6](../realtime/records/long_streams/r2_H6_bound_30_latest_60s/frames.csv) and [MobileOne-MMSE](../realtime/records/long_streams/r2_MobileOne_MMSE_30_latest_60s/frames.csv). Status 1 contributes a response of `end_ms − arrival_ms`. Status 2 contributes an enqueue tick. |
| [S2 · Historical budgets](../examples/figures/paper/Figure_S2.svg) | Three integer configurations from [batch I](../examples/results/processing_initial_per_image_timings.csv) and six Hybrid prefixes from [batch H](../examples/results/processing_hybrids_per_image_timings.csv). Each curve uses 702 observations. See [budget counts](../examples/results/Budget_Sensitivity.csv) and [summary values](../examples/results/Processing_9_Configurations.csv). |

## Tables

The names in the second column match the worksheets in Supplementary Data 1. Accuracy metrics in the CSVs are proportions. Multiplying accuracy by 100 gives percentages, and multiplying paired differences by 100 gives percentage points. Processing times and response times are in milliseconds.

| Table | Worksheet | Public records and selection |
| --- | --- | --- |
| 1 | `Conveyor` | [12 configurations](../examples/results/Main_12_Configurations.csv). The historical NPU benchmark supplied input before timing the call. |
| 2 | `Paired_AP` | [Paired intervals](../examples/results/paired_AP_intervals.csv). Use `method = source_group` for the main table. The image-level sensitivity analysis is included in the same file. [Resampling protocol](PROCESSING_AND_UNCERTAINTY.md). |
| 3 | `Input_summary` | [Six Hybrid-6 input paths](../realtime/results/input_summary.csv). Use `prepare_ms`, `input_api_ms`, `run_ms` and `total_ms` with the mean and SD suffixes. Bound input uses explicit cache synchronization. |
| 4 | `Stream_summary` | [Throughput, P95, replacement and queue length](../realtime/results/stream_summary.csv). Select `duration_s = 12` and `arrival_rate = 30` for both policies. |
| S1 | `NEU_DET` | Join [six-class validation accuracy](../examples/results/neu_corrected_val180.csv) and [historical accelerator times](../examples/results/neu_historical_calls.csv) on `model`. The timing file also gives the paper label in `config_id`. Accuracy and NPU times came from separate measurements. |
| S2 | `Input_only` | [Input-only calls](../realtime/results/input_only_rounds.csv). The first call is separate from calls 2–101. Each model has three runs. |
| S3 | `Input_summary`, `Input_rounds` | [CPU time and processing percentiles](../realtime/results/input_summary.csv) for Hybrid-6 and [individual runs](../realtime/results/input_rounds.csv). |
| S4 | `Input_summary`, `Hybrid_ID` | [Default and bound timings](../realtime/results/input_summary.csv) paired within each of the [six compiled models](../provenance/hybrid_legacy_mapping.json). See the [validation gate](../realtime/records/validation/correctness_gate.json) and [archived checks](../realtime/results/validation.json). |
| S5 | `Stream_summary`, `Stream_rounds` | The Table 4 subset of the [summary](../realtime/results/stream_summary.csv), with waiting time, backlog, drain time and timely coverage. The [run table](../realtime/results/stream_rounds.csv) gives event counts. |
| S6 | `Stream_summary`, `Stream_rounds` | The two 60 s rows in the [summary](../realtime/results/stream_summary.csv) and the six [extended runs](../realtime/records/long_streams/). Maxima are summarized across runs. |
| S7 | `Historical_means` | [Nine earlier default-input configurations](../examples/results/Processing_9_Configurations.csv). The [Hybrid-6 bridge](../provenance/hybrid6_batch_comparison.json) records the difference between batches I and H. |

## Trace the abstract to the records

Filter the [run table](../realtime/results/stream_rounds.csv) by `model = MobileOne-Hybrid-6` and `duration = 12`. Each row below selects three runs. The 20 images/s comparison counts results finished inside each arrival window. The 30 images/s comparison measures the time from each individual arrival.

| Arrival rate | Mode | Policy | Sum this column | Count / arrivals |
| ---: | --- | --- | --- | ---: |
| 20 | `u8_nhwc` | `fifo` | `completed_in_arrival_window` | 418 / 720 |
| 20 | `f16_bind_lut` | `fifo` | `completed_in_arrival_window` | 720 / 720 |
| 30 | `f16_bind_lut` | `fifo` | `timely_100ms_count` | 12 / 1,080 |
| 30 | `f16_bind_lut` | `latest` | `timely_100ms_count` | 759 / 1,080 |

The 44.41% reduction compares the unrounded `total_ms_mean` values for the two Hybrid-6 input paths. The [input control](../realtime/results/input_only_rounds.csv) isolates the input call without inference. The 50 and 100 ms budgets illustrate two thresholds for response time. Frame coverage counts processed views and is distinct from the fraction of defects detected across overlapping views.

## Data and record identities

- **Images.** The [recorded class counts](../provenance/dataset_counts.json) cover 234 conveyor validation images with 1,557 annotations and 180 NEU-DET validation images with 430 annotations. The retained conveyor training and validation partitions share 169 filename-derived source groups and two groups of byte-identical images. The intervals describe the validation sample conditional on fixed weights. The 235 test images remained in reserve. See the conveyor [source study](https://doi.org/10.3390/mining6010008) and the [NEU dataset reference](https://doi.org/10.1016/j.apsusc.2013.09.002).
- **Model IDs.** [Hybrid-1 through Hybrid-6](../configs/hybrid_registry.json) follow increasing prefix depth. Their [original file IDs](../provenance/hybrid_legacy_mapping.json) are hybrid1, hybrid6, hybrid5, hybrid4, hybrid3 and hybrid2, respectively.
- **Records.** The [54 input runs](../realtime/records/input_formal/), [72 short replays](../realtime/records/streams/) and [six extended replays](../realtime/records/long_streams/) each provide a `frames.csv` file. Match the directory name to `Record_hashes.record`. See [file identities](../realtime/file_origins.json), [telemetry](../realtime/results/telemetry_summary.json) and [input-only traces](../realtime/records/micro/). The [experiment report](../realtime/README.md) describes output checks and the archived comparison of prediction text.

## Run offline

The checker needs only Python 3.10 or later and reads local records. It checks run accounting, selected summary values, table dimensions and per-frame hashes. The plotting script uses the [pinned environment](../environments/paper-figures.txt). Run these commands from the repository root, with the plotting environment activated for the last two.

```bash
python tools/check_paper.py
python -m pip install -r environments/paper-figures.txt
python analysis/plot_paper.py --formats svg png --out runs/paper
```

For selected plots, append `--only 3 4`. Other formats include `pdf`, `eps`, `tiff` and `preview`. The reference figures use Arial at a width of 170 mm. The script selects Liberation Sans or DejaVu Sans when Arial is unavailable. Set `--font` to choose an installed family. Font substitution can change text spacing.

The guide uses the archived measurements. For deployment on another board, see [environment setup](REPRODUCIBILITY.md) and [required external artifacts](MISSING_ITEMS_ZH.md).
