# Article and workbook map

The [runner](../analysis/rebuild.py) reads each protocol separately. Paths under `data/familiar` and `data/held-out` follow the same conventions. The final [sheet builder](../analysis/sheets.py) maps descriptive model and route names, joins the runs and derives within-round contrasts. The following names under `sheets/` correspond to the data sheets of Supplementary Data 1.

| Article result | Reconstructed output | Evidence and computation |
| --- | --- | --- |
| Table 1 and Table S2 | Accuracy, Classes, Builds, Calls, Processing | `detection/ranks.csv.gz` and `detection/images.csv.gz` via [accuracy tables](../analysis/accuracy_tables.py). Model, operator and tensor records via [protocol checks](../analysis/protocol.py). |
| Table S1 | `support.csv` for each protocol, `overlap.csv` | `partition.csv` via [partition checks](../analysis/protocol.py) |
| Table S3 and isolated timing comparisons | Processing, Calls, Input API, Candidates | `board/process.csv.gz`, `call.csv.gz` and `micro.csv.gz` via [timing tables](../analysis/timing_tables.py). [Training probes](../analysis/score_tables.py) and [familiar candidate counts](../analysis/diagnostics.py). |
| Figure 1 and Table S4 | Input, Equivalence | `board/input.csv.gz`, `predict.csv.gz` and `check.csv.gz` via [timing tables](../analysis/timing_tables.py) |
| Figure 2 and Table S5 | Load, Queue, `validation_errors.csv` | `board/validation.csv.gz` via [validation service](../analysis/diagnostics.py) and observed replay starts |
| Figures 3 and 4, Table 2 and Table S6 | Queue, Replay, Frames | `board/stream.csv.gz` joined to static per-image references via [replay calculations](../analysis/replay.py). [Independent event audit](../analysis/audit_events.py) uses integer ticks, an explicit pending queue and rational arithmetic. |
| Class counts and Table S7 | Replay classes | Familiar `detection/classes.csv.gz` and replay outcomes via [class totals](../analysis/diagnostics.py) |
| Table 3 and Table S8 | Contrasts | Matched run numbers in Input and Replay via [paired comparisons](../analysis/sheets.py) |
| Supplementary Table S9 and Supplementary Fig. S1, queue estimates | [Condition estimates](../queue_model/conditions.csv) and [deadline curves](../queue_model/plot_s1.py) from the [queueing analysis](../queue_model/README.md). |

For the four main figures, the [plot data builder](../analysis/figure_data.py) recalculates all 18 rows of `input_timing.csv`, 72 of `replay.csv` and 3,600 of `response.csv`. See the [figure guide](../figures/README.md) for panel selections.

## Keys and units

* Prefix F denotes familiar and H denotes held-out. Condition numbers follow the first appearance of each model, input, rate, duration and policy in the protocol matrix. `F01-1` means the first familiar condition, first run. `FI01` designates the first familiar input run. Use `run` plus zero-based `seq` for a single arrival.
* In Frames, `F-0120` means `bt0120` in the familiar partition. `H-0000` means `bt0000` in the held-out partition. Replace the prefix with `bt` to join the local partition. Use `sha256` for joins across protocols.
* C1 compares bound LUT minus default input for H6 in the input phase. C2 compares the same change under FIFO at 20 arrivals/s for 12 s. C3 compares Latest minus FIFO for bound H6 at 30 arrivals/s for 12 s. The reference and comparison run keys are separated by vertical bars in Contrasts.
* `_ms` records milliseconds, `_s` seconds and `_ips` images per second. `_pct` is a percentage from 0 to 100. Changes to these fields are percentage points. AP, precision, recall, F1 and `_share` or `_fraction` are fractions from 0 to 1. The spreadsheet may display these fields with percentage formatting.

## Computational provenance

The compiler and timing records identify the measured binaries by digest. The [parent code snapshot](https://github.com/Stewie567/mobileone-yolo11-rk3566/tree/95891ffbb4a3568e4b2561bf9ff281abacb44947) supplies the original conveyor measurement program and the core rank, timing and score-probe calculations. The present implementation operates on consolidated protocol-specific CSV files, uses separate detection and chronological replay checks and exports the paired comparisons. The checks in `checks/` are reference values for verification. The analysis never derives a result from those values.


## Matched annotations and delivery

In the Queue sheet, divide `tp25_all_if_processed` by `annotations` to obtain the reference match fraction for the scheduled views. Divide `tp25_by100` by `tp25_all_if_processed` to obtain the timely share of reference matches when reference matches exist. Their product equals `tp25_by100 / annotations`. Use `timely_annotation_pct` in Contrasts for the paired percentage-point changes in Supplementary Table S8. These rates count appearances, including repeated views.
