# Measurement definitions

## Board schedule

The [familiar matrix](../data/familiar/matrix.csv) and [held-out matrix](../data/held-out/matrix.csv) each have 224 runs. A run is a separate process. The `id` joins the plan, `board/runs.csv` and records in the corresponding phase file. `rep` gives the round. All inference conditions have 20 warm-up calls. The two CPU models on validation and test add four static evaluations per protocol outside the board matrix.

| Phase | Runs per protocol | Unit |
| --- | ---: | --- |
| `predict` | 12 | One full test pass per default-input model |
| `check` | 11 | Alternative inputs compared with default on the same compiled model |
| `call` | 36 | 200 blocking inference calls after filling the input once with 114 |
| `micro` | 6 | First input submission plus 100 subsequent submissions without inference |
| `process` | 27 | Default-input processing of each test image |
| `input` | 54 | Processing by model and input path, measured separately from `process` |
| `stream` | 78 | 26 periodic arrival conditions, three runs each |

The [additional familiar measurements](../data/familiar/supplement.csv) comprise 12 untimed candidate diagnostics and 12 validation service runs. Both protocols have score probes on eight training images. These are distinct from the candidate diagnostics covering the familiar test set.

### Input handling

Default `u8_nhwc` uses interleaved unsigned bytes. `f32_nhwc` and `f16_nhwc` cast the source values. `f16_pass_scalar` and `f16_pass_lut` supply normalized FP16 with conversion by division or by table. `f16_bind_lut` writes into a previously bound buffer via a 256-entry lookup table, then synchronizes memory. The `u8_nchw` layout check failed and has no timing rows. Equivalence compares all nine native output tensors, numerical changes, the detection fingerprint and detection text against the default path. Each image contributes 579,600 output elements.

Stage sums cover preprocessing, host preparation, input submission or synchronization, the blocking NPU call, retrieval, postprocessing and cleanup. `input_ms` adds preparation and submission. `total_ms` excludes file access, image decoding, model setup, memory binding, fingerprint calculation and queueing. `call_ms` belongs to the isolated benchmark. The `run_ms` interval within processing is a separately measured host-side call. Neither is a hardware-only execution counter.

## Replay clocks and denominators

The producer releases images at 10, 20 or 30 arrivals/s for 12 s. The four implementations are H6 default, H6 bound, MobileOne-MMSE default and YOLO11n-MMSE default. H6 bound and MobileOne-MMSE default additionally use Latest at 30 arrivals/s for 60 s. There is one consumer. FIFO drains all work. Latest replaces only a waiting frame when the next frame arrives. Service in progress continues.

* `seq` starts at zero. Each run cycles through the shuffled test list. The index is `seq` modulo the test length. Raw stream status 1 means completed and 2 means replaced. Zero timing placeholders on replaced rows become empty service and response fields in the output.
* All event times are in milliseconds from the start of arrivals. Waiting is start minus actual enqueue. Service is end minus start and includes fingerprint calculation. Response is end minus enqueue. Response percentiles include completed frames during drain. Replaced frames have no response time.
* A window event occurs strictly before the end of arrivals. `window_ips` is the number of completions in the window divided by its duration in seconds. `waiting` counts arrivals pending at the boundary. `unfinished` also includes work in service.
* `by50` and `by100` include completions at or below 50 and 100 ms after enqueue, including timely drain completions. Each rate uses all scheduled arrivals. `tp25_by100` counts timely matched annotations. Divide by annotation appearances over the entire scheduled sequence to obtain the timely matched fraction.
* `tp25_all_if_processed` is the sum of offline reference matches for every scheduled view. It equals timely matches plus late matches plus reference opportunities on replaced frames. Only timely and late frames produced replay results. Neither repeated appearances nor repeated runs are independent physical defects.

For the familiar validation estimate, `S_ms` averages three runs of 326 images. `rho_val` is the arrival rate times `S_ms` divided by 1,000. The estimated fraction entering service is `min(1, 1/rho_val)`. The observed fraction uses starts before the end of the window. The residual is observed minus estimated in percentage points, with equal weight for each of the 24 short conditions. The `rho` in the replay tables uses service time from replay itself and has a separate descriptive purpose.

### Deadline analysis

The [queueing calculations](../queue_model/README.md) use validation service times for both policies. These are post hoc estimates for per-run response P95 and timely coverage. The finite model starts empty, processes the last pending frame during draining if needed and treats simultaneous arrivals as preceding service selection. The fraction of timely arrivals equals the completed fraction times the timely fraction among those completions. For overloaded Latest runs, the uniform-phase approximation also estimates the waiting distribution. Its response interval can be exceeded during draining and when service times or arrival intervals vary. The condition table retains both estimates for each applicable condition.

## Detection evidence

The decoder selects the first maximum class at each of 8,400 grid locations. Scores must exceed 0.001. It suppresses boxes of the same class at inclusive-pixel IoU above 0.45 and retains up to 128 detections per image across classes. The fixed operating point filters saved detections at score ≥ 0.25. In decreasing score order, a prediction takes the unused annotation of the same image and class with greatest IoU if that IoU is at least 0.50. This filter is applied offline.

`detection/ranks.csv.gz` lists one-based true-positive positions by class for ten IoU thresholds, 0.50 through 0.95 in steps of 0.05. A semicolon separates thresholds. A blank segment has no matches. `coco_n` and `coco_ranks` use COCO all-area matching and a maximum of 100 detections per image and category. The code uses the precision envelope at 101 recall levels, with zero above achieved recall. The four-class test means `coco_AP50` and `coco_AP5095` supply the article.

The separate `tp_ranks` preserve an alternative evaluator with endpoints (0, 1) and (1, 0), linear interpolation and trapezoid integration. Its `AP50` and `AP5095` columns use this convention. Its `P` and `R` use each class's first maximum F1. Fixed-point precision and recall in `sheets/Accuracy.csv` instead use pooled class counts at 0.25. Unsupported classes remain blank. Leave-one-group-out macro scores with incomplete class support have a separate supported-class mean. The `audit_` fields check the recalculations.

## Aggregation

Percentiles linearly interpolate at position `(n−1)p` in the sorted sequence within each run. Condition timing values are means of three run-level summaries. Sample SD uses divisor two. The paired contrast is the difference within each round, averaged over three differences. `replay_conditions.csv` sums event counts across rounds and averages continuous measures and rates. The lower-level `stream_summary.csv` averages all run statistics, including counts. Use `replay_conditions.csv` for the article's totals.
