# Input-interface and continuous-arrival experiments on RK3566

Measurements: **28 October 2026**. Public packaging: **17 November 2026**. No new measurements, training or model conversion were performed while preparing this release. These records supplement, rather than replace, the historical run-only and default-input processing batches.

## What is included

- [Results](results/): five full-precision CSV tables (18 input configurations, 54 input runs, six micro runs, 26 stream settings, 78 stream runs), original author validation receipt and telemetry summary.
- [Records](records/): per-image times, per-arrival timestamps/status/queue length, detection fingerprints, input-only calls, run summaries, phase commands and logs, six-phase telemetry and governor restoration. No bounding-box prediction files or image pixels are included.
- [Source](../board/realtime/): the measured C++ entry points, portable run preparation, the same runner and correctness-gated plans. Existing public decoder sources are identical to the measured dependencies after LF normalization.
- [Artifact identities](artifact_manifest.json): nine fixed model hashes and 234 image hashes. Only eight models are measured here; MobileOne-Normal was identity-checked only. Paper Hybrid-1–6 map to legacy artifact IDs **1, 6, 5, 4, 3, 2**.
- [Protocol prepared before measurement](PROTOCOL_20261028.md), [retained matrix decision](records/FORMAL_PROTOCOL_DECISION.md), [Chinese scientific report](../docs/REALTIME_EXPERIMENT_REPORT_ZH.md), and [editable SVGs](figures/).

Machine-specific installation paths in the published logs are replaced by `/path/to/board/`; these are provenance placeholders, not runnable commands. Timing CSV values are unchanged. [File origins](file_origins.json) distinguish original and public hashes. The original archive was verified locally (17,806 file hashes); it is not uploaded because it also contains vendor binaries and bulk predictions.

## Main observations and boundaries

Hybrid-6 mean processing time falls from **85.520 ± 0.538 ms** for UINT8/NHWC runtime conversion to **47.543 ± 0.096 ms** for normalized FP16/LUT with bound memory, including host preparation and explicit cache synchronization. All six Hybrid configurations pass correctness and benefit. The input-only experiment invokes no `rknn_run`; repeated input setting still costs **42.984 ± 0.084 ms**, with thread CPU time **42.962 ± 0.072 ms**. This supports a host-side runtime conversion-path cost, without identifying the internal proprietary subroutine or claiming a universal architecture law.

At 30 images/s in three 12-second runs, optimized Hybrid-6 has FIFO response P95 **4924.46 ms**; latest-image replacement gives **79.74 ms** and **29.72% drops**. Under 20 images/s FIFO, all 720 arrivals complete, but response P95 is **52.39 ms**: mean service below 50 ms does not guarantee per-frame completion within 50 ms. Longer 60-second runs are included, not presented as long-term stability or worst-case guarantees.

All ± values describe sample SD across three run-level statistics. These are controlled predecoded-image replay measurements, not camera-to-output latency or event recall. MobileOne-MMSE remains faster than optimized Hybrid-6; input optimization establishes neither a new quantization algorithm nor a statistically resolved AP advantage. UINT8/NCHW failed correctness (234 raw-output fingerprint mismatches, 233 prediction-text mismatches) and is excluded from performance rankings.

## Recompute publicly released statistics

From the repository root, using Python with NumPy (tested with 2.3.5):

```bash
python -m pip install -r environments/plotting.txt
python analysis/analyze_realtime.py --output runs/realtime-recomputed
python analysis/plot_realtime.py --results runs/realtime-recomputed --output runs/realtime-figures
python tools/check_release.py
```

Output directories must not exist. `--records` can select another compatible record directory. All five CSVs can be regenerated from the public per-frame data. Public analysis verifies detection fingerprints, timing, accounting and telemetry; it does **not** pretend to redo exact prediction-text checks without the excluded files. The original author validation receipt separately records the exact-text checks actually performed on all 12,636 formal predictions. Full validation used FNV-1a 64-bit fingerprints of output tensors and exact final prediction text; raw tensor arrays were not exported.

## Build and repeat on a compatible RK3566 board

Use the external Model Zoo/SDK dependencies in [the board build guide](../docs/BOARD_BUILD.md). Runtime 2.3.2, driver 0.9.8, GCC 12.2.0 and the dependency hashes in [identity.json](records/evidence/identity.json) identify the measured environment. No SDK headers, runtime/static libraries or executables are bundled.

```bash
cmake -S board -B runs/build-realtime -DZOO_ROOT="$ZOO_ROOT" \
  -DNUM_CLASSES=4 -DBUILD_REALTIME_EXPERIMENTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build runs/build-realtime --target realtime_experiment realtime_input_micro --parallel 2
python3 board/realtime/prepare_run.py --models "$MODEL_ROOT" --images "$VAL_IMAGES" \
  --runtime "$ZOO_ROOT/3rdparty/rknpu2/Linux/aarch64/librknnrt.so" \
  --experiment runs/build-realtime/realtime_experiment \
  --micro runs/build-realtime/realtime_input_micro --output runs/realtime-new
cd runs/realtime-new
ldd ./experiment
sudo python3 run_suite.py pilot
sudo python3 run_suite.py validation
sudo python3 run_all.py
```

`MODEL_ROOT` contains the original artifact stems in the manifest. If local filenames use paper numbering, pass `--model-map mapping.json`, a JSON object mapping full paper labels (e.g. `MobileOne-Hybrid-2`) to absolute model paths. SHA-256 validation remains mandatory. `prepare_run.py` verifies models, images and runtime before creating output. Use the runtime shown by `ldd`, not an accidental library selected through an environment override. The program expects the supplied four-class `model/labels.txt` in its working directory.

`run_all.py` compares normalized prediction-text SHA-256 values against the recorded baseline before creating formal plans. It retains NCHW as a rejected diagnostic control, then runs six input-only, 54 input, 72 short-stream and six long-stream runs. A changed output is a failed reproduction, not a speed improvement; investigate rather than relaxing gates. The runner temporarily selects performance governors, checks CPU/NPU/DDR at 1.8 GHz/900 MHz/1.056 GHz, samples telemetry, restores governors in `finally`, and refuses existing phase directories. Do not share the NPU with another workload. Power loss/SIGKILL cannot be handled by Python cleanup.

Measured C++ sources are unchanged. The portable CMake integration and path adapters are release utilities; original post-measurement source/static-library rebuilds reproduced both binary SHA-256 values, but source builds with other external dependencies are not asserted byte-identical. The release validation receipt states what was actually checked during packaging.

## Metrics and integrity

- `service=end-start`, `wait=start-arrival`, `response=end-arrival`; scheduled response and producer lateness are separate. All times are ms unless a field says seconds. The producer uses absolute `steady_clock` arrivals, independently of inference completion.
- FIFO drains all finite arrivals. Latest holds at most one waiting frame and replaces it without preempting the active frame. Drops are recorded, not assigned zero response time. All 28,080 arrivals equal 24,310 completed plus 3,770 dropped.
- Arrival-window throughput counts completions during the arrival window only; drained throughput uses the full interval. `_p95_ms_mean` averages the three within-run percentiles; it is not a pooled percentile. `_sd` is sample SD of the three run-level values.
- Timely completion divides completed-under-budget by **all arrivals**, including drops. The 50/100 ms budgets are post hoc descriptive examples, not field requirements. Queue entries are references to preloaded images, so queue length does not establish camera-buffer memory consumption.
- One-time allocation/binding is separate; per-image FP16 preparation and cache synchronization are included. This is not camera zero-copy. Warmups are 20 per standard/stream run; input-only has no inference warmup and reports first-call cost separately.

The first stream launch failed on a Python syntax error before sampling. [The failure log](records/streams_console.log.txt), [non-executable failed-source snapshot](records/evidence/run_suite_failed_before_sampling.py.txt) and resumed logs preserve this event; completed input experiments were not repeated or selected away. Current scripts are checked with Python compilation, including semantic syntax checks that `ast.parse` alone misses.

Datasets, weights, RKNN files, vendor binaries, bulk predictions, manuscript files and access credentials are excluded. No availability-on-request promise is made for excluded material. Public code and statistics allow independent arithmetic checks; exact hardware repetition requires the separately held artifacts.
