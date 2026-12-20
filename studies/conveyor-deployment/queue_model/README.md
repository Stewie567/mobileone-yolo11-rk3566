# Queue response and deadline coverage

[conditions.csv](conditions.csv) reports the post hoc analysis in Supplementary Table S9 and Supplementary Fig. S1. The 52 replay conditions contribute one finite-model row each. The 16 overloaded Latest conditions also contribute a uniform-phase comparison. Each condition has three measured runs.

## Reproduce the results

Run these commands from the study root with the dependencies in [requirements.txt](../requirements.txt). The calculations use NumPy. Rendering also requires Matplotlib and Pillow.

```sh
python -B queue_model/recompute.py --out ../queue-results
python -B queue_model/plot_s1.py --out ../queue-figures
```

Choose a new or empty results directory outside the study. The first command reads the measurement logs, checks the finite solution against a separate event loop, verifies every field in the supplied table and writes the detailed tables below. The second command reads the same logs directly and writes PDF, SVG, EPS, PNG and TIFF files. Add `--preview` to render only a 180 dpi PNG.

## Measurements and models

The familiar [validation log](../data/familiar/board/validation.csv.gz) and [plan](../data/familiar/supplement.csv) supply the service time `Sval` in milliseconds. We average the three means of 326 end-minus-start intervals per implementation. The held-out replay uses these same inputs as a transfer check. It has no separate service-time validation series. No test response enters the service estimate.

For each partition, the script joins `matrix.csv` to `board/stream.csv.gz` by run ID. Response runs from actual enqueue to completion. Completed frames include those drained after the input window closes. Replacements remain in the denominator for timely coverage and have no response time. The script computes the linearly interpolated 95th percentile within each run before averaging the three estimates.

The finite model starts empty, spaces arrivals by `T = 1000 / hz` ms and uses constant service. At ties, an arrival precedes selection. Latest replaces only the waiting frame. The uniform approximation assumes well-dispersed service phases under sustained overload. It combines the completed fraction `T / Sval` with the conditional response distribution of completed frames. Neither estimate sets a hardware latency bound.

## Reading the condition table

| Fields | Meaning |
| --- | --- |
| `split`, `source` | Familiar validation input or transfer to the held-out partition |
| `key` | B = H6 bound, D = H6 default, M = MobileOne-MMSE, Y = YOLO11n-MMSE |
| `hz`, `duration`, `policy` | Arrivals per second, seconds of arrivals and queue policy |
| `regime`, `method` | Over or under unit load by `Sval / T`, with finite or uniform estimates |
| `n`, `K` | Scheduled frames per run and mean number completed, including drain |
| `R95`, `C50`, `C100` | Mean response P95 in ms and mean percentages of all scheduled frames returned within 50 and 100 ms |
| `pred_*`, `*_sd` | Model estimate and sample standard deviation of the three observed run values |
| `abs_*`, `run_MAE_*` | Absolute error against the run mean and mean of the three absolute run errors. Coverage errors are percentage points. |
| `gridMAE`, `gridMax`, `gridMaxD` | Mean and largest absolute coverage errors on the integer grid from 0 to 200 ms and one maximizing deadline in ms |
| `sup_pp`, `D_ms`, `side` | Largest discrepancy over all deadlines in percentage points, a corresponding deadline and the side of its jump. Left uses a strict inequality and right includes the deadline. |

## Additional tables produced by the script

- `aggregate.csv` contains the means and maxima of the condition errors. Use the `over` and `under` scopes for Supplementary Table S9. Each condition has equal weight. The `12`, `60` and `all` scopes regroup the same observations. Only bound H6 and MobileOne-MMSE with Latest at 30 arrivals/s have 60 s replays.
- `runs.csv` lists observed and estimated outcomes by repetition and method. `deadlines.csv` gives the mean, minimum and maximum observed coverage and the model value at each integer deadline. The figure instead uses the exact jumps of the observed and finite curves. Shading spans the three runs.
- `phases.csv` reports the non-final Latest waits divided by the period, ten equal-width bin counts and descriptive distances from uniformity. `W_disc`, `phase_disc` and `ideal_disc` refer to normalized waiting, fractional service-start time in periods and ideal normalized waiting. The circular summaries describe concentration of the waits and their successive changes. No independence test is assumed.
- `latest_last.csv` isolates the final frame of every Latest run. `mechanisms.csv` reports measured service variation, arrival jitter, dispatch gaps and drain counts. FIFO reconstruction from measured service is an accounting check separate from the validation-based estimates.
- `validation_runs.csv` gives the input measurements by repetition. `val_sensitivity.csv` shows the range of familiar estimates obtained by using each validation run mean separately.
