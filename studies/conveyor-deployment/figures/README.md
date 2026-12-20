# Reproduce Figures 1–4

Run the following commands in the directory containing this file and the three CSV files. The plotting script reads local data and requires no network access, images, model weights or hardware runs.

```sh
python -m pip install numpy==2.2.6 matplotlib==3.10.9 pillow==12.2.0
python plot_figures.py --out figures
```

The reference run used Python 3.10.20 and Matplotlib's bundled DejaVu Sans fonts. The script writes vector PDF, EPS and SVG files, 300 dpi PNG files and white-background RGB TIFF files with lossless LZW compression at 600 dpi. Use `--preview` for 180 dpi PNG previews. Each figure is 168 mm wide. Figures 1–4 are 97, 87, 104 and 86 mm high, respectively. Figure legends belong in the manuscript.

All labels use 8 pt type. The source uses a minimum stroke of 1.05 pt for visible lines. PDF and EPS embed font subsets. The SVG files retain editable text and require DejaVu Sans on the viewing system for the same layout.

## Plotting data

These tables retain the familiar-scene measurements needed to draw the figures. Times are in milliseconds unless the column specifies a different unit. Runs repeat the same sequence, so frame and annotation counts include repeated appearances.

| File | Rows | Observation and source |
| --- | ---: | --- |
| `input_timing.csv` | 18 | One H6 test run per route and repetition, from the six-route input timing experiment |
| `replay.csv` | 72 | One 12 s test replay per implementation, arrival rate, policy and repetition, joined to the corresponding mean validation service time |
| `response.csv` | 3,600 | One scheduled arrival in each of the H6 comparisons in Figure 3, including arrivals replaced before service |

**Figure 1.** Each row in `input_timing.csv` reports means over 310 predecoded images. The four time components are preparation, input submission or synchronization, the NPU call and remaining stages. The last component sums preprocessing, output retrieval, postprocessing and cleanup. The script computes means and sample standard deviations across three run means. LUT denotes lookup table.

**Figure 2.** Multiply the arrival rate by `validation_service_ms` and divide by 1,000 to obtain the dimensionless load ρ. The service estimate averages three validation runs of 326 images each and includes the work required to record a detection fingerprint. Compute the estimated percentage as 100 × min(1, 1/ρ). For each test run, divide `starts` by `arrivals` and multiply by 100. Starts count frames entering service strictly before 12 s, even when they finish later. Panel b shows the signed difference between the observed and predicted percentages in percentage points. Horizontal bars span one sample standard deviation either side of the three-run mean. There is no visible bar when the standard deviation is zero.

**Figure 3.** Scheduled arrival time is measured from the start of each run. Response time runs from actual enqueue to completion, including any waiting time. A blank response identifies a replacement. The upper panels show all completed responses on a logarithmic axis, including returns after the 12 s window. The lower panels show arrivals scheduled through 250 ms on linear axes. Horizontal dashed lines mark 100 ms. Short leader lines connect labels to observations in the upper panels. Repeated observations can overlap.

**Figure 4.** For each 30 arrivals/s condition, sum counts over the three 12 s runs. Each row covers 1,080 scheduled arrivals and 2,802 annotation appearances. The frame totals include timely completions at or below 100 ms, late completions and replacements. The annotation totals use detections with score ≥ 0.25 and intersection over union ≥ 0.50 for a same-class match. In panel a, hatching marks every replaced frame. In panel b, it marks only the reference matches on those frames, inferred from offline detections. Grey includes all occurrences without a reference match, regardless of frame outcome. Only returned frames can contribute timely matches.
