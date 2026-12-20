# Input handling and queue policy shape latency and frame coverage for YOLO11 on RK3566

[Reproduce the study](studies/conveyor-deployment/README.md) · [Find a figure or table](docs/PAPER.md) · [Data and code terms](NOTICE.md)

A fixed Hybrid-6 detector processed a decoded image in **46.09 ms** with normalized input written to a bound buffer, compared with **84.29 ms** using default input. The output tensors and detections agreed on every one of the 310 test images. At 20 images/s the change brought every frame within 50 ms. At 30 images/s, keeping only the latest waiting frame added 766 timely returns per 1,080 arrivals while changing the number completed inside the replay windows by just one.

## Recompute the article

Run from a clean checkout with Python 3.10. Use a fresh environment outside the repository. Only the plotting step needs Matplotlib and Pillow. Choose new output directories outside the checkout.

```sh
python -m pip install numpy==2.2.6
python -B studies/conveyor-deployment/tools/check_release.py
python -B studies/conveyor-deployment/analysis/rebuild.py --out ../conveyor-results
python -B studies/conveyor-deployment/queue_model/recompute.py --out ../queue-results
python -m pip install matplotlib==3.10.9 pillow==12.2.0
python -B studies/conveyor-deployment/figures/plot_figures.py --out ../conveyor-figures
python -B studies/conveyor-deployment/queue_model/plot_s1.py --out ../queue-figures
```

The [article package](studies/conveyor-deployment) contains the same payload as Supplementary Data 2. Its analysis reconstructs the data sheets of Supplementary Data 1 from compact records, checks individual replay outcomes and verifies plot inputs. The calculations run without a board or the source images. Detailed dependencies and the limits of reconstruction are in the [study guide](studies/conveyor-deployment/README.md).

### Queueing estimates and deadline sensitivity

The [queue model](studies/conveyor-deployment/queue_model/README.md) connects service time to response percentiles and frame coverage at different deadlines. The analysis compares a finite queue model with measured replay outcomes. It also tests a uniform-phase approximation for the subset of Latest runs above capacity. The [68 rows](studies/conveyor-deployment/queue_model/conditions.csv) cover 52 measured conditions and 16 additional model comparisons on the same runs. All estimates use service times from the familiar validation set. The held-out estimates are a transfer check.

## Two conveyor settings

| Hybrid-6 comparison | Familiar settings | Held-out visual groups |
|---|---:|---:|
| Test images / boxes | 310 / 800 | 222 / 448 |
| COCO AP50 | 58.03% | 40.35% |
| Serial processing, default → bound (ms) | 84.29 → 46.09 | 84.13 → 46.15 |
| FIFO at 20/s, response P95, default → bound (ms) | 7,861.84 → 47.07 | 7,823.60 → 46.75 |
| Bound at 30/s, response P95, FIFO → Latest (ms) | 4,498.93 → 77.96 | 4,394.14 → 77.83 |
| Bound at 30/s, frames returned by 100 ms | 14 → 780 | 15 → 781 |
| Bound at 30/s, annotations matched by 100 ms | 32 → 1,337 | 6 → 752 |

The increase of 766 timely frames translated to gains of 46.57 and 35.12 percentage points in timely annotation coverage for the familiar and held-out settings, respectively.

Each 30/s comparison covers three 12 s runs and 1,080 arrivals per policy. These contain 2,802 and 2,124 annotation appearances, respectively. P95 averages run percentiles over completed frames through draining. Replaced frames remain in the denominators for timely coverage. Both partitions use the same 2,252-image collection with separate model training and calibration. The familiar setting permits recurring backgrounds. The robustness comparison holds visual groups out. Counting repeated views does not establish how many distinct physical defects were found.

## Reference implementation and earlier measurements

The original [training and export instructions](docs/REPRODUCIBILITY.md), [board build](docs/BOARD_BUILD.md), [source](src) and [native code](board) remain available. The top-level records and results describe the earlier measurement set. Start in [studies/conveyor-deployment](studies/conveyor-deployment) for the current article, including its own partition manifests, figures, field definitions and checks. Use `python -B tools/check_release.py --git --require-clean` to verify the full checkout. See the [change log](docs/CHANGELOG.md) and [license scope](NOTICE.md).
