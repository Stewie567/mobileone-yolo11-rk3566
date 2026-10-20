# Current validated results

`results/conveyor_public_val.csv`: 12 configurations, 234 public validation images, four classes. All prediction sets passed strict offline re-evaluation.

`results/neu_corrected_val180.csv`: four INT8 configurations, 180 NEU validation images, six classes. Complete board inference and strict evaluation passed on 2026-10-20.

`results/calibration_differences_corrected.csv`: full-precision MMSE-minus-Normal AP differences. Timing is a separately measured pure rknn_run quantity, with its source identified per row; it was not remeasured during the latest NEU accuracy validation.

The retained logs are small real benchmark/build/evaluation receipts, with personal paths sanitized. No superseded result tables, data images, model binaries or bulk predictions are included. See ../docs/RESULTS_ZH.md.
