# Checks and interpretation

This page describes the top-level reference implementation and measurements. For the two-partition conveyor study, see the [article guide](PAPER.md) and [study package](../studies/conveyor-deployment/README.md).

## What a fresh checkout can verify

[The release checker](../tools/check_release.py) verifies paths, checksums, local documentation links, the fixed protocol inputs, class orders, version and license files, and the links between the training and device records. It reads compressed CSV content as well as plain text.

[Recomputation](../src/recompute.py) starts from the manifests and records. The [separate arithmetic audit](../src/validate_tables.py) checks counts, interpolation, condition means, sample standard deviations, quantiles, ratios and percentage-point differences. The [number checker](../tools/check_paper.py) evaluates expressions in the numerical index with decimal arithmetic. Its rounding check uses the unrounded measurements. See the [reproduction commands](REPRODUCIBILITY.md).

For the device timings, each observation carries an identifier that connects the queue event or processing interval to the [run ledger](../records/board/runs.csv) and the [model registry](../records/models/models.csv). The checker verifies the arrival cycle, completion status, output fingerprints and time ordering. A replacement has an event time and no response time. All scheduled arrivals count toward the timely coverage denominator. Counters for the two deadlines are computed before averaging over rounds.

## Portable model checks

The training and export installations used for measurement were local variants. We checked the public adapters with the same initial parameter state, model outputs, loss and gradients. A separate CPU check started from the four study checkpoints at epoch 100. It compared the reference tensors for three training inputs per model, the graph after removing descriptive metadata, external parameters, export errors and every validation and test prediction file. The [adapter record](../provenance/implementation.json) identifies each of these checks. Retraining on another computer can produce different checkpoints.

## Detection checks

Two implementations matched the original predictions to the annotations. The COCO API scored the same boxes independently. The public records store matched ranks by class, overlap threshold and comparison subset. For each image they retain prediction counts, digests, target counts and counts of matched boxes at the fixed exploratory threshold. These records reproduce the tabulated scores. An independent check of coordinates, labels against pixels, or matching from raw boxes requires access to the external data and a new prediction run.

The primary calculation interpolates the precision envelope linearly to a final point at recall 1 and precision 0. The [recall check](../results/recall_support.csv) separates the area contributed by grid points beyond achieved recall. COCO assigns zero precision beyond that recall and applies its own sampling and detection limit. The [paired table](../results/paired.csv) reports the two calculations separately. A change in ranking across them matters when choosing a conversion. One deterministic [tie-order check](../results/tie_order.csv) reverses image order at equal confidence. The PA100 analysis retains the diagnostic rules developed during earlier pipeline tests. They leave the primary order, weights and thresholds intact.

A separate [coordinate check](../results/coordinate_check.csv) tests the effect of numerical precision on overlap decisions. We independently implemented the two matchers in double precision and checked their ranks against the original evaluations. Repeating the comparisons with integer areas gave a small number of differences at overlap thresholds. The [event list](../records/detection/overlap_events.csv) and [measurement definitions](MEASURES.md) describe these differences. The reported study results use the original double-precision calculations and the official COCO evaluator.

The two unquantized conveyor builds and MobileOne-MMSE retained the maximum 128 boxes on every test image. Many scores were identical at the lower end of the retained range. [Training-sample probes](../results/score_probes.csv) compare native tensor values to floating-point reads. They examine eight fixed inputs per build, separately from the test metrics. See [measure definitions](MEASURES.md).

## Failures and scope

- **Input layout.** Declaring UINT8 NCHW for Hybrid-6 produced normalization errors despite a successful process exit. All test outputs had a single raw fingerprint. A separate [training-image probe](../results/layout_probe.csv) changed memory layout and format declarations. The incompatible path remains in the [agreement table](../results/equivalence.csv) and detection records.
- **Numerical export check.** When the global relative tolerance was exceeded for an entire near-zero output, the additional gate required small absolute error, values below the detection threshold, agreement after evaluating the sigmoid in double precision, and unchanged candidates. The [output checks](../records/models/head_checks.csv) retain the original error and flag each secondary check.
- **F1 ties.** For the material-block class in conveyor scene 0006, Hybrid-6 reached the same maximum F1 at ranks 14 and 17. Comparing exact fractions selects rank 14. The independent audit found no change to average precision or any full-set precision or recall estimate.
- **Inference scope.** One training seed and one board were used. Timing variation describes repeated processes under the recorded conditions. Scene omission comparisons retain the indicated common classes. No four-class scene interval is inferred when a resample omits the only test group supporting two classes. A timely return is a frame-level event. The replay does not identify physical defects across frames.

[Implementation notes](../protocol/amendments.md) record the reasons and scope of changes. [Validation metadata](../provenance/validation.json) identifies the matrix, program and result digests. [Component provenance](../provenance/implementation.json) records the adaptations required to use portable framework sources.
