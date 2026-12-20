# What each number measures

This page describes the top-level reference implementation and measurements. For the two-partition conveyor study, see the [article guide](PAPER.md) and [study package](../studies/conveyor-deployment/README.md).

All time values are milliseconds unless the field indicates another unit. Fractions in detection tables range from 0 to 1. A suffix of `_pct` denotes a percentage and `_pp` a change in percentage points. The run is the repeated timing unit. Tables of conditions report arithmetic means and sample standard deviations over three runs. Each reported p50, p95 or p99 is calculated inside one run by linear interpolation. The summary averages those quantiles.

## Detection

The C++ program reads nine native outputs in three spatial grids. For each location, it takes the most probable class, requires a score above 0.001 and reconstructs four distances using the softmax expectation over 16 bins. It performs class-wise suppression at IoU above 0.45 with inclusive pixel extents in model space. Retained boxes are clipped and scaled back to integer pixel coordinates, then normalized. A maximum of 128 nondegenerate detections is retained per image. The separately quantized score-sum branch does not veto a location.

For every class, detections are sorted by decreasing score with stable ties in lexicographic filename and within-file order. Each prediction is assigned to the unused truth in the same image and class with the greatest continuous-coordinate IoU above or equal to the threshold. Matching restarts at each of ten thresholds from 0.50 through 0.95, in steps of 0.05. The precision envelope includes endpoints (0, 1) and (1, 0). Interpolation on 101 equally spaced recall levels precedes trapezoidal integration. The rightmost value is used at duplicate recall coordinates. Thus a sole perfect prediction for one truth yields 0.995. This convention is specific to the study. P and R use the first rank maximizing F1 for each class at IoU 0.50. Tied scores can straddle this rank.

To select the first maximum F1, we compare the ratio of the cumulative true positives to the sum of rank and ground-truth count by integer cross-multiplication. The factor of two cancels. This preserves the first rank at an exact tie.

The separate COCO calculation uses pycocotools, bbox evaluation at all areas and maxDets 100. Its 101-point sampling and matching conventions differ. The main tables use the study metric. For either method, zero ground truth means undefined AP with a retained prediction count. A supported class with no predictions scores zero. Belt validation has three supported classes. A class mean from that split cannot be interpreted as a change from the four-class test mean.

The public detection records contain the number of predictions and one-based ranks of matched predictions at each IoU. Semicolons separate thresholds, and spaces separate ranks. Blank lists mean zero matches. These records support metric reconstruction without disclosing all detections. Per-image records include target counts, detection text digests and counts of correct detections at score at least 0.25 and IoU at least 0.50. Full boxes are needed to recheck matching from first principles.

## Timing and output checks

- Isolated calls set one constant 114 image, warm up 20 times and time 200 calls to `rknn_run`. The runtime uses default blocking operation with flags zero. Input preparation and output retrieval lie outside this boundary.
- The no-inference control measures the first and subsequent 100 calls to `rknn_inputs_set`. The calling thread has its own CPU clock. Elapsed time includes the call and clock instrumentation.
- Both serial measurement blocks preload images, warm up 20 times and process all 222 images in order. The outer timer spans preparation of the square RGB buffer through output release and buffer cleanup. It covers pixel conversion and writes, submission or cache synchronization, the synchronous run, output acquisition, DFL decoding, suppression and cleanup. Model initialization, memory allocation and binding are recorded separately.
- The input routes use raw UINT8, unnormalized FP32 or unnormalized FP16 through the default API, normalized pass-through FP16 prepared by scalar division or table lookup, or a lookup-table write to a cacheable bound FP16 buffer followed by synchronization to the device. Host reads and writes remain necessary.
- The validation passes hash the concatenated nine raw outputs and compare dequantized values with a stored reference. Canonical text is checked by SHA-256. A compact 64-bit FNV-1a fingerprint over the ordered decoded records checks repeated inference during timing. Serial timings exclude hashing. Replay completion also includes the compact fingerprint. Expensive tensor verification and text writes lie outside performance runs.

## Periodic replay

The producer releases image i modulo the fixed list length at absolute monotonic deadlines. FIFO retains all waiting arrivals. Latest replaces the one pending frame when a newer one arrives. It never interrupts the frame in service. Every arrival has an immutable sequence number, even on another pass through the images.

Response is completion minus actual enqueue time and includes the waiting period. Wait ends when the consumer starts. Completed frames in the drain contribute to response quantiles. A replacement contributes no response observation. Throughput counts completions strictly before the arrival-window end divided by the duration in seconds. Drain time is the excess of the last completion over the window, floored at zero.

Completion, replacement and timely frame percentages use all scheduled arrivals. A timely frame must complete within 50 or 100 ms of actual enqueue. The exploratory annotation calculation counts true positives at score at least 0.25 and IoU at least 0.50 in frames returned within 100 ms. Its denominator counts every annotated appearance in the scheduled sequence, including replaced arrivals and repetitions. This replay does not track physical objects across frames.

## Output diagnostics

The unquantized conveyor models have floating-point outputs. Retaining very small scores can reveal repeated values. The [retained score table](../results/retained_scores.csv) counts all empty and capped images, the overall minimum saved score and the detections at that minimum. Class ties at a location go to the first maximum in class order. Equal scores across locations preserve grid order during suppression. A tie at a very small value can therefore affect both the number of detections and their class distribution.

The [additional score probes](../records/board/score_probes.csv) use eight training images per dataset. A native-output run and a second run requesting runtime float conversion use the same inputs. For an integer output, the decoder multiplies the difference between the integer and its zero point by the tensor scale. The probes record numerical differences between these values and the runtime floats. Formal timing and detection evaluation always use native output retrieval. Input equivalence compares the same model through two input routes using the same retrieval method.

The [planar input probe](../records/board/layout_probe.csv) checks a separate issue. It compares interleaved RGB bytes to independently verified planar buffers, including two deliberately inconsistent format declarations and a host round trip back to interleaved RGB. On the measured runtime, the UINT8 NCHW declaration triggered normalization errors even though the input call returned success. In the alternating probe sequence all 24 NCHW outputs matched the preceding output. In the preassigned diagnostic pass the 222 NCHW outputs shared one hash, the prediction files were empty and the AP values were zero. This route is excluded from performance comparisons. The [run ledger](../records/board/runs.csv) records the error counts, including warm-up calls.

## Sensitivity to ties

An order check repeats the study metric with the filenames in reverse lexicographic order at identical class scores. This leaves every prediction, within-image ordering and match intact. The original order defines the primary results. A second calculation maps each originally matched rank to its new position using the private score files and checks every rank at each overlap threshold. The [reversed rank lists](../records/detection/tie_order.csv) permit independent integration of these curves.

In [the order comparison](../results/tie_order.csv), unique scores count distinct values within a class. Shared values are those present in at least two images of that class. Shared detections count all predictions at those values. The largest shared block gives the highest such count at a single score in one class. Rows named macro sum counts across classes, take the largest block across classes and average AP over supported classes. The [paired changes](../results/tie_paired.csv) subtract the same reference in each order. Fields beginning with `order_` give the reversed value minus the original in percentage points. The analysis describes one change of ordering. It provides no probability or interval.

## Achieved recall and the AP endpoint

The primary scoring rule appends a point at recall 1 with precision 0. If the maximum recall is below 1, the linear interpolant between the last prediction and this endpoint assigns positive precision to some recall levels that the detector never achieved. This effect matters when recall is low. The [recall diagnostic](../results/recall_support.csv) gives the number of true positives at IoU 0.50 and the maximum recall after all retained predictions. This differs from recall at the peak F1 rank.

For a class with G boxes, N predictions and T matches at a given IoU, the last observed point is (T/G, T/N). The columns `tail_AP50` and `tail_AP5095` report the contribution of the original sample points with recall strictly above T/G to the corresponding integral. With 0 < T < G, let K = 99 − floor(100 T/G). Summing the evenly spaced linear segment gives T G K (K + 1) / [20,000 N (G − T)]. It is zero for zero or complete recall. A class without support remains undefined. The second column averages these contributions over the ten IoU thresholds. Counts add across classes. Scores and maximum recall use equal weight for each supported class.

This decomposition retains the original predictions, ranks and grid. The COCO evaluator samples precision using its own rules, with zero precision above achieved recall. Removing the endpoint contribution alone does not reproduce the COCO score. See [the scoring code](../src/recall_tables.py) and [the independent calculation](../src/validate_tables.py).

## Overlaps at the decision boundary

The primary matcher uses double precision on normalized corners. The reference COCO evaluator forms boxes in image coordinates and applies its own threshold grid. At a boundary, a change in arithmetic can move an overlap across a threshold. The [coordinate check](../results/coordinate_check.csv) reports the sensitivity of both evaluations for every class and full split. The post hoc check keeps the saved detections, scores and ranking fixed. It treats the stored decimal numbers as exact and tests the overlap by integer cross-multiplication. The original reported scores remain unchanged.

The [event record](../records/detection/overlap_events.csv) gives the true positive ranks gained and lost under exact comparison, as pairs of the IoU threshold in percent and the one-based rank. Empty fields mean no change. Each event is one changed decision at one threshold. The largest distance field bounds the distances of the affected overlaps to the nominal thresholds under both arithmetic conventions. The [script](../src/overlap_audit.py) reconstructs AP from these changes. Columns starting with `change_` report the exact-comparison score minus the original in percentage points. Macro rows sum event counts and average the scores over supported classes.

With the private predictions and labels, run `python src/overlap_audit.py --check-raw --output generated/boundaries` to verify both original matchers and all reported events. This step compares the full ranking in double precision with the original matchers and checks the first maximum of F1 by integer cross-products. The public files suffice to recompute the scores and differences from the two sets of ranks.
