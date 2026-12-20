# Source data and partitions

The source is [dataset-all Dataset, version 1](https://universe.roboflow.com/zdzdzdfive/dataset-all-qtfpq/dataset/1), workspace zdzdzdfive, Roboflow Universe, February 2025. The YOLO11 export dated 16 April 2025 identifies the source as “Provided by a Roboflow user” under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project retained the file bytes, numeric classes and annotation coordinates. It assigned partitions, group and source identifiers, class names and measurement summaries. The parent project notice also describes separate work on steel images. This package covers only the conveyor data.

Each protocol uses 2,252 source images at 640 × 640 pixels with 6,520 annotated boxes. Classes 0, 1, 2 and 3 are material block, foreign object, hole and crack. The [familiar partition](../data/familiar/partition.csv) and [held-out partition](../data/held-out/partition.csv) store the assignments.

| Protocol | Split | Images | Boxes | Allocation groups | Block | Foreign | Hole | Crack |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | Train | 1,616 | 4,881 | 49 | 2,526 | 1,841 | 171 | 343 |
| Familiar | Validation | 326 | 839 | 16 | 339 | 322 | 108 | 70 |
| Familiar | Test | 310 | 800 | 17 | 285 | 375 | 86 | 54 |
| Held-out | Train | 1,489 | 4,988 | 2 | 2,884 | 1,500 | 321 | 283 |
| Held-out | Validation | 541 | 1,084 | 2 | 182 | 849 | 0 | 53 |
| Held-out | Test | 222 | 448 | 7 | 84 | 189 | 44 | 131 |

### Grouping

The familiar assignment keeps related source variants, continuous observations and linked observation windows in one of 82 units. It permits repeated backgrounds. Every one of the 15 primary visual groups in the test split occurs in training. The held-out assignment confines each of 11 merged visual groups to one split. A single held-out test group contains all hole and crack annotations. The held-out validation set has no holes. A missing class score stays blank.

A source key connects variants of an image. An event groups related observations in the familiar protocol. Visual appearance and these groupings cannot establish the identity of physical defects. The test sets share 46 source images. Among the 222 held-out test images, 45 are in the familiar validation set and 131 in the familiar training set. The held-out queue estimates use familiar validation service times as a transfer check. Since training data and scene and class composition differ, a change in AP between protocols cannot isolate the effect of a single factor.

### Fields and joins

* `sha256` and `label_sha256` identify the exact image and label file bytes. `pixels` identifies decoded pixel content. For independently obtained source files, compute SHA-256 over the file bytes and join on the image digest. Confirm the label digest before using the annotations. Different exports may encode images differently.
* `group` is the allocation unit for the respective protocol. `visual` is the primary appearance group. `source` and `event` are anonymous keys. Read identifiers as strings so leading zeros survive. `event` is empty for the held-out assignment.
* `image_id` is local to the protocol and split. The prefixes `tr`, `bv` and `bt` identify training, validation and test. Numeric suffixes follow lexicographic filename order within each split. Join protocols on the file digest, since the same short identifier can refer to different images.
* `order` gives the zero-based position in the shuffled test or validation list. `calibration` and `diagnostic` give the exact zero-based order for the 500 training images and 35 validation images selected within each protocol. Blank positions mean the image is outside the specified list. The diagnostic subset was used for Normal conversion analysis.
* `boxes` and the four class columns give per-image counts. `support.csv` in the output summarizes these data by split and allocation group. `only_` and `omit_` in the rank tables refer to using or excluding one group.

### Model identity

The `training.csv` records link the final weights, exponential moving average and ONNX digests. The two architectures use compatible parameters initialized from YOLO11n, AdamW, seed 42, batch size 16, 100 epochs, a starting learning rate of 0.001, three warm-up epochs and cosine decay. The final exponential moving average supplies the model for each architecture and partition. The static ONNX graph uses opset 18, batch size one and 640 × 640 inputs.

In `models.csv`, `belt_M` denotes the MobileOne backbone with the YOLO11n neck and head. `belt_Y` denotes YOLO11n. FP disables integer quantization. Normal and MMSE use their named calibration algorithms. The six MobileOne hybrids request FP16 on prefixes of 1, 2, 4, 6, 8 and 10 graph nodes before compiler fusion, using Normal for the quantized portion. `belt_M_H6` denotes Hybrid-6 (H6). `belt_Y_MMSE` denotes YOLO11n-MMSE. The compiler entries in `operators.csv` and the runtime descriptions in `tensor_attributes.csv` determine observed precision. A requested graph node need not correspond to a single compiled operation.
