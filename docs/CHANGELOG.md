# Study snapshot

## December 2026

This revision covers four independently trained detectors, two datasets and one RK3566. The code and measurements in the current tree belong to the same experiment. The previous tree remains available in Git history. Run the reconstruction commands in one checkout and keep generated files separate.

| Area | Current location and change |
|---|---|
| Data | [Partitions](DATA.md) specify the public exports, label semantics, per-file identities, scene groups and exact calibration inputs. |
| Training | [Configuration files](../protocol/configs) define both architectures for each label space. Training starts from random weights and stops at epoch 100. The checkpoint registry includes the resumed segment. |
| Export | [Package setup](../src/setup_packages.py) and [the exporter](../src/export_fixed.py) check package identities, graph outputs, opset and numerical agreement. |
| Quantization | [Conversion](../src/convert.py) builds each variant in its own directory. Prefix checks are based on topology. The register identifies the calibration and compiler outputs. |
| Device | [A single native program](../board/src/experiment.cc) takes the manifest, label count, model and measurement mode as arguments. Input, inference and periodic replay share the decoder. |
| Accuracy | [Per-class scoring](../src/accuracy_tables.py) retains absent classes as undefined, includes empty predictions and uses supported classes for scene sensitivity. [Score ties](../src/tie_tables.py) and [recall support](../src/recall_tables.py) are post hoc diagnostics. |
| Timing | [Run-level measurements](../src/timing_tables.py) separate isolated calls, processing, window throughput and response through drain. The release includes de-identified frame records. |
| Checks | [Recomputation](../src/recompute.py) and [a separate verifier](../src/validate_tables.py) read the recorded evidence. [Plotting](../analysis/figures.py) uses measured tables and frame records. |

The standalone tensor and operator inspection programs and upstream notices remain available. The current measurement and plotting programs read no prior result files. The [component notes](LICENSES.md) identify external dependencies and the status of optional tools.
