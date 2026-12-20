# Study snapshots

## Response times and deadline coverage

The [queueing analysis](../studies/conveyor-deployment/queue_model/README.md) reproduces condition-level estimates, errors, phase diagnostics and deadline curves from archived measurements. The four main figures use the same measurements as the earlier release with revised labels and line weights. See the [article guide](PAPER.md) for the supplementary figure and tables.

## Conveyor deployment under two partitions

The [current study](../studies/conveyor-deployment/README.md) combines full conveyor measurements for familiar settings and held-out visual groups. It adds validation-based capacity estimates, per-class timely detections, replay records for 56,160 scheduled arrivals, a numerical rebuild and a plotting program for all four figures. The separate package keeps the top-level reference implementation and prior measurement records intact.

## December 2026

This PA100 revision replaces the conveyor checkpoints, all twelve conveyor builds and all 224 conveyor board runs. The NEU-DET comparison retains four steel builds and twenty runs. Numeric class IDs are unchanged. The conveyor labels in ID order are material block, foreign object, hole and crack. The previous tree remains available in Git history. Run the reconstruction commands in one checkout and keep generated files separate.

| Area | Current location and change |
|---|---|
| Data | [Partitions](DATA.md) specify the public exports, label semantics, per-file identities, scene groups and exact calibration inputs. |
| Training | [Configuration files](../protocol/configs) define both architectures for each label space. The conveyor models use [COCO transfer and augmentation](../protocol/PA_training.json). The steel models start from random weights. All four evaluations use the final EMA at epoch 100. |
| Export | [Package setup](../src/setup_packages.py) and [the exporter](../src/export_fixed.py) check package identities, graph outputs, opset and numerical agreement. |
| Quantization | [Conversion](../src/convert.py) builds each variant in its own directory. Prefix checks are based on topology. The register identifies the calibration and compiler outputs. |
| Device | [A single native program](../board/src/experiment.cc) takes the manifest, label count, model and measurement mode as arguments. Input, inference and periodic replay share the decoder. |
| Accuracy | [Per-class scoring](../src/accuracy_tables.py) retains absent classes as undefined, includes empty predictions and uses supported classes for scene sensitivity. [Score ties](../src/tie_tables.py) and [recall support](../src/recall_tables.py) are sensitivity analyses. |
| Timing | [Run-level measurements](../src/timing_tables.py) separate isolated calls, processing, window throughput and response through drain. The release includes de-identified frame records. |
| Checks | [Recomputation](../src/recompute.py) and [a separate verifier](../src/validate_tables.py) read the recorded evidence. [Plotting](../analysis/figures.py) uses measured tables and frame records. |

The standalone tensor and operator inspection programs and upstream notices remain available. The current measurement and plotting programs read no prior result files. The [component notes](LICENSES.md) identify external dependencies and the status of optional tools.
