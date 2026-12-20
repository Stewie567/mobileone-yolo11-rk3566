# Experimental design and execution

This page describes the top-level reference implementation and measurements. For the two-partition conveyor study, see the [article guide](PAPER.md) and [study package](../studies/conveyor-deployment/README.md).

The [study design](../protocol/protocol.md) describes the deployment matrix and the two training protocols. The [implementation log](../protocol/amendments.md) distinguishes earlier diagnostic decisions from the PA100 measurements. The [input digests](../protocol/frozen.json) identify the portable copy of the design. The original study digest is separate because locally installed sources and working directories are machine specific.

## Three primary comparisons

| Question | Fixed factors | Contrast and units |
|---|---|---|
| What does it cost to supply the image? | Same compiled Hybrid-6, 222 conveyor test images, same order | Bound lookup minus default. Compare mean processing time in ms per image and its components. |
| What changes under a regular arrival stream? | Hybrid-6, FIFO, 20 images/s over 12 s | Bound minus default. Count completions inside the release window and measure delay through drain. |
| How does discarding waiting work affect coverage? | Hybrid-6, bound input, 30 images/s over 12 s | Latest minus FIFO. Compare response percentiles among completed frames and timely returns among all arrivals. |

The primary model and contrasts were fixed in advance. The [conversion list](../protocol/models.csv) includes both backbones, the two integer calibration methods, the unquantized conveyor references and all six conveyor hybrids. Each hybrid starts from the same MobileOne checkpoint. The [ordered prefixes](../configs/boundaries_paper.json) describe the requested operations before compiler fusion. Actual operator and tensor types are in [the compiled operator list](../records/models/operators.csv) and [the device tensor records](../records/board/tensor_attributes.csv).

## Measurement matrix

One [matrix](../protocol/matrix.csv) row specifies a run. Inference runs have 20 warm-up calls. The input-only control starts from a fresh context and measures the first call. The measurement program preloads images before timing. Every timed condition uses three distinct processes.

| Phase | Jobs | Per job |
|---|---:|---|
| predict | 20 | 222 conveyor test images for each conveyor build, or 180 steel images per split and build |
| check | 11 | 222 conveyor images checked against the default route for that binary |
| call | 48 | 200 blocking NPU calls after one input submission |
| micro | 6 | One initial submission and 100 subsequent submissions without inference |
| process | 27 | One pass over the 222 images for a default-input configuration |
| input | 54 | One pass over the same images for one of 18 model and input combinations |
| stream | 78 | 120, 240 or 360 scheduled arrivals in 12 s, or 1,800 arrivals in 60 s |

The eight CPU reference evaluations use both validation and test splits of each dataset outside the board matrix. The steel test comparison and its separate validation check use six labels. The conveyor validation score averages only the three supported classes. Its missing class has no estimate. The [data note](DATA.md) describes group membership and the two data sources.

## Reading the records

- A run identifier joins the [job ledger](../records/board/runs.csv) to the corresponding file under [board records](../records/board). The [image key](../records/board/images.csv) resolves the manifest order. A replay arrival has both a sequence number and an image identifier. Several arrivals can have the same image identifier.
- The [training ledger](../records/models/training.csv) and [epoch histories](../records/models/epochs.csv) identify terminal checkpoints. Training and conversion code digests identify the code that actually ran. The distributed scripts replace workstation-specific source checks with portable, hash-checked package preparation.
- The [model register](../records/models/models.csv) links each build to its terminal weights, ONNX graph and compiler settings. The [run lineage](../results/lineage.csv) records the relevant data, model, executable and evidence digests.
- The [measurement definitions](MEASURES.md) specify scoring, timing intervals, denominators and diagnostic analyses. The [reproduction instructions](REPRODUCIBILITY.md) distinguish calculation from recorded evidence and fresh measurement.

The replay uses predecoded still images in a fixed cycle. Counts of arrivals measure work presented to the system. Counts of timely matches refer to repeated annotation appearances.
