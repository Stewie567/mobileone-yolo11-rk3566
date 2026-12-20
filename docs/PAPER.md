# Article results and reconstruction guide

[Study and commands](../studies/conveyor-deployment/README.md) · [Figure scripts](../studies/conveyor-deployment/figures/README.md) · [Project overview](../README.md)

The article evaluates familiar visual settings and checks the deployment contrasts with visual groups held out. The four main figures and Supplementary Fig. S1 use familiar measurements. Supplementary Table S9 also reports the transfer check on the held-out partition. In the reconstruction output, the CSV files in `sheets/` correspond to the named workbook tabs. Select a protocol before joining image or run identifiers.

| Article item | Reconstructed sheets or records |
|---|---|
| Fig. 1, input path and stages | Input, Equivalence and [timing plot data](../studies/conveyor-deployment/figures/input_timing.csv) |
| Fig. 2, validation capacity and test starts | Load and [run outcomes](../studies/conveyor-deployment/figures/replay.csv) |
| Fig. 3, response trajectories | Frames and [completed-frame responses](../studies/conveyor-deployment/figures/response.csv) |
| Fig. 4, deadline accounting | Queue, Replay, Frames and [run outcomes](../studies/conveyor-deployment/figures/replay.csv) |
| Table 1, detection and timing | Accuracy, Calls, Processing and Candidates |
| Table 2, response and coverage | Queue and Replay |
| Table 3, robustness | Contrasts, Input and Queue |
| Table S1, partitions | [Familiar assignments](../studies/conveyor-deployment/data/familiar/partition.csv) and [held-out assignments](../studies/conveyor-deployment/data/held-out/partition.csv) |
| Table S2, precision and AP | Builds and Accuracy |
| Tables S3 and S4, timing controls | Processing, Candidates, Input, Input API and Equivalence |
| Table S5, predictions | Load and Queue |
| Table S6, replay outcomes | Queue, Replay and Frames |
| Table S7, matches by class | Replay classes and Classes |
| Table S8, paired changes | Contrasts, Input and Replay, including timely matches and timely frames |
| Table S9, absolute errors by load and policy | [Condition table](../studies/conveyor-deployment/queue_model/conditions.csv) and aggregate.csv from the [queue analysis](../studies/conveyor-deployment/queue_model/README.md) |
| Supplementary Fig. S1, deadline sensitivity | [Figure script](../studies/conveyor-deployment/queue_model/plot_s1.py) reads the validation and replay timestamps |

The [versioned baseline guide](https://github.com/Stewie567/mobileone-yolo11-rk3566/blob/95891ffbb4a3568e4b2561bf9ff281abacb44947/docs/PAPER.md) documents the older top-level figure numbering and measurements.
