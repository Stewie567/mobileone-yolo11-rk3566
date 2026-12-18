# Implementation and analysis decisions

## 17 December 2026

The original deployment protocol fixed the partitions, calibration and diagnostic draws, arrival order, rate and queue contrasts. We retain the six-class NEU-DET models, calibration, CPU outputs and board measurements from that protocol. The four steel builds contributed eight prediction runs and twelve call runs.

- Measurement implementation uses one manifest-based program, explicit OpenCV RGB decoding outside timing, an in-frame square resize/copy, inclusive-pixel class NMS and stable descending confidence ties in grid order. Threshold comparison uses the dequantized maximum class score directly, avoiding integer threshold truncation and the separately quantized score-sum shortcut. Scores must exceed 0.001. Native output buffers are retrieved and decoded according to their actual data types. All validation-only hash and comparison passes are excluded from timings. Board smoke used library version 2.3.2, driver 0.9.8 with unmodified governors. The formal matrix and planned contrasts are unchanged.

- Historical AP interpolation includes the terminal precision sentinel, so the unit case of a sole perfect match gives 0.995. The separate COCO reference does not use that rule. No official COCO label is attached to the project score.

The diagnostic procedures developed during the earlier tests include a secondary absolute-error check for near-zero graph outputs, a layout probe, score probes, alternative orders within exact score ties, an official COCO evaluation and integer comparisons of stored decimal box coordinates. These checks were already specified when the PA100 board work began.

## 18 December 2026

For each conveyor architecture we compared training recipes on the validation classes with positive support. The selected 100-epoch recipe combines COCO initialization and augmentation. The conveyor endpoints, hybrid prefixes and deployment matrix were fixed before these board measurements. The test set had been evaluated in previous work on the pipeline.

Class IDs 0 and 1 denote material blocks and foreign objects, respectively. The public export has numeric class names. Only the display names of the original PA100 checkpoints required harmonization. No numeric labels, target coordinates, image assignments or output channels changed. Portable retraining uses the study names from the outset.
