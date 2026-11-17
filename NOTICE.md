# License scope

Project-authored deployment, evaluation and analysis code is Copyright (c) 2026 Stewie567 and licensed under AGPL-3.0-only (root LICENSE).

Component exceptions retain their own terms:

- Rockchip-derived `board/src/postprocess.cc`, `postprocess.h`, `yolo11.h`, `rknpu2/yolo11.cc` and its timed derivative `rknpu2/yolo11_profiled.cc`: Apache-2.0; existing source notices are retained. The timed derivative adds stage clocks and preserves decoder semantics. See `provenance/LICENSE-Model-Zoo-Apache-2.0.txt`.
- Apple-derived `SEBlock` and `MobileOneBlock` in `export/compat/MobileOne.py`: Copyright (C) 2022 Apple Inc. All Rights Reserved.; see `provenance/LICENSE-Apple-MobileOne.txt`. RepVGG fusion portions retain Copyright (c) 2020 DingXiaoH and the MIT notice in `provenance/ACKNOWLEDGEMENTS-Apple-MobileOne.txt`. The project-specific stage wrapper is adapted. This component is not relicensed by the root AGPL file.
- External Ultralytics sources have their own AGPL terms. Vendor SDK/API headers, runtime libraries, driver, stb, RGA and turbojpeg are obtained separately under their respective terms; none is bundled.

Datasets, model weights and bulk predictions are not distributed. Architecture citations and upstream provenance are in `docs/LICENSES.md` and `provenance/mobileone_upstream.json`.

The new `board/realtime/experiment.cc` measurement path is an Apache-2.0 derivative of the same Rockchip image-processing path. Its original notice and the existing decoder notices are preserved. Project-authored orchestration, input-only measurement and analysis remain under the root license. No additional vendor headers or binary dependencies are bundled.
