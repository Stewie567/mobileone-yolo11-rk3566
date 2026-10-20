# Licensing and upstream provenance

Project-authored contributions use AGPL-3.0-only. This does not replace component licenses.

| Component | Source and terms |
|---|---|
| Export fork | https://github.com/airockchip/ultralytics_yolo11 ; local LICENSE is AGPL-3.0. The local tree declares Ultralytics base `50497218c25682458ea35b02dcc5d8a364f34591`; its exact modified-tree revision is unknown, so file hashes identify the inspected source. The full fork is external. |
| MobileOne compatibility | https://github.com/apple/ml-mobileone/tree/3cebdf04a1524c447ab5e44a5235524f8da46f8d ; SEBlock/MobileOneBlock computational ASTs match the local compatibility file after docstrings are removed. The stage wrapper is adapted. Apple sample-code terms and acknowledged RepVGG MIT terms are included in provenance and identified in the source header. |
| Board decoder | https://github.com/airockchip/rknn_model_zoo ; recovered source notices specify Apache-2.0 and remain intact. Local archive revision is unknown. |
| Toolkit2 / Runtime / driver | [RKNN-Toolkit2 v2.3.2](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2) supplies the referenced conversion distribution. Runtime/driver are separately identified external vendor dependencies, not inferred to have the same version. The API header has a separate proprietary notice and is not bundled or relicensed. |
| stb, RGA, turbojpeg | External Model Zoo dependencies; retain each component's terms in an installed runtime. |
| Project scripts / evaluator | Personally or AI-assisted authored project additions, AGPL-3.0-only. Per-file origins and modifications are recorded in provenance/file_origins.json. |

See `NOTICE.md` for the component exceptions. Data and model redistribution is outside this source-only release.
