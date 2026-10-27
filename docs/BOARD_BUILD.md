# Board source and build guide

Board sources were recovered from the actual deployment tree. The release CMake is a portable adaptation using a separately installed Model Zoo SDK and utils. Per-file origins are recorded in provenance/file_origins.json.

| Executable | Recovered source / release target |
|---|---|
| yolo11_official_benchmark | `board/src/yolo11_official_benchmark.cc` |
| yolo11_batch_eval_demo | `board/src/yolo11_batch_eval_demo_model_zoo.cc`, `postprocess.cc`, `rknpu2/yolo11.cc` |
| yolo11_batch_eval_conveyor4 | Same batch sources, explicit `NUM_CLASSES=4` release target |
| yolo11_batch_eval_neu6 | Same batch sources, explicit `NUM_CLASSES=6` release target; hardware smoke-tested |
| rknn_operator_profile | `board/src/rknn_operator_profile.cpp`; downloaded board source exactly matches the Windows original |

`yolo11.h` includes `rknn_api.h` and `common.h`; `postprocess.h` includes `image_utils.h`. Benchmark additionally depends on `file_utils.h` / `file_utils.c`. Batch requires `image_utils.c`, stb_image, turbojpeg and librga, and links `librknnrt.so`, `dl`, and the C++/system runtime. Source notices for Rockchip files are preserved. SDK headers and libraries are obtained separately and are not re-licensed by this repository.

## Native aarch64 build

Use a compatible external Model Zoo tree and RKNN Runtime. The historical SDK/runtime/API was reported as 2.3.2 with driver 0.9.8; check the runtime/driver versions in actual run receipts before reproducing results. The recovered binary resolves `librknnrt.so` from the Model Zoo aarch64 library directory. The initial source audit did not run inference. Subsequent NEU smoke inference used the recorded runtime library hash; a separate SDK-version query was not performed.

```bash
sudo apt-get update
sudo apt-get install build-essential cmake
export ZOO_ROOT="$HOME/src/rknn_model_zoo"
export REPO="$HOME/src/rk3566-deployment"
export RUNTIME="$HOME/rk3566_runtime/new_release"
cmake -S "$REPO/board" -B "$REPO/runs/build-conveyor" \
  -DZOO_ROOT="$ZOO_ROOT" -DNUM_CLASSES=4 \
  -DBOX_THRESHOLD=0.001 -DNMS_THRESHOLD=0.45 -DCMAKE_BUILD_TYPE=Release
cmake --build "$REPO/runs/build-conveyor" --parallel 2
cmake --install "$REPO/runs/build-conveyor" --prefix "$RUNTIME"
mkdir -p "$RUNTIME/model"
cp "$REPO/configs/conveyor_classes.txt" "$RUNTIME/model/labels.txt"
export LD_LIBRARY_PATH="$ZOO_ROOT/3rdparty/rknpu2/Linux/aarch64:${LD_LIBRARY_PATH:-}"
```

Use an independent build/runtime directory for NEU: set `NUM_CLASSES=6` and use `neu_classes.txt`; the conveyor4 target is intentionally not created. A seven-class wood build uses its own supplied label file.

The release does not install SDK libraries into the repository. The external `3rdparty` CMake can install runtime/RGA files when `cmake --install` is used; their distribution remains governed by their own terms. Keep runtime installation artifacts outside Git. For exact historical comparisons preserve RGA/turbojpeg options; changing to CPU conversion/stb can affect predictions.

## WSL cross compilation

```bash
sudo apt-get install cmake gcc-aarch64-linux-gnu g++-aarch64-linux-gnu
cmake -S board -B runs/build-conveyor-cross -DZOO_ROOT="$ZOO_ROOT" \
  -DNUM_CLASSES=4 -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc \
  -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ -DCMAKE_BUILD_TYPE=Release
cmake --build runs/build-conveyor-cross --parallel 2
```

Transfer the built executables to a fresh board runtime with the compatible external libraries. The historical Model Zoo command was `./build-linux.sh -t rk3566 -a aarch64 -d yolo11`, which maps the CMake SoC to `rk356x`. The actual recovered build cache used `/usr/bin/aarch64-linux-gnu-gcc/g++`, `Release`, `-O3 -DNDEBUG`, RGA enabled, and CMake 3.25. The recovered CMake adds the benchmark and batch targets to the upstream demo; it does not define a distinct conveyor4 target.

## Runtime protocol and provenance limits

The optional `BUILD_PIPELINE_TIMING=ON` target adds the predecoded-RGB processing path. Its public build integration was natively compiled on RK3566 on 2026-10-27; measured source identity and build verification are recorded separately from the original benchmark. See [processing protocol and commands](PROCESSING_AND_UNCERTAINTY.md). The historical provenance limits below refer to the earlier batch/benchmark targets.

The original benchmark fills a UINT8 NHWC input with 114 once, calls `rknn_inputs_set` before warmup, then times each synchronous `rknn_run()` with `steady_clock`. It reports mean/min/max, P50/P90/P95/P99, and `1000 / mean_ms`. Profiling mode is not enabled in this benchmark. The operator program uses `RKNN_FLAG_COLLECT_PERF_MASK`, five warmups and one profiled execution; this is a separate measurement protocol.

The batch decoder uses the Rockchip nine-output box/class/sum contract, DFL on CPU, class-wise NMS, confidence 0.001, NMS 0.45 and at most 128 detections. It letterboxes via imageutils, decodes back to original image pixel boxes, clips them, then writes normalized xywh and confidence with eight decimal places. Empty detection images still receive an empty prediction TXT. The release adds model-output/class gates and refuses existing prediction directories.

The current recovered board header has **7 classes**. Runtime conveyor labels have **4 classes** in the expected order and the independently saved conveyor4 binary differs from the demo binary. The conveyor4 install/runtime copies share SHA-256 `a6fc49e78782a6223c373b8e8b12c5b62750442533c02a5e8cac32550e567055`; benchmark runtime SHA-256 is `f4004a087b98ef0318bbeddc3f6526741cf3bea6daae7fdce93364b635c13a04`. The original four-class build-time header/receipt is still missing. The release target makes that configuration explicit, but byte identity or prediction identity to that binary has not been demonstrated.

The adapted C++ passed syntax checks in WSL against the installed SDK headers for 4, 6 and 7 classes. The six-class batch target was fully linked on the board and passed complete four-model/180-image validation on 2026-10-20; see [current results](RESULTS_ZH.md). No frequency changes were made for accuracy evaluation. Other adapted targets have not been fully hardware-regressed. CMake was not installed in the inspected WSL environment.
