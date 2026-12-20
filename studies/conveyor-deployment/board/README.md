# RK3566 measurement program

The [main program](src/experiment.cc), [engine](src/engine.hpp), [decoder](src/decoder.hpp) and [CMake file](src/CMakeLists.txt) are the common measurement sources used for both protocols. The [training probe](score_probe.cc) records score levels and ties. The [candidate probe](candidate_probe.cc) reads saved native outputs, checks the decoded results and records candidate actions without timing inference. The [validation program](src/validation.cc) specializes the serial loop for 326 validation images in the familiar protocol.

## Environment

The experiment used one LubanCat-1 RK3566 board, Linux 6.1.99-rk356x, RKNN Runtime 2.3.2, driver 0.9.8 and OpenCV 4.6.0. The CPU, NPU and memory operated at 1.8 GHz, 900 MHz and 1.056 GHz. Each measurement ran separately. The de-identified `board/telemetry.csv.gz` in each protocol retains frequency and temperature observations before, during and after execution. The offline analysis makes no device changes.

New measurements require a compatible AArch64 C++17 toolchain, CMake, OpenCV development files, libcrypto, the RKNN API headers, runtime library and matching compiled detectors. The [component guide](../docs/LICENSES.md) identifies external dependencies. Set `ZOO_ROOT` to an independently obtained RKNN Model Zoo tree with the API headers and AArch64 runtime under `3rdparty/rknpu2`.

From the study folder on the board, these commands build the principal measurement executable outside the study.

```sh
cmake -S board/src -B ../conveyor-build -DCMAKE_BUILD_TYPE=Release -DZOO_ROOT="$ZOO_ROOT"
cmake --build ../conveyor-build --parallel 2
```

## Interface

```text
sr_bench MODEL ORDER_TXT NC OUTPUT MODE TASK WARMUP COUNT HZ SECONDS POLICY REFERENCE_OR_DASH
```

Use the compiled detector corresponding to the `model` field in the selected matrix. The order file lists image basenames, one per line, beside the image files. Reconstruct the order by sorting test images on the numeric `order` field in `partition.csv`. Set `NC` to 4. Use a new output directory per row. Copy `mode`, `phase`, `warm`, `count`, `hz`, `duration` and `policy` from that row. Use a new reference directory when saving native outputs in `predict`, the corresponding reference directory for `check` and a dash for timed tasks. Example for the familiar H6 bound input at 30 arrivals/s with Latest, using independently supplied model and image paths in the environment, follows.

```sh
../conveyor-build/sr_bench "$MODEL" "$ORDER_TXT" 4 ../conveyor-run f16_bind_lut stream 20 360 30 12 latest -
```

The main program preloads and converts images to RGB, sets OpenCV to one thread and allocates the detector before the timed loop. It writes frame times or isolated call durations and process setup statistics. Prediction and check tasks can produce full local outputs. The public data retain counts and fingerprints only.

For auxiliary executables, compile the relevant translation unit with the same C++ flags, include directories and linked libraries. The validation program uses the same arguments with task `valservice`. The score probe accepts `MODEL ORDER_TXT NC OUTPUT_CSV` for eight training images in probe order. Candidate inspection uses `MODEL ORDER_TXT REFERENCES PREDICTIONS OUTPUT_DIR` from a separate default prediction pass. All auxiliary records are separate from timed test measurements.

The measurements document one board and fixed image sequences. Repeating the program on another device or with independently trained weights can yield different values.
