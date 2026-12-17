#!/usr/bin/env bash
set -euo pipefail
: "${ZOO_ROOT:=$HOME/rknn_model_zoo-main}"
exec 8>board.lock
flock -n 8
model=models/belt_M_H6.rknn
order=smoke/v1/data/belt_train/order.txt
dst=layout
mkdir "$dst"
g++ -Wall -Wextra -O2 -std=c++17 -o "$dst/layout_probe" layout_probe.cc -I"$ZOO_ROOT"/3rdparty/rknpu2/include -I/usr/include/opencv4 \
  -L"$ZOO_ROOT"/3rdparty/rknpu2/Linux/aarch64 -Wl,-rpath,"$ZOO_ROOT"/3rdparty/rknpu2/Linux/aarch64 -lrknnrt -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -l:libcrypto.so.3
date -u
sha256sum "$dst/layout_probe" layout_probe.cc layout_probe.sh src/decoder.hpp src/engine.hpp "$model" "$order"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$dst/layout_probe" "$model" "$order" "$dst/layout.csv" > "$dst/probe.log"
sha256sum "$dst/layout.csv" "$dst/probe.log"
date -u
