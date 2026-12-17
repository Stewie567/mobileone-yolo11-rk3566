#!/usr/bin/env bash
set -euo pipefail
: "${ZOO_ROOT:=$HOME/rknn_model_zoo-main}"
dir=$(dirname "$(readlink -f "$0")")
cmake -S "$dir" -B build -DCMAKE_BUILD_TYPE=Release -DZOO_ROOT="$ZOO_ROOT"
cmake --build build --parallel 2
ldd build/sr_bench
sha256sum "$dir"/*.cc "$dir"/*.hpp "$dir"/CMakeLists.txt build/sr_bench "$ZOO_ROOT"/3rdparty/rknpu2/Linux/aarch64/librknnrt.so "$ZOO_ROOT"/3rdparty/rknpu2/include/rknn_api.h
