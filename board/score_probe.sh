#!/usr/bin/env bash
set -euo pipefail
: "${ZOO_ROOT:=$HOME/rknn_model_zoo-main}"
exec 8>board.lock
flock -n 8
mkdir -p score
if [[ $1 == build ]]; then
  g++ -Wall -Wextra -O2 -std=c++17 -o score/score_probe score_probe.cc -I"$ZOO_ROOT"/3rdparty/rknpu2/include -I/usr/include/opencv4 \
     -L"$ZOO_ROOT"/3rdparty/rknpu2/Linux/aarch64 -Wl,-rpath,"$ZOO_ROOT"/3rdparty/rknpu2/Linux/aarch64 -lrknnrt -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -l:libcrypto.so.3
  sha256sum score_probe.cc src/engine.hpp src/decoder.hpp score/score_probe
  exit
fi
name=$1
[[ "$name" =~ ^[a-zA-Z0-9]+$ ]]
shift
dest="score/$name"
mkdir "$dest"
echo "Probe version and commands" > "$dest/run.txt"
date -u >> "$dest/run.txt"
sha256sum score_probe.cc score_probe.sh src/engine.hpp src/decoder.hpp score/score_probe >> "$dest/run.txt"
for model in "$@"; do
  [[ "$model" =~ ^(belt|neu)_[MY]_(FP|H[1-6]|Normal|MMSE)$ ]]
  ds="$(echo "$model" | cut -d_ -f1)"
  classes=4
  if [[ $ds == neu ]];then classes=6;fi
  order="smoke/v1/data/$(printf '%s_train' "$ds")/order.txt"
  sha256sum "models/$model.rknn" "$order" >> "$dest/run.txt"
  printf 'score/score_probe models/%s.rknn %s %s %s/%s.csv\n' "$model" "$order" "$classes" "$dest" "$model" >> "$dest/run.txt"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 score/score_probe "models/$model.rknn" "$order" "$classes" "$dest/$model.csv" > "$dest/$model.log"
  sha256sum "$dest/$model.csv" | tee -a "$dest/run.txt"
done
date -u >> "$dest/run.txt"
sha256sum "$dest/run.txt"
