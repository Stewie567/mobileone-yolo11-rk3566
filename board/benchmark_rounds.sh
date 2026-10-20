#!/usr/bin/env bash
# Run inside run_locked.sh. Usage: benchmark_rounds.sh BINARY MODEL_LIST OUTPUT_DIR
# MODEL_LIST contains one absolute RKNN path per line, no blank lines.
set -Eeuo pipefail
[[ $# -eq 3 ]] || exit 2
BIN=$(realpath "$1"); LIST=$(realpath "$2"); OUT=$(realpath "$3")
[[ -x "$BIN" && -f "$LIST" && -d "$OUT" ]]
mapfile -t MODELS < "$LIST"
[[ ${#MODELS[@]} -gt 0 ]]
declare -A SEEN
for model in "${MODELS[@]}"; do
    [[ "$model" = /* && -s "$model" && "$model" != *$'\r'* ]]
    stem=$(basename "$model" .rknn)
    [[ ! ${SEEN[$stem]+yes} ]]; SEEN[$stem]=1
done
mkdir "$OUT/benchmarks"
sha256sum "$BIN" "${MODELS[@]}" > "$OUT/model_binary_sha256.txt"
freq_check() {
    [[ $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq) -eq 1800000 ]]
    [[ $(cat /sys/class/devfreq/fde40000.npu/cur_freq) -eq 900000000 ]]
    [[ $(cat /sys/class/devfreq/dmc/cur_freq) -eq 1056000000 ]]
}
run() {
    local model=$1 round=$2 stem
    stem=$(basename "$model" .rknn)
    freq_check
    "$BIN" "$model" 200 20 2>&1 | tee "$OUT/benchmarks/${stem}_run${round}.log"
    freq_check
}
for model in "${MODELS[@]}"; do run "$model" 1; done
for ((i=${#MODELS[@]}-1; i>=0; i--)); do run "${MODELS[$i]}" 2; done
for ((i=0; i<${#MODELS[@]}; i++)); do run "${MODELS[$(((i+1)%${#MODELS[@]}))]}" 3; done
