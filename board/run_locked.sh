#!/usr/bin/env bash
# Usage: sudo bash run_locked.sh NEW_RESULT_DIR command [args...]
set -Eeuo pipefail
[[ $# -ge 2 && $EUID -eq 0 ]] || { echo 'Run with sudo; supply result directory and command' >&2; exit 2; }
OUT=$1; shift
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
CPU=/sys/devices/system/cpu/cpufreq/policy0
NPU=/sys/class/devfreq/fde40000.npu
DDR=/sys/class/devfreq/dmc
CPU_PREV=$(cat "$CPU/scaling_governor")
NPU_PREV=$(cat "$NPU/governor")
DDR_PREV=$(cat "$DDR/governor")
mkdir -p "$OUT"
snapshot() {
    date -Is
    for f in "$CPU/scaling_governor" "$CPU/scaling_cur_freq" "$NPU/governor" "$NPU/cur_freq" "$DDR/governor" "$DDR/cur_freq" /sys/class/thermal/thermal_zone*/temp; do
        printf '%s=' "$f"; cat "$f"
    done
}
restore() {
    rc=$?
    trap - EXIT
    snapshot > "$OUT/environment_before_restore.txt" || true
    printf '%s' "$CPU_PREV" > "$CPU/scaling_governor" || rc=1
    printf '%s' "$NPU_PREV" > "$NPU/governor" || rc=1
    printf '%s' "$DDR_PREV" > "$DDR/governor" || rc=1
    snapshot > "$OUT/environment_restored.txt" || rc=1
    exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
snapshot > "$OUT/environment_before.txt"
printf performance > "$CPU/scaling_governor"
printf performance > "$NPU/governor"
printf performance > "$DDR/governor"
sleep 2
snapshot > "$OUT/environment_locked.txt"
[[ $(cat "$CPU/scaling_cur_freq") -eq 1800000 ]] # kHz
[[ $(cat "$NPU/cur_freq") -eq 900000000 ]] # Hz
[[ $(cat "$DDR/cur_freq") -eq 1056000000 ]] # Hz
"$@"
date -Is > "$OUT/COMPLETE"
