#!/usr/bin/env bash
# Usage: run_batch.sh RUNTIME BINARY MODEL IMAGE_DIR NEW_OUTPUT EXPECTED_IMAGES LABELS_FILE CLASSES
set -Eeuo pipefail
[[ $# -eq 8 ]] || exit 2
RUNTIME=$(realpath "$1"); BIN=$(realpath "$2"); MODEL=$(realpath "$3")
IMAGES=$(realpath "$4"); OUT=$(realpath -m "$5"); EXPECTED=$6
LABELS=$(realpath "$7"); CLASSES=$8
[[ -x "$BIN" && -s "$MODEL" && -s "$LABELS" && ! -e "$OUT" ]]
[[ $(wc -l < "$LABELS") -eq "$CLASSES" ]]
count=$(find "$IMAGES" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' \) | wc -l)
[[ $count -eq "$EXPECTED" ]]
mkdir -p "$OUT"
sha256sum "$BIN" "$MODEL" "$LABELS" > "$OUT/model_binary_labels_sha256.txt"
export YOLO_LABELS="$LABELS"
cd "$RUNTIME"
"$BIN" "$MODEL" "$IMAGES" "$OUT/predictions" 2>&1 | tee "$OUT/batch.log"
[[ $(find "$OUT/predictions" -maxdepth 1 -type f -name '*.txt' | wc -l) -eq "$EXPECTED" ]]
date -Is > "$OUT/COMPLETE"
