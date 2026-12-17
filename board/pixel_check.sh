#!/usr/bin/env bash
set -euo pipefail
exec 8>board.lock
flock -n 8
umask 077
mkdir rgb_checks
log="rgb_checks/attestation.txt"
exec >"$log" 2>&1
date -u
sha256sum pixel_check.cc pixel_check.sh src/experiment.cc src/engine.hpp build/sr_bench
g++ -Wall -Wextra -pedantic -O2 -std=c++17 -o rgb_checks/pixel_check pixel_check.cc \
  -I/usr/include/opencv4 -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -l:libcrypto.so.3
sha256sum rgb_checks/pixel_check data/{belt_test,neu_test,neu_val}/order.txt
for exe in build/sr_bench rgb_checks/pixel_check; do
  ldd "$exe" | awk '/libopencv_(core|imgcodecs|imgproc)[.]/ {print $3}' | sort | xargs -r sha256sum | cut -c 1-64
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 rgb_checks/pixel_check data/{belt_test,neu_test,neu_val}/order.txt > rgb_checks/digests.csv
sha256sum rgb_checks/digests.csv
wc -l rgb_checks/digests.csv
date -u
echo COMPLETE
