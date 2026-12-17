# Native RK3566 measurements

## Prerequisites

Use a dedicated working directory on a board you control. This benchmark was built for 64-bit Linux with Python 3, CMake, a C++17 compiler, OpenCV 4.6, OpenSSL libcrypto and the Rockchip runtime 2.3.2. The measured driver version was 0.9.8. Obtain the RKNN headers and the aarch64 runtime from Rockchip. Set `ZOO_ROOT` to the local RKNN Model Zoo tree containing `3rdparty/rknpu2`. The API header, driver, runtime and toolchain can affect results. The recorded digests identify the measured binaries.

The runner assumes the board exposes the CPU, NPU, DMC and thermal nodes defined in [run_matrix.py](../board/src/run_matrix.py). Inspect them before use. The ordinary account must already be permitted to set the three governors with noninteractive sudo. The script changes only those governors, restores the saved values in its cleanup handler and verifies the result. It stops on a clock deviation or a sampled temperature of 85 °C. Use a different directory and separate reporting for a different platform or configuration.

## Prepare one clean measurement directory

On the host, rebuild the datasets and the 16 models as described in [Reproduction](REPRODUCIBILITY.md). The benchmark uses decoded RGB frames. A single shuffled manifest fixes their order. The following commands create a private input archive. It contains source images and must stay on systems permitted to access them.

```sh
python src/stage_board.py
python src/stage_board.py --probe-images
```

Transfer the contents of `board/src/` to `src/` in the fresh board directory. Copy `board/score_probe.cc`, `board/score_probe.sh`, `board/layout_probe.cc`, `board/layout_probe.sh` and `smoke/v1/board/probe_images.tar` into the board directory itself. Transfer `protocol/matrix.csv` as `matrix.csv` and `board/image_pack.tar` as `image_pack.tar`. Use your authenticated connection with host-key checking, for example `scp board/image_pack.tar <USER>@<HOST>:<WORKDIR>/`, after substituting your own values. Confirm the host and target hashes before extracting.

Run from that board directory.

```sh
mkdir -p logs raw models data
export ZOO_ROOT=/path/to/rknn_model_zoo
bash src/build.sh
sha256sum build/sr_bench > binary.sha256
tar --keep-old-files -xf image_pack.tar
sha256sum -c image_pack.sha256
tar --keep-old-files -xf probe_images.tar
sha256sum -c smoke/v1/probe_images.sha256
```

Copy the new `binary.sha256` back to `board/binary.sha256` on the host. Keep compiler logs and all private model files outside Git. Package all accepted conversions from the host repository root.

```sh
python src/board_bundle.py modelsA belt_M_FP belt_M_Normal belt_M_MMSE belt_M_H1 belt_M_H2 belt_M_H3 belt_M_H4 belt_M_H5 belt_M_H6 belt_Y_FP belt_Y_Normal belt_Y_MMSE neu_M_Normal neu_M_MMSE neu_Y_Normal neu_Y_MMSE
```

Transfer `board/modelsA.tar` to the dedicated board directory. Check the archive and the embedded JSON against the two SHA-256 values printed by the host.

```sh
sha256sum modelsA.tar
tar --keep-old-files -xf modelsA.tar
sha256sum modelsA.json
cp modelsA.json expected.json
```

The runner validates the executable, matrix, selected RKNN models and input order. The default Hybrid passes also create private reference tensor dumps on the board. Size the storage accordingly. Use one benchmark process at a time.

## Training-image diagnostics

These controls use only fixed training probes. They change no clock settings. Execute them sequentially after the models are in place. The tests include intentionally incompatible input declarations. Keep the diagnostic error logs.

```sh
bash score_probe.sh build
bash score_probe.sh probesA belt_M_FP belt_M_Normal belt_M_MMSE belt_M_H1 belt_M_H2 belt_M_H3 belt_M_H4 belt_M_H5 belt_M_H6 belt_Y_FP belt_Y_Normal belt_Y_MMSE neu_M_Normal neu_M_MMSE neu_Y_Normal neu_Y_MMSE
bash layout_probe.sh > logs/layout.out 2>&1
```

Copy the directory `score/probesA` to `board/score/probesA` on the host. Copy `layout/layout.csv` to `board/layout.csv` and `logs/layout.out` to `logs/layout.out` in the host repository. Do not distribute raw images or binaries. Model hashes, byte counts, the operator table and raw tensor output hashes are audited independently of AP.

## Run and verify

Run the following jobs in order in Bash, with a new alphanumeric name for each batch. The packer reads the console log `logs/<name>.out` as well as the receipts under `logs/<name>/`. The foreground commands below keep that log and propagate an error from the runner. Check `complete.json` and `restored.json` after each job. For detached operation use `bash src/launch.sh` with the same runner arguments in place of the foreground command. The wrapper writes the log itself. Wait for completion and restoration before packing.

```sh
set -eo pipefail
python3 -u src/run_matrix.py verifiedA --phases predict check 2>&1 | tee logs/verifiedA.out
python3 src/pack.py verifiedA
```

Inspect `raw/check_*/checks.json` and the rescored results. The bound H6 route must match every original output and detection. The UINT8 NCHW route is a correctness diagnostic. Read runtime messages even on a successful exit. The measurements here used runtime 2.3.2 and driver 0.9.8. The check for the observed unsupported layout will flag different behavior on other builds for review. Process input, call, microbenchmark and replay jobs separately from the diagnostic work.

```sh
set -eo pipefail
python3 -u src/run_matrix.py timingA --phases call process micro input 2>&1 | tee logs/timingA.out
python3 src/pack.py timingA
python3 -u src/run_matrix.py replayA --phases stream 2>&1 | tee logs/replayA.out
python3 src/pack.py replayA
```

Inspect process status, the current run, the last command, saved governors and hashes before restarting an interrupted job. A different batch name with `--resume` rechecks completed runs, but its archive includes only runs executed under the new name. Preserve the original batch evidence and account for every run before extraction. Retain interrupted outputs separately before repeating the same affected condition. An interrupted machine that missed cleanup can use `python3 src/run_matrix.py <batch> --restore-only` on that device after checking its original receipt.

The packer prints an archive SHA-256. Transfer each `logs/<name>.tar.gz` to the host `board/` directory. Import in collection order on the host. Set the three shell variables to the corresponding printed digests.

```sh
python src/unpack_board.py verifiedA "${VERIFIEDA_SHA256:?supply the recorded digest}"
python src/unpack_board.py timingA "${TIMINGA_SHA256:?supply the recorded digest}"
python src/unpack_board.py replayA "${REPLAYA_SHA256:?supply the recorded digest}"
```

Each import checks the recorded software versions, sampled frequencies, restoration, complete frame order and accounting, file identities, timing boundaries and cross-run output fingerprints. The [measurement definitions](MEASURES.md) describe the denominators. Full detections and logs remain in the private working copy.

## Cross-check the RGB inputs

The [device pixel check](../board/pixel_check.cc) reads the same three manifests as the benchmark. It records the SHA-256 of each contiguous RGB array after decoding and after resizing to 640 × 640 with linear interpolation. The conveyor inputs already have that size. The steel inputs start at 200 × 200. The check uses CPU processing alone and does not enter any timing interval.

With the build and image package in place, copy `board/pixel_check.cc` and `board/pixel_check.sh` to the device working directory alongside `src`. Run `bash pixel_check.sh` there once. Compare the OpenCV library hashes for both executables in `rgb_checks/attestation.txt` and transfer `rgb_checks/digests.csv` to `board/rgb_digests.csv` in the new private host directory. For a new run, first generate the board, model and node records as described in [the extraction steps](REPRODUCIBILITY.md). Then use the third command. The first two commands below operate on the published records.

```sh
python src/check_pixels.py
python src/check_pixels.py --materialized
python src/check_pixels.py --materialized --device board/rgb_digests.csv
```

The first command checks the records and their order without images. The others use the training environment after [rebuilding the data](DATA.md). They recompute the pixel digests and compare them against the [recorded device digests](../records/board/rgb_digests.csv) or the new file. They also check the converter inputs against the two calibration sets and the 35 diagnostic images. The digests refer to RGB bytes before numerical normalization. A discrepancy identifies the stage and row for inspection.
