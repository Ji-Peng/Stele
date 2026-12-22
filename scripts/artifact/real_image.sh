#!/usr/bin/env bash
# End-to-end Stele pipeline on a real camera JPEG.
#
# 1. Decodes the JPEG with the canonical decoder (libjpeg-turbo 3.0.4 `djpeg`, integer islow
#    IDCT, default fancy 4:2:0 / 4:2:2 upsampling) into a binary PPM: these RGB bytes are the
#    frame the camera commits to.
# 2. For every requested edit and mode, runs `compress_bench` on that frame: camera commitment and
#    ML-DSA-65 signature, clear edit, proof, verification under the profile the verifier derives
#    from the public statement, and a lossless PPM/PGM of the verified edited image.
# 3. With COMPARE_PRNG=1, repeats each configuration on a pseudo-random frame of the same
#    geometry and profile, to show whether prover time depends on the pixel values.
#
# Usage:
#   bash scripts/artifact/real_image.sh <input.jpg> [more.jpg ...]
# Environment:
#   EDITS="crop gray redact blur"   edits to run (also: crop_redact downscale2x resize)
#   MODES="0 1"                     0 = non-ZK, 1 = ZK
#   THREADS=16 BENCH_REPS=5         worker threads and timed repetitions (1 warm-up)
#   PIN_CORES=8                     optional: pin each run to N cores of one L3 domain
#   COMPARE_PRNG=1                  also run the pseudo-random frame of the same geometry
#   OUT_DIR=results/real_image      decoded frames, edited images, logs, summary.csv
#   DJPEG=/path/to/djpeg            libjpeg-turbo 3.0.4 djpeg (built into ~/.cache when unset)
#   BIN=/path/to/compress_bench     prebuilt binary (built with cargo when unset)
#
# User-supplied input images are never copied into the repository; pass their paths as arguments
# (the five public C2PA captures of Table tab:real ship in corpus/real/). Outputs go to OUT_DIR,
# which is outside version control.
set -euo pipefail

CRATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EDITS="${EDITS:-crop gray redact blur}"
MODES="${MODES:-0 1}"
THREADS="${THREADS:-$(nproc 2>/dev/null || echo 4)}"
BENCH_REPS="${BENCH_REPS:-5}"
COMPARE_PRNG="${COMPARE_PRNG:-1}"
OUT_DIR="${OUT_DIR:-$CRATE_ROOT/results/real_image}"
PIN_CORES="${PIN_CORES:-}"
LJT_VERSION=3.0.4

[ $# -ge 1 ] || { sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
mkdir -p "$OUT_DIR"

if [ -z "${DJPEG:-}" ]; then
  LJT_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/stele-libjpeg-turbo-$LJT_VERSION-$(uname -m)"
  DJPEG="$LJT_DIR/build/djpeg-static"
  if [ ! -x "$DJPEG" ]; then
    echo "[real_image] building libjpeg-turbo $LJT_VERSION in $LJT_DIR" >&2
    mkdir -p "$LJT_DIR"
    [ -d "$LJT_DIR/src" ] || git clone -q --depth 1 --branch "$LJT_VERSION" \
      https://github.com/libjpeg-turbo/libjpeg-turbo.git "$LJT_DIR/src"
    mkdir -p "$LJT_DIR/build"
    (cd "$LJT_DIR/build" && cmake -G"Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=0 \
      ../src >/dev/null && make -j"$THREADS" djpeg-static >/dev/null)
  fi
fi
"$DJPEG" -version 2>&1 | head -1 | sed 's/^/[real_image] djpeg: /' >&2

if [ -z "${BIN:-}" ]; then
  (cd "$CRATE_ROOT" && cargo build --release --locked --bin compress_bench >&2)
  BIN="${CARGO_TARGET_DIR:-$CRATE_ROOT/target}/release/compress_bench"
fi

PIN=()
if [ -n "$PIN_CORES" ]; then
  PIN=(bash "$CRATE_ROOT/tools/ccd_pin.sh" --smt "${PIN_SMT:-on}" "$PIN_CORES" --)
fi

SUMMARY="$OUT_DIR/summary.csv"
[ -s "$SUMMARY" ] || echo "image,width,height,edit,zk,input,profile,camera,decode_s,profile_derive_s,stmt_profile_s,commit_s,sign_s,apply_s,prove_s,prove_min_s,prove_max_s,verify_s,verify_vk_1t_s,vk_bytes,proof_bytes,verified,peak_rss_bytes,output,output_sha256" > "$SUMMARY"

field() { tr ' ' '\n' <<<"$1" | sed -n "s/^$2=//p" | head -1; }

for JPG in "$@"; do
  NAME="$(basename "${JPG%.*}")"
  PPM="$OUT_DIR/$NAME.ppm"
  # Median of 3 single-threaded decodes; the decoded bytes are identical across runs.
  DEC=()
  for _ in 1 2 3; do
    T0=$(date +%s.%N)
    "$DJPEG" -dct int -ppm -outfile "$PPM" "$JPG"
    T1=$(date +%s.%N)
    DEC+=("$(awk -v t0="$T0" -v t1="$T1" 'BEGIN { printf "%.6f", t1 - t0 }')")
  done
  DECODE_S=$(printf '%s\n' "${DEC[@]}" | sort -g | sed -n 2p)
  read -r W H < <(head -c 64 "$PPM" | tr '\n' ' ' | awk '{print $2, $3}')
  echo "[real_image] $NAME: ${W}x${H} decoded in ${DECODE_S}s (sha256 $(sha256sum "$PPM" | cut -c1-16))" >&2
  for EDIT in $EDITS; do
    for ZK in $MODES; do
      SOURCES="file"
      [ "$COMPARE_PRNG" = 1 ] && SOURCES="file prng"
      for SRC in $SOURCES; do
        EXT=ppm; [ "$EDIT" = gray ] && EXT=pgm
        OUT_IMG="$OUT_DIR/$NAME-$EDIT-zk$ZK.$EXT"
        LOG="$OUT_DIR/$NAME-$EDIT-zk$ZK-$SRC.log"
        ENVV=(E2E_EDIT="$EDIT" E2E_ZK="$ZK" E2E_PROFILE=derived E2E_THREADS="$THREADS" BENCH_REPS="$BENCH_REPS" E2E_W="$W" E2E_H="$H")
        if [ "$SRC" = file ]; then
          ENVV+=(E2E_INPUT="$PPM" E2E_OUTPUT="$OUT_IMG")
        else
          ENVV+=(E2E_INPUT= E2E_OUTPUT=)
        fi
        env "${ENVV[@]}" "${PIN[@]}" /usr/bin/time -v "$BIN" >"$LOG.csv" 2>"$LOG" || {
          echo "[real_image] FAILED $NAME $EDIT zk=$ZK $SRC (see $LOG)" >&2; continue; }
        S="$(grep '^PIPELINE_SUMMARY' "$LOG" | tail -1)"
        RSS_KB="$(sed -n 's/.*Maximum resident set size (kbytes): //p' "$LOG")"
        OSHA=""; OUTP=""
        if [ "$SRC" = file ]; then OUTP="$(basename "$OUT_IMG")"; OSHA="$(sha256sum "$OUT_IMG" | cut -d' ' -f1)"; fi
        echo "$NAME,$W,$H,$EDIT,$ZK,$SRC,$(field "$S" profile),$(field "$S" camera),$DECODE_S,$(field "$S" profile_derive_s),$(field "$S" stmt_profile_s),$(field "$S" commit_s),$(field "$S" sign_s),$(field "$S" apply_s),$(field "$S" prove_s),$(field "$S" prove_min_s),$(field "$S" prove_max_s),$(field "$S" verify_s),$(field "$S" verify_vk_1t_s),$(field "$S" vk_bytes),$(field "$S" proof_bytes),$(field "$S" verified),$(( ${RSS_KB:-0} * 1024 )),$OUTP,$OSHA" >> "$SUMMARY"
        echo "[real_image] $NAME $EDIT zk=$ZK $SRC prove=$(field "$S" prove_s)s verify=$(field "$S" verify_s)s bytes=$(field "$S" proof_bytes) verified=$(field "$S" verified)" >&2
      done
    done
  done
done
echo "[real_image] summary: $SUMMARY" >&2
