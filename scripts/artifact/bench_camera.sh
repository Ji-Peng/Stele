#!/usr/bin/env bash
# Portable 4-core pinned camera-envelope benchmark for Stele's streaming Ajtai signer.
#
# Runs camera_bench pinned to 4 CPU cores (default: 4 cores of one L3 domain in the affinity) twice:
#   1. Default hardware AES path (AES-CE on ARMv8 / AES-NI on x86-64) -> camera${LOG_TAG}_aesce.log
#   2. Portable software AES fallback (STELE_NO_AES_CE=1)             -> camera${LOG_TAG}_no_aesce.log
# Captures CPU frequency (scaling_cur_freq), perf stat hardware counters (cycles,
# instructions, task-clock) when available, and /usr/bin/time -v peak RSS.
#
# Usage:
#   bash scripts/artifact/bench_camera.sh
#   CPUS=0-3 CAM_MP=30 BENCH_REPS=5 bash scripts/artifact/bench_camera.sh
#   CAM_MP=12 LOG_TAG=_12mp CAM_SKIP_SLOW=1 SKIP_BUILD=1 bash scripts/artifact/bench_camera.sh
# LOG_TAG (default empty) is inserted into the log names; SKIP_BUILD=1 reuses a camera_bench
# binary already built in CARGO_TARGET_DIR (or target/); CAM_SKIP_SLOW=1 skips the streaming
# signer timing rows (its working memory is still printed).
set -euo pipefail

CRATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$CRATE_ROOT"

# Default: 4 physical cores of one L3 domain in the current affinity, one thread each.
CPUS="${CPUS:-$(bash tools/ccd_pin.sh --smt off --print 4 2>/dev/null | tail -n 1)}"
CPUS="${CPUS:-0-3}"
CAM_MP="${CAM_MP:-30}"
CAM_THREADS="${CAM_THREADS:-4}"
BENCH_REPS="${BENCH_REPS:-5}"
GH_KAPPA="${GH_KAPPA:-12}"
GH_KAPPA2="${GH_KAPPA2:-5}"
CAM_SKIP_SLOW="${CAM_SKIP_SLOW:-}"
OUT_DIR="${OUT_DIR:-$CRATE_ROOT/results/raw}"
LOG_TAG="${LOG_TAG:-}"
SKIP_BUILD="${SKIP_BUILD:-0}"

ARCH="$(uname -m)"
if [ -z "${TIER:-}" ]; then
  if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
    TIER="arm"
  else
    TIER="native"
  fi
fi

case "$TIER" in
  arm)    CAM_RUSTFLAGS="${ARM_RUSTFLAGS:--C target-cpu=native}" ;;
  avx2)   CAM_RUSTFLAGS="-C target-cpu=x86-64-v3 -C target-feature=+aes,+pclmulqdq,+vpclmulqdq,+vaes,+bmi1,+bmi2,+adx" ;;
  # Generic x86-64-v4 plus extensions: target-cpu=native resolves to znver4/znver5 on AMD Zen 4/5,
  # where LLVM's scheduling model crashes (SIGILL) on the NTT MAC kernel.
  avx512) CAM_RUSTFLAGS="${AVX512_RUSTFLAGS:--C target-cpu=x86-64-v4 -C target-feature=+avx512ifma,+avx512vbmi,+avx512vbmi2,+vaes,+vpclmulqdq,+gfni,+avx512vnni,+avx512bitalg,+avx512vpopcntdq,+adx,+aes,+sha,+bmi1,+bmi2}" ;;
  native) CAM_RUSTFLAGS="-C target-cpu=native" ;;
  *)      echo "bench_camera.sh: unsupported TIER='$TIER'" >&2; exit 2 ;;
esac

mkdir -p "$OUT_DIR"

if [ "$SKIP_BUILD" = "0" ]; then
  echo "[1/3] Building camera_bench (--release --locked, RUSTFLAGS=\"$CAM_RUSTFLAGS\")..."
  RUSTFLAGS="$CAM_RUSTFLAGS" cargo build --release --locked --bin camera_bench
fi

BINP="${CARGO_TARGET_DIR:-$CRATE_ROOT/target}/release/camera_bench"
FIRST_CPU="${CPUS%%[-,]*}"
FREQ_FILE="/sys/devices/system/cpu/cpu${FIRST_CPU}/cpufreq/scaling_cur_freq"

read_freq_khz() {
  if [ -r "$FREQ_FILE" ]; then
    cat "$FREQ_FILE" 2>/dev/null || echo "NA"
  else
    echo "NA"
  fi
}

can_perf() {
  if ! command -v perf >/dev/null 2>&1; then
    return 1
  fi
  perf stat -e cycles,instructions,task-clock true >/dev/null 2>&1
}

HAS_PERF=0
if can_perf; then
  HAS_PERF=1
fi

run_one() {
  local label="$1"
  local no_ce="$2"
  local log="$3"

  {
    echo "== provenance =="
    echo "label=${label} no_aes_ce=${no_ce} tier=${TIER} arch=${ARCH} kernel=$(uname -r)"
    echo "cpus=${CPUS} cam_mp=${CAM_MP} cam_threads=${CAM_THREADS} reps=${BENCH_REPS}"
    echo "rustc=$(rustc -V 2>/dev/null || echo unknown)"
    if command -v lscpu >/dev/null 2>&1; then
      lscpu | grep -E '^(Model name|Architecture|CPU\(s\)|CPU max MHz|Flags):' || true
    fi
    echo "scaling_cur_freq_before_khz=$(read_freq_khz)"
    echo "== run =="
  } >"$log"

  local -a cmd=()
  if command -v taskset >/dev/null 2>&1; then
    cmd+=(taskset -c "$CPUS")
  fi
  if [ -x /usr/bin/time ]; then
    cmd+=(/usr/bin/time -v)
  fi
  if [ "$HAS_PERF" = "1" ]; then
    cmd+=(perf stat -e cycles,instructions,task-clock)
  else
    echo "NO_PERF" >>"$log"
  fi
  cmd+=("$BINP")

  local -a env_args=(
    "CAM_MP=${CAM_MP}"
    "CAM_THREADS=${CAM_THREADS}"
    "BENCH_REPS=${BENCH_REPS}"
    "GH_KAPPA=${GH_KAPPA}"
    "GH_KAPPA2=${GH_KAPPA2}"
  )
  if [ -n "$CAM_SKIP_SLOW" ]; then
    env_args+=("CAM_SKIP_SLOW=${CAM_SKIP_SLOW}")
  fi
  if [ "$no_ce" = "1" ]; then
    env_args+=("STELE_NO_AES_CE=1")
  fi

  env "${env_args[@]}" "${cmd[@]}" >>"$log" 2>&1

  {
    echo "== post =="
    echo "scaling_cur_freq_after_khz=$(read_freq_khz)"
  } >>"$log"
}

echo "[2/3] Running camera_bench (AES-CE enabled, CPUS=$CPUS)..."
run_one "aesce" "0" "$OUT_DIR/camera${LOG_TAG}_aesce.log"

echo "[3/3] Running camera_bench (STELE_NO_AES_CE=1 portable fallback, CPUS=$CPUS)..."
run_one "no_aesce" "1" "$OUT_DIR/camera${LOG_TAG}_no_aesce.log"

echo "Camera logs written:"
echo "  - $OUT_DIR/camera${LOG_TAG}_aesce.log"
echo "  - $OUT_DIR/camera${LOG_TAG}_no_aesce.log"
echo "Next (collect CSV): python3 scripts/artifact/collect_camera.py --results results/csv/camera-results.csv --signer results/csv/camera-signer.csv $OUT_DIR/camera${LOG_TAG}_aesce.log $OUT_DIR/camera${LOG_TAG}_no_aesce.log"
echo "Optional (A35 proxy projection): python3 scripts/artifact/project_camera.py --log $OUT_DIR/camera${LOG_TAG}_aesce.log --log-no-ce $OUT_DIR/camera${LOG_TAG}_no_aesce.log"
