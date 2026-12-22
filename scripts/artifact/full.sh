#!/usr/bin/env bash
# Portable full benchmark runner for Stele (any Linux host; no Slurm required).
#
# Runs every editor configuration the paper reports: 7 edits (crop, gray, blur, resize, redact,
# crop_redact, downscale2x) x {non-ZK, ZK} x {3, 12, 30} MP, at the paper's headline thread count
# (8 physical cores and their SMT siblings in one L3 domain = 16 threads), with medians of
# BENCH_REPS timed runs after 1 warm-up (inside compress_bench) and peak RSS from /usr/bin/time -v.
# Then the camera signer (12 and 30 MP, AES CE and the portable AES fallback), the ML-DSA-65
# micro-benchmark, and optionally the real-image pipeline on a user-supplied JPEG.
#
# Post-processing regenerates the paper's editor tables from this run:
#   results/csv/editor-results.csv    scripts/artifact/collect_results.py (reference format)
#   results/csv/proof-breakdown.csv   scripts/artifact/proof_breakdown.py
#   results/csv/camera-*.csv          scripts/artifact/collect_camera.py
#   results/paper/                    scripts/artifact/make_paper_numbers.py with this run in place
#                                     of the headline AVX-512 (or, for TIER=avx2, AVX2) rows
#   check_expected.py                 proof sizes and non-ZK digests against bench/reference/
#
# Usage:
#   bash scripts/artifact/full.sh                                   # full matrix, auto tier
#   TIER=avx2 bash scripts/artifact/full.sh                         # AVX2 tier
#   EDITS="crop downscale2x" PROFILES="12mp" BENCH_REPS=1 bash scripts/artifact/full.sh   # reduced
#   REAL_JPEG=/path/to/capture.jpg bash scripts/artifact/full.sh    # adds the real-image pipeline
# Environment (or the matching --flag):
#   TIER=avx512|avx2|native|arm   ISA build (default: arm on aarch64, avx512 if the CPU has
#                                 avx512f, else avx2)
#   PIN_CORES=8                   physical cores per run, pinned inside one L3 domain with
#                                 tools/ccd_pin.sh (0 = no pinning; default 8, or all cores if fewer)
#   SMT=on|off                    use the SMT siblings of the pinned cores (default on; ARM: off)
#   THREADS                       worker threads (default: number of pinned CPUs, else nproc)
#   BENCH_REPS=5                  timed repetitions after one warm-up
#   PROFILES="3mp 12mp 30mp"  EDITS="crop gray blur resize redact crop_redact downscale2x"
#   MODES="0 1"                   0 = non-ZK, 1 = ZK (lists: spaces or commas)
#   CAMERA_MPS="12 30"  CAMERA_CPUS   camera signer sizes and its 4 pinned CPUs (default: 4 cores
#                                 of one L3 domain in the current affinity, one thread each)
#   SKIP_CAMERA=1  SKIP_MICRO=1  POSTPROCESS=0
#   REAL_JPEG=<file.jpg>          real-image pipeline (scripts/artifact/real_image.sh) on that file
#   OUT_DIR=results/raw  CSV_DIR=results/csv  PAPER_DIR=results/paper
set -uo pipefail

CRATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$CRATE_ROOT"

ARCH="$(uname -m)"
NCPU="$(nproc 2>/dev/null || echo 4)"
if [ -z "${TIER:-}" ]; then
  if [ "$ARCH" = aarch64 ] || [ "$ARCH" = arm64 ]; then TIER=arm
  elif grep -qw avx512f /proc/cpuinfo 2>/dev/null; then TIER=avx512
  else TIER=avx2; fi
fi
BENCH_REPS="${BENCH_REPS:-5}"
PROFILES="${PROFILES:-3mp 12mp 30mp}"
EDITS="${EDITS:-crop gray blur resize redact crop_redact downscale2x}"
MODES="${MODES:-0 1}"
PIN_CORES="${PIN_CORES:-8}"
SMT="${SMT:-}"
THREADS="${THREADS:-}"
CAMERA_MPS="${CAMERA_MPS:-12 30}"
CAMERA_CPUS="${CAMERA_CPUS:-}"
SKIP_MICRO="${SKIP_MICRO:-0}"
SKIP_CAMERA="${SKIP_CAMERA:-0}"
POSTPROCESS="${POSTPROCESS:-1}"
REAL_JPEG="${REAL_JPEG:-}"
OUT_DIR="${OUT_DIR:-$CRATE_ROOT/results/raw}"
CSV_DIR="${CSV_DIR:-$CRATE_ROOT/results/csv}"
PAPER_DIR="${PAPER_DIR:-$CRATE_ROOT/results/paper}"

usage() {
  sed -n '2,37p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --tier) TIER="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --reps) BENCH_REPS="$2"; shift 2 ;;
    --pin-cores) PIN_CORES="$2"; shift 2 ;;
    --smt) SMT="$2"; shift 2 ;;
    --profiles) PROFILES="$2"; shift 2 ;;
    --edits) EDITS="$2"; shift 2 ;;
    --modes) MODES="$2"; shift 2 ;;
    --real-jpeg) REAL_JPEG="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --skip-micro) SKIP_MICRO=1; shift ;;
    --skip-camera) SKIP_CAMERA=1; shift ;;
    --no-postprocess) POSTPROCESS=0; shift ;;
    -h|--help) usage 0 ;;
    *) echo "full.sh: unknown argument: $1" >&2; usage 2 ;;
  esac
done

# Lists may be separated by spaces or commas.
PROFILES="${PROFILES//,/ }"; EDITS="${EDITS//,/ }"; MODES="${MODES//,/ }"; CAMERA_MPS="${CAMERA_MPS//,/ }"

TIER_ENV=()
case "$TIER" in
  avx2)
    TIER_RUSTFLAGS="-C target-cpu=x86-64-v3 -C target-feature=+aes,+pclmulqdq,+vpclmulqdq,+vaes,+bmi1,+bmi2,+adx"
    # The x86-64-v3 build compiles the AVX-512 kernels out; the runtime gate is a second guard.
    TIER_ENV=(STELE_NO_AVX512=1)
    ;;
  avx512)
    # Generic x86-64-v4 plus explicit extensions; target-cpu=native resolves to znver4/znver5 on
    # AMD Zen 4/5, where LLVM's scheduling model crashes (SIGILL) on the NTT MAC kernel.
    TIER_RUSTFLAGS="${AVX512_RUSTFLAGS:--C target-cpu=x86-64-v4 -C target-feature=+avx512ifma,+avx512vbmi,+avx512vbmi2,+vaes,+vpclmulqdq,+gfni,+avx512vnni,+avx512bitalg,+avx512vpopcntdq,+adx,+aes,+sha,+bmi1,+bmi2}"
    grep -qw avx512f /proc/cpuinfo 2>/dev/null || echo "full.sh: WARN: TIER=avx512 but the CPU reports no avx512f" >&2
    ;;
  native) TIER_RUSTFLAGS="-C target-cpu=native" ;;   # on AMD Zen 4/5 use TIER=avx512 (see above)
  arm) TIER_RUSTFLAGS="${ARM_RUSTFLAGS:--C target-cpu=neoverse-n1}" ;;
  *) echo "full.sh: unsupported TIER='$TIER' (expected avx2 | avx512 | native | arm)" >&2; exit 2 ;;
esac
if [ -z "$SMT" ]; then
  if [ "$TIER" = arm ]; then SMT=off; else SMT=on; fi
fi

# Placement: N physical cores of one L3 domain (and their SMT siblings), as in the paper.
PIN_PREFIX=()
if [ "$PIN_CORES" != 0 ]; then
  CORES_AVAIL=$(python3 -I -c 'import os
cores = set()
for c in os.sched_getaffinity(0):
    try:
        cores.add(open(f"/sys/devices/system/cpu/cpu{c}/topology/core_id").read() + open(f"/sys/devices/system/cpu/cpu{c}/topology/physical_package_id").read())
    except OSError:
        cores.add(str(c))
print(len(cores))')
  if [ "$CORES_AVAIL" -lt "$PIN_CORES" ]; then
    echo "full.sh: only $CORES_AVAIL physical cores available; pinning to $CORES_AVAIL instead of $PIN_CORES" >&2
    PIN_CORES=$CORES_AVAIL
  fi
  PIN_CPUS=$(bash tools/ccd_pin.sh --smt "$SMT" --print "$PIN_CORES" 2>/dev/null | tail -n 1)
  PIN_INFO=$(bash tools/ccd_pin.sh --smt "$SMT" --print "$PIN_CORES" 2>&1 >/dev/null | tail -n 1)
  if [ -n "$PIN_CPUS" ] && command -v taskset >/dev/null 2>&1; then
    PIN_PREFIX=(taskset -c "$PIN_CPUS")
    N_PIN=$(python3 -I -c 'import sys
n = 0
for p in sys.argv[1].split(","):
    a, _, b = p.partition("-")
    n += int(b or a) - int(a) + 1
print(n)' "$PIN_CPUS")
    THREADS="${THREADS:-$N_PIN}"
  else
    echo "full.sh: WARN: no CPU list from tools/ccd_pin.sh or no taskset; running unpinned" >&2
  fi
fi
THREADS="${THREADS:-$NCPU}"
if [ -z "$CAMERA_CPUS" ]; then
  CAMERA_CPUS=$(bash tools/ccd_pin.sh --smt off --print 4 2>/dev/null | tail -n 1)
  CAMERA_CPUS="${CAMERA_CPUS:-0-3}"
fi

mkdir -p "$OUT_DIR" "$CSV_DIR"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$CRATE_ROOT/target/full-$TIER}"
BIN_DIR="$CARGO_TARGET_DIR/release"
FAILS=0
T_START=$(date +%s)

write_provenance() {
  {
    echo "# host_provenance stele_tier=${TIER} threads=${THREADS} pin_cores=${PIN_CORES} smt=${SMT} cpus=${PIN_CPUS:-all} reps=${BENCH_REPS} rustflags=\"${TIER_RUSTFLAGS}\""
    echo "# arch=$(uname -m) kernel=$(uname -r) nproc=${NCPU}"
    echo "# rustc=$(rustc -V 2>/dev/null || echo unknown)"
    echo "# ${PIN_INFO:-ccd_pin: unpinned}"
    if command -v lscpu >/dev/null 2>&1; then
      lscpu | grep -E '^(Model name|Architecture|CPU\(s\)|Thread\(s\) per core|CPU max MHz|Flags):' | sed 's/^/# lscpu: /' || true
    fi
    if [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
      echo "# scaling_governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true)"
    fi
  } >"$1"
}

echo "=== Stele full benchmark suite ==="
echo "TIER=$TIER THREADS=$THREADS PIN_CORES=$PIN_CORES SMT=$SMT CPUS=${PIN_CPUS:-all} BENCH_REPS=$BENCH_REPS"
echo "PROFILES=\"$PROFILES\" EDITS=\"$EDITS\" MODES=\"$MODES\" OUT_DIR=$OUT_DIR"
write_provenance "$OUT_DIR/provenance_${TIER}.txt"

echo "[1/5] Building release binaries (--locked, TIER=$TIER)..."
if ! RUSTFLAGS="$TIER_RUSTFLAGS" cargo build --release --locked \
    --bin compress_bench --bin bench --bin camera_bench 2>&1 | tail -n 3; then
  echo "full.sh: build failed" >&2; exit 1
fi
[ -x "$BIN_DIR/compress_bench" ] || { echo "full.sh: build failed (no $BIN_DIR/compress_bench)" >&2; exit 1; }

echo "[2/5] Editor benchmarks (compress_bench)..."
for prof in $PROFILES; do
  case "$prof" in 3mp|12mp|30mp) ;; *) echo "full.sh: unknown profile '$prof' (3mp | 12mp | 30mp)" >&2; exit 2 ;; esac
  for edit in $EDITS; do
    for zk in $MODES; do
      mode=$([ "$zk" = 1 ] && echo zk || echo nonzk)
      LOG="$OUT_DIR/compress_${prof}_${edit}_${mode}_${TIER}.log"
      t0=$(date +%s)
      write_provenance "$LOG"
      # Canonical geometry and edit parameters of the registered profile; STELE_BENCH_DIGEST=1
      # signs deterministically so that non-ZK proofs are byte-reproducible (digest checked).
      if env "${TIER_ENV[@]}" E2E_PROFILE="hc$prof" E2E_EDIT="$edit" E2E_ZK="$zk" \
          E2E_THREADS="$THREADS" BENCH_REPS="$BENCH_REPS" STELE_BENCH_DIGEST=1 \
          "${PIN_PREFIX[@]}" /usr/bin/time -v "$BIN_DIR/compress_bench" >>"$LOG" 2>&1; then
        st=ok
      else
        st=FAILED; FAILS=$((FAILS + 1))
      fi
      prove=$(awk -F, '/^edit,camera_profile,/{h=1; for (i=1;i<=NF;i++) c[$i]=i; next} h&&NF>10{print $c["prove_s"]; exit}' "$LOG")
      printf '  %-5s %-12s %-6s prove=%-8s %s (%d s)\n' "$prof" "$edit" "$mode" "${prove:-?}" "$st" $(( $(date +%s) - t0 ))
    done
  done
done

if [ "$SKIP_CAMERA" = 0 ]; then
  echo "[3/5] Camera signer (bench_camera.sh, CPUs $CAMERA_CPUS; AES CE and portable AES)..."
  for mp in $CAMERA_MPS; do
    if ! TIER="$TIER" ARM_RUSTFLAGS="$TIER_RUSTFLAGS" AVX512_RUSTFLAGS="$TIER_RUSTFLAGS" \
        SKIP_BUILD=1 CPUS="$CAMERA_CPUS" CAM_MP="$mp" CAM_SKIP_SLOW=1 BENCH_REPS="$BENCH_REPS" \
        LOG_TAG="_${mp}mp" OUT_DIR="$OUT_DIR" bash scripts/artifact/bench_camera.sh >/dev/null; then
      echo "  camera ${mp} MP FAILED" >&2; FAILS=$((FAILS + 1))
    else
      grep -hE '^(fast|fastzk),' "$OUT_DIR/camera_${mp}mp_aesce.log" | sed "s/^/  ${mp} MP CE    /"
      grep -hE '^(fast|fastzk),' "$OUT_DIR/camera_${mp}mp_no_aesce.log" | sed "s/^/  ${mp} MP no CE /"
    fi
  done
else
  echo "[3/5] Camera signer skipped."
fi

if [ "$SKIP_MICRO" = 0 ]; then
  echo "[4/5] ML-DSA-65 micro-benchmark (bench)..."
  MICRO_LOG="$OUT_DIR/micro_${TIER}.log"
  write_provenance "$MICRO_LOG"
  env "${TIER_ENV[@]}" GH_THREADS="$THREADS" "${PIN_PREFIX[@]}" /usr/bin/time -v "$BIN_DIR/bench" >>"$MICRO_LOG" 2>&1 \
    || { echo "  micro-benchmark FAILED" >&2; FAILS=$((FAILS + 1)); }
else
  echo "[4/5] Micro-benchmark skipped."
fi

if [ -n "$REAL_JPEG" ]; then
  echo "[5/5] Real-image pipeline on $REAL_JPEG (scripts/artifact/real_image.sh)..."
  RI_PIN=""
  [ ${#PIN_PREFIX[@]} -gt 0 ] && RI_PIN="$PIN_CORES"
  env "${TIER_ENV[@]}" BIN="$BIN_DIR/compress_bench" THREADS="$THREADS" BENCH_REPS="$BENCH_REPS" PIN_SMT="$SMT" \
    PIN_CORES="$RI_PIN" OUT_DIR="$(dirname "$OUT_DIR")/real_image" bash scripts/artifact/real_image.sh "$REAL_JPEG" \
    || { echo "  real-image pipeline FAILED" >&2; FAILS=$((FAILS + 1)); }
else
  echo "[5/5] Real-image pipeline skipped (set REAL_JPEG=<file.jpg>)."
fi

if [ "$POSTPROCESS" = 1 ]; then
  echo "=== Post-processing ==="
  shopt -s nullglob
  ELOGS=("$OUT_DIR"/compress_*_"$TIER".log)
  CLOGS=("$OUT_DIR"/camera_*.log)
  if [ ${#ELOGS[@]} -gt 0 ]; then
    python3 scripts/artifact/collect_results.py "$CSV_DIR/editor-results.csv" "${ELOGS[@]}" || FAILS=$((FAILS + 1))
    python3 scripts/artifact/proof_breakdown.py "${ELOGS[@]}" >"$CSV_DIR/proof-breakdown.csv" || FAILS=$((FAILS + 1))
    PAPER_ARGS=(--out "$PAPER_DIR" --fresh-editor "$CSV_DIR/editor-results.csv"
                --fresh-as "$([ "$TIER" = avx2 ] && echo head2 || echo head512)")
    if [ ${#CLOGS[@]} -gt 0 ]; then
      python3 scripts/artifact/collect_camera.py --signer "$CSV_DIR/camera-signer.csv" \
        --results "$CSV_DIR/camera-results.csv" "${CLOGS[@]}" || FAILS=$((FAILS + 1))
      # Only ARM runs replace the camera rows (the paper's camera numbers are measured on a 4x Cortex-A35 board).
      if [ "$TIER" = arm ]; then
        PAPER_ARGS+=(--camera "$CSV_DIR/camera-results.csv" --signer "$CSV_DIR/camera-signer.csv")
      fi
    fi
    # Rows this run did not measure keep their reference values or render as "??" (listed on stderr).
    python3 scripts/artifact/make_paper_numbers.py "${PAPER_ARGS[@]}" 2>"$PAPER_DIR.missing.txt" \
      || { cat "$PAPER_DIR.missing.txt" >&2; FAILS=$((FAILS + 1)); }
    echo "  paper tables: $PAPER_DIR (tab-headline.tex; rows not measured here: $(grep -c '^missing' "$PAPER_DIR.missing.txt" 2>/dev/null || true), see $PAPER_DIR.missing.txt)"
  fi
  echo "=== Expected outputs (check_expected.py) ==="
  python3 scripts/artifact/check_expected.py --raw-dir "$OUT_DIR" --tier "$TIER" --check-msis \
    >"$CSV_DIR/check_expected.txt" 2>&1 || FAILS=$((FAILS + 1))
  grep -E '\[(FAIL|WARN)\]' "$CSV_DIR/check_expected.txt" | head -n 40
  tail -n 1 "$CSV_DIR/check_expected.txt"
fi

echo "Done in $(( $(date +%s) - T_START )) s. Raw logs: $OUT_DIR | CSV: $CSV_DIR | paper tables: $PAPER_DIR"
if [ "$FAILS" -ne 0 ]; then
  echo "OVERALL: FAIL ($FAILS failed steps)"
  exit 1
fi
echo "OVERALL: PASS"
