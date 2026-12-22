#!/usr/bin/env bash
# Apple Silicon (macOS, aarch64) benchmark matrix for the Stele editor.
#
# Keeps the Mac awake (caffeinate), installs the pinned toolchain if needed, builds with
# -C target-cpu=apple-m4 on M4-family chips (native otherwise), runs the full test suite, then the matrix below with BENCH_REPS timed repetitions after one warm-up (median of 5 by
# default). Every configuration writes its own raw log in the run.log format parsed by
# scripts/artifact/collect_results.py, which produces the CSV.
#
#   (a) 8 threads (on performance cores; fewer if the chip has fewer): all edits at 12 and 30 MP,
#       ZK and non-ZK
#   (b) all cores (performance + efficiency, hw.ncpu): the same set
#   (c) 1, 2, 4 threads (8 is part (a)): 30 MP crop, grayscale, blur, ZK and non-ZK
#
# Usage:
#   bash scripts/artifact/mac-matrix.sh                 # tests + full matrix
#   SKIP_TESTS=1 bash scripts/artifact/mac-matrix.sh    # matrix only
#   PARTS="a" PROFILES="hc12mp" EDITS="crop" BENCH_REPS=1 bash scripts/artifact/mac-matrix.sh
#   DRY_RUN=1 bash scripts/artifact/mac-matrix.sh       # print the run list and exit
#   RESUME=1 bash scripts/artifact/mac-matrix.sh        # continue the latest results/mac/<stamp>
# Environment: OUT_DIR (default results/mac/<timestamp>), RESUME (1 = latest run directory, or a
# path; finished configurations and a finished test suite are skipped), BENCH_REPS (5),
# PARTS ("a b c"), EDITS, PROFILES ("hc12mp hc30mp"), P_THREADS (min(8, performance cores)) /
# ALL_THREADS (hw.ncpu), SCALING_THREADS, TARGET_CPU (apple-m4 on M4 chips, else native),
# SKIP_TESTS, DRY_RUN. Logs carry no host or user name (home directory shown as ~). The camera commitment is timed once (warm-up only,
# BENCH_COMMIT_REPS=0): the camera runs on its own processor, not on the editor's machine.
set -euo pipefail

# Keep the Mac awake for the whole run (display, idle, disk and system sleep on AC power).
if [ "$(uname -s)" = Darwin ] && [ -z "${STELE_MATRIX_AWAKE:-}" ] && command -v caffeinate >/dev/null 2>&1; then
  export STELE_MATRIX_AWAKE=1
  exec caffeinate -dims /bin/bash "$0" "$@"
fi

CRATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$CRATE_ROOT"

BENCH_REPS="${BENCH_REPS:-5}"
PARTS="${PARTS:-a b c}"
EDITS="${EDITS:-crop gray blur resize redact crop_redact downscale2x}"
PROFILES="${PROFILES:-hc12mp hc30mp}"
SCALING_EDITS="${SCALING_EDITS:-crop gray blur}"
SCALING_THREADS="${SCALING_THREADS:-1 2 4}"
SKIP_TESTS="${SKIP_TESTS:-0}"
DRY_RUN="${DRY_RUN:-0}"
RESUME="${RESUME:-}"
STAMP="$(date +%Y%m%d-%H%M%S)"
sysctl_n() { sysctl -n "$1" 2>/dev/null || echo "?"; }
# Show the home directory as ~ so that logs carry no user name.
redact() {
  if [ -n "${HOME:-}" ] && [ "$HOME" != "/" ]; then
    sed -e "s#$CRATE_ROOT/##g" -e "s#$HOME#~#g"
  else
    sed -e "s#$CRATE_ROOT/##g"
  fi
}
redact_file() {
  local f="$1"
  [ -f "$f" ] || return 0
  redact < "$f" > "$f.tmp" && mv "$f.tmp" "$f"
}

if [ "$RESUME" = 1 ]; then
  OUT_DIR="$(ls -d "$CRATE_ROOT"/results/mac/*/ 2>/dev/null | tail -1)"
  OUT_DIR="${OUT_DIR%/}"
  [ -n "$OUT_DIR" ] || { echo "mac-matrix.sh: RESUME=1 but no results/mac/<stamp> directory" >&2; exit 2; }
elif [ -n "$RESUME" ]; then
  OUT_DIR="$RESUME"
  [ -d "$OUT_DIR" ] || { echo "mac-matrix.sh: RESUME directory $(printf '%s\n' "$OUT_DIR" | redact) not found" >&2; exit 2; }
fi
OUT_DIR="${OUT_DIR:-$CRATE_ROOT/results/mac/$STAMP}"
OUT_REL="$(printf '%s\n' "${OUT_DIR#$CRATE_ROOT/}" | redact)"
[ -z "$RESUME" ] || echo "== resuming in $OUT_REL =="

BRAND="$(sysctl_n machdep.cpu.brand_string)"
case "$BRAND" in "Apple M4"*) DEFAULT_CPU=apple-m4 ;; *) DEFAULT_CPU=native ;; esac
TARGET_CPU="${TARGET_CPU:-$DEFAULT_CPU}"
if [ "$(uname -s)" = Darwin ]; then
  P_CORES="$(sysctl_n hw.perflevel0.physicalcpu)"
  E_CORES="$(sysctl_n hw.perflevel1.physicalcpu)"
  ALL_CORES="$(sysctl_n hw.ncpu)"
else
  P_CORES="$(nproc)"; E_CORES=0; ALL_CORES="$(nproc)"
fi
case "$P_CORES" in ''|*[!0-9]*) P_CORES=8 ;; esac
case "$ALL_CORES" in ''|*[!0-9]*) ALL_CORES="$P_CORES" ;; esac
P_THREADS="${P_THREADS:-$(( P_CORES < 8 ? P_CORES : 8 ))}"
[ "$P_THREADS" -le "$P_CORES" ] || echo "mac-matrix.sh: warning: P_THREADS=$P_THREADS exceeds $P_CORES performance cores" >&2
ALL_THREADS="${ALL_THREADS:-$ALL_CORES}"

# ---- run list: "label threads edit profile zk" ----
RUNS=()
for part in $PARTS; do
  case "$part" in
    a|b)
      th=$P_THREADS; [ "$part" = b ] && th=$ALL_THREADS
      for prof in $PROFILES; do for ed in $EDITS; do for zk in 0 1; do
        RUNS+=("$part $th $ed $prof $zk")
      done; done; done ;;
    c)
      for th in $SCALING_THREADS; do for ed in $SCALING_EDITS; do for zk in 0 1; do
        RUNS+=("c $th $ed hc30mp $zk")
      done; done; done ;;
    *) echo "mac-matrix.sh: unknown part '$part' (use a, b, c)" >&2; exit 2 ;;
  esac
done
if [ "$DRY_RUN" = 1 ]; then
  printf '%s\n' "${RUNS[@]}"
  echo "${#RUNS[@]} runs (P_THREADS=$P_THREADS ALL_THREADS=$ALL_THREADS BENCH_REPS=$BENCH_REPS)"
  exit 0
fi

mkdir -p "$OUT_DIR"
MACHINE="$OUT_DIR/machine.txt"

# ---- toolchain (pinned by rust-toolchain.toml) ----
if [ "$(uname -s)" = Darwin ] && ! xcrun --find cc >/dev/null 2>&1; then
  echo "mac-matrix.sh: the Command Line Tools are missing; run: xcode-select --install" >&2
  exit 2
fi
# A fresh shell after a rustup install may not have ~/.cargo/bin on PATH yet.
if ! command -v rustup >/dev/null 2>&1 && [ -x "$HOME/.cargo/bin/rustup" ]; then
  PATH="$HOME/.cargo/bin:$PATH"; export PATH
fi
if ! command -v rustup >/dev/null 2>&1; then
  echo "== installing rustup (minimal profile) =="
  (curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none) 2>&1 | redact
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi
TOOLCHAIN="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' rust-toolchain.toml)"
rustup toolchain list | grep -q "^$TOOLCHAIN" || rustup toolchain install "$TOOLCHAIN" --profile minimal 2>&1 | redact

# ---- machine information ----
{
  echo "== machine =="
  date -u +%Y-%m-%dT%H:%M:%SZ
  uname -srm
  if [ "$(uname -s)" = Darwin ]; then
    sw_vers 2>/dev/null || true
    sysctl machdep.cpu.brand_string hw.model hw.memsize hw.ncpu hw.physicalcpu 2>/dev/null || true
    sysctl -a 2>/dev/null | grep -E '^hw\.perflevel[0-9]\.' || true
    sysctl -a 2>/dev/null | grep -E '^hw\.optional\.(arm\.FEAT_|neon|AdvSIMD|armv8)' || true
    pmset -g 2>/dev/null | grep -iE 'lowpowermode|powermode' || true
    pmset -g therm 2>/dev/null || true
  fi
  rustc -Vv
  cc --version 2>/dev/null | head -1 || true
  echo "P_CORES=$P_CORES E_CORES=$E_CORES TARGET_CPU=$TARGET_CPU P_THREADS=$P_THREADS ALL_THREADS=$ALL_THREADS BENCH_REPS=$BENCH_REPS"
  git -C "$CRATE_ROOT" rev-parse HEAD 2>/dev/null || true
} 2>&1 | redact | tee "$MACHINE"

export RUSTFLAGS="-C target-cpu=$TARGET_CPU"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$CRATE_ROOT/target/mac-$TARGET_CPU}"

echo "== build (log: $OUT_REL/build.log) =="
if ! cargo build --release --locked --bins 2>&1 | redact > "$OUT_DIR/build.log"; then
  tail -n 40 "$OUT_DIR/build.log" >&2
  echo "mac-matrix.sh: build FAILED (see $OUT_REL/build.log)" >&2
  exit 1
fi
tail -n 1 "$OUT_DIR/build.log"
BIN="$CARGO_TARGET_DIR/release/compress_bench"
shasum -a 256 "$BIN" | redact | tee -a "$MACHINE"

if [ "$SKIP_TESTS" != 1 ] && [ -n "$RESUME" ] && grep -q "^test wall time" "$OUT_DIR/test.log" 2>/dev/null; then
  echo "== test suite already finished (resume) =="
elif [ "$SKIP_TESTS" != 1 ]; then
  echo "== test (full suite) =="
  t0=$(date +%s)
  if cargo test --profile ci --locked 2>&1 | redact | tee "$OUT_DIR/test.log" | grep -E "^test result|panicked|FAILED"; then :; fi
  echo "test wall time: $(( $(date +%s) - t0 )) s" | tee -a "$OUT_DIR/test.log"
  if grep -qE "test result: FAILED|^failures:" "$OUT_DIR/test.log"; then
    echo "mac-matrix.sh: test suite FAILED (see $OUT_REL/test.log); continuing with the matrix" >&2
  fi
fi

# ---- matrix ----
if [ "$(uname -s)" = Darwin ]; then TIMER=(/usr/bin/time -l); else TIMER=(); fi
CSV_ROW='^(crop|gray|blur|resize|redact|crop_redact|downscale2x),'
n=0
total=${#RUNS[@]}
t_start=$(date +%s)
for spec in "${RUNS[@]}"; do
  read -r part th ed prof zk <<< "$spec"
  n=$((n + 1))
  name="${part}-${ed}-${prof}-zk${zk}-t${th}"
  log="$OUT_DIR/$name/run.log"
  mkdir -p "$OUT_DIR/$name"
  if [ -n "$RESUME" ] && grep -qE "$CSV_ROW" "$log" 2>/dev/null && ! grep -q BENCH_FAILED "$log"; then
    echo "== [$n/$total] $name: already done (resume) =="
    continue
  fi
  echo "== [$n/$total] $name ($(( $(date +%s) - t_start )) s elapsed) =="
  {
    echo "== provenance =="
    echo "threads=$th part=$part"
    cat "$MACHINE"
    echo "== bench =="
  } > "$log"
  set +e
  E2E_EDIT="$ed" E2E_PROFILE="$prof" E2E_ZK="$zk" E2E_THREADS="$th" BENCH_REPS="$BENCH_REPS" \
    BENCH_COMMIT_REPS=0 ${TIMER[@]+"${TIMER[@]}"} "$BIN" >> "$log" 2> "$OUT_DIR/$name/bench.stderr"
  rc=$?
  set -e
  redact_file "$OUT_DIR/$name/bench.stderr"
  redact_file "$log"
  grep -E "_MEDIAN|ZK_SUMMARY|PEAK_RSS|panicked|maximum resident set size|peak memory footprint" "$OUT_DIR/$name/bench.stderr" >> "$log" || true
  # Peak memory: on macOS the peak memory footprint from /usr/bin/time -l (resident size there
  # also counts freed pages the allocator keeps mapped, so it overstates use); elsewhere getrusage.
  rss_b=$(sed -n 's/^ *\([0-9]*\)  *peak memory footprint$/\1/p' "$OUT_DIR/$name/bench.stderr" | tail -1)
  [ -n "$rss_b" ] || rss_b=$(sed -n 's/^PEAK_RSS bytes=\([0-9]*\)$/\1/p' "$OUT_DIR/$name/bench.stderr" | tail -1)
  if [ -n "$rss_b" ]; then
    echo "== peak rss ==" >> "$log"
    printf '\tMaximum resident set size (kbytes): %d\n' $(( rss_b / 1024 )) >> "$log"
  fi
  if [ $rc -ne 0 ]; then
    echo "BENCH_FAILED rc=$rc" | tee -a "$log"
  else
    grep -E "$CSV_ROW" "$log" | cut -d, -f1,3,24,32,38 || true
  fi
done
echo "matrix wall time: $(( $(date +%s) - t_start )) s"

# ---- CSV ----
python3 "$CRATE_ROOT/scripts/artifact/collect_results.py" "$OUT_DIR/mac-results.csv" "$OUT_DIR"/*/run.log 2>&1 | redact
echo "logs: $OUT_REL   csv: $OUT_REL/mac-results.csv"
