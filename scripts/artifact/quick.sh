#!/usr/bin/env bash
# Kick-the-tires artifact verification script for Stele (< 30 min on 4 cores / 8 GB RAM).
#
# Runs an offline --locked release build, targeted unit, golden-digest and tamper-rejection tests
# (non-ZK and ZK), all seven edits of the paper (crop, gray, blur, resize, redact, crop_redact,
# downscale2x) end to end on the registered 3 MP profiles in both modes (non-ZK and ZK; camera
# commitment, ML-DSA-65 signature, proof, verification), a 1 MP camera-signer smoke check, and the
# expected-output check (proof sizes and non-ZK proof digests against bench/reference/), then
# prints a PASS/FAIL summary table.
#
# Usage:
#   bash scripts/artifact/quick.sh [--threads 4] [--reps 1] [--out-dir results/quick] [--skip-build]
#   QUICK_EDITS="crop downscale2x" QUICK_MODES="1" bash scripts/artifact/quick.sh   # subset
set -euo pipefail

CRATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$CRATE_ROOT"

NCPU="$(nproc 2>/dev/null || echo 4)"
THREADS="${THREADS:-$(( NCPU < 4 ? NCPU : 4 ))}"
BENCH_REPS="${BENCH_REPS:-1}"
OUT_DIR="${OUT_DIR:-$CRATE_ROOT/results/quick}"
SKIP_BUILD="${SKIP_BUILD:-0}"
QUICK_EDITS="${QUICK_EDITS:-crop gray blur resize redact crop_redact downscale2x}"
QUICK_MODES="${QUICK_MODES:-0 1}"

usage() {
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --threads) THREADS="$2"; shift 2 ;;
    --reps) BENCH_REPS="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "quick.sh: unknown argument: $1" >&2; usage 2 ;;
  esac
done

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/compress_*.log "$OUT_DIR"/camera_*.log
T_START=$(date +%s)

declare -a CHECK_NAMES=()
declare -a CHECK_STATUS=()
declare -a CHECK_NOTES=()
FAILS=0

record() {
  local name="$1" status="$2" note="$3"
  CHECK_NAMES+=("$name")
  CHECK_STATUS+=("$status")
  CHECK_NOTES+=("$note")
  if [ "$status" != "PASS" ]; then
    FAILS=$((FAILS + 1))
  fi
}

run_timed() {
  local log="$1"
  shift
  if [ -x /usr/bin/time ]; then
    /usr/bin/time -v "$@" >"$log" 2>"${log}.stderr"
    local rc=$?
    cat "${log}.stderr" >>"$log"
    rm -f "${log}.stderr"
    return $rc
  else
    "$@" >"$log" 2>&1
  fi
}

echo "=== Stele Kick-the-Tires (threads=$THREADS, reps=$BENCH_REPS, out=$OUT_DIR) ==="
echo "rustc: $(rustc -V 2>/dev/null || echo unknown)"
echo "arch:  $(uname -m), cores: $NCPU"

# 1. Offline locked release build
if [ "$SKIP_BUILD" = "0" ]; then
  echo "[1/5] Building release binaries (--locked)..."
  if cargo build --release --locked --bin compress_bench --bin camera_bench >"$OUT_DIR/build.log" 2>&1; then
    record "build_release_locked" "PASS" "compress_bench + camera_bench"
  else
    record "build_release_locked" "FAIL" "see $OUT_DIR/build.log"
    tail -n 30 "$OUT_DIR/build.log" >&2 || true
  fi
else
  record "build_release_locked" "PASS" "skipped (--skip-build)"
fi

# 2. Targeted unit tests (camera working state, ML-DSA-65 KAT/tamper, profiles, golden proof
#    digests, non-ZK and ZK soundness / tamper rejection)
echo "[2/5] Running targeted unit, golden-digest & tamper-rejection tests..."
UNIT_TESTS=(
  "stream_signer_working_memory_under_32kib_and_size_independent"
  "stream_signer_matches_greyhound_commit_across_sizes_and_splits"
  "mldsa65_nist_acvp_fips204_keygen_kat"
  "mldsa65_flipped_bit_in_msg_ctx_sig_or_pk_rejected"
  "mldsa65_camera_signed_msg_and_verifier_gate"
  "trusted_camera_registry_invariants_and_rejections"
  "trusted_edit_registry_profiles_share_camera_profiles_and_match_sizes"
  "frozen_30mp_all_four_edits_size_formulas_match_spec_exact"
  "rejects_single_changed_output_pixel"
  "compressed_crop_rejects_statement_header_fold_and_terminal_tampering"
  "compressed_crop_rejects_malformed_and_non_canonical_bytes"
  "compressed_edit_rejects_output_forgery_out_of_range_rem_and_all_tampers"
  "compressed_edit_authenticated_verifier_rejects_unregistered_bad_sig_and_geometry_mismatch"
  "golden_compressed_crop_proof_digests"
  "non_zk_fold_golden_digests_unchanged"
  "registered_profile_digests_golden"
  "zk_crop_3mp_golden_digest"
  "stream_signer_finish_and_sign_zk_and_cross_mode_rejection"
  "zk_terminal_tamper_rejection"
  "zk_all_edits_small_e2e_completeness_tamper_and_out_of_range_rejection"
)

UNIT_LOG="$OUT_DIR/unit_tests.log"
: >"$UNIT_LOG"
UNIT_FAILS=0
for tname in "${UNIT_TESTS[@]}"; do
  echo "--- test: $tname ---" >>"$UNIT_LOG"
  # Names are matched as substrings of the module-qualified test paths; each name must run
  # at least one test, otherwise the check fails (an empty filter would pass vacuously).
  if out=$(cargo test --profile ci --locked --lib -- "$tname" 2>&1); then rc=0; else rc=$?; fi
  echo "$out" >>"$UNIT_LOG"
  ran=$(echo "$out" | sed -n 's/^test result: ok\. \([0-9]*\) passed.*/\1/p' | head -1)
  if [ "$rc" -eq 0 ] && [ "${ran:-0}" -ge 1 ]; then
    :
  else
    UNIT_FAILS=$((UNIT_FAILS + 1))
    echo "  FAIL: $tname" >&2
  fi
done
if [ "$UNIT_FAILS" -eq 0 ]; then
  record "unit_and_tamper_tests" "PASS" "${#UNIT_TESTS[@]}/${#UNIT_TESTS[@]} tests passed (incl. tamper rejection)"
else
  record "unit_and_tamper_tests" "FAIL" "$UNIT_FAILS/${#UNIT_TESTS[@]} failed (see $UNIT_LOG)"
fi

# 3. End-to-end 3 MP registered profiles: every edit, non-ZK and ZK. STELE_BENCH_DIGEST=1 signs
#    deterministically, so the non-ZK proof bytes are reproducible and their digest is checked.
echo "[3/5] Running 3 MP registered profiles end-to-end (compress_bench; edits: $QUICK_EDITS; modes: $QUICK_MODES)..."
BIN_DIR="${CARGO_TARGET_DIR:-$CRATE_ROOT/target}/release"
for edit in $QUICK_EDITS; do
  for zk in $QUICK_MODES; do
    mode=$([ "$zk" = 1 ] && echo zk || echo nonzk)
    LOG="$OUT_DIR/compress_3mp_${edit}_${mode}.log"
    echo "  -> hc3mp / $edit / $mode ..."
    t0=$(date +%s)
    if E2E_PROFILE=hc3mp E2E_EDIT="$edit" E2E_ZK="$zk" E2E_THREADS="$THREADS" BENCH_REPS="$BENCH_REPS" \
        STELE_BENCH_DIGEST=1 run_timed "$LOG" "$BIN_DIR/compress_bench"; then
      ROW="$(awk -F, '/^edit,camera_profile,/{h=1; for (i=1;i<=NF;i++) c[$i]=i; next} h&&NF>10{print $c["edit_profile"] "," $c["proof_bytes"] "," $c["verified"]; exit}' "$LOG")"
      if [ "${ROW##*,}" = "true" ]; then
        IFS=, read -r PROF PBYTES _ <<<"$ROW"
        record "e2e_3mp_${edit}_${mode}" "PASS" "verified=true, ${PROF}, proof_bytes=${PBYTES}, $(( $(date +%s) - t0 )) s"
      else
        record "e2e_3mp_${edit}_${mode}" "FAIL" "verified!=true in $LOG"
      fi
    else
      record "e2e_3mp_${edit}_${mode}" "FAIL" "compress_bench exited non-zero (see $LOG)"
    fi
  done
done

# 4. Small camera-signer smoke run (1 MP)
echo "[4/5] Running 1 MP camera signer smoke test (camera_bench)..."
CAM_LOG="$OUT_DIR/camera_1mp.log"
if CAM_MP=1 CAM_THREADS="$THREADS" BENCH_REPS=1 \
    run_timed "$CAM_LOG" "$BIN_DIR/camera_bench"; then
  WM="$(grep -oE 'working memory: [0-9]+ bytes' "$CAM_LOG" | head -n 1 || echo 'unknown')"
  record "camera_1mp_smoke" "PASS" "$WM"
else
  record "camera_1mp_smoke" "FAIL" "camera_bench failed (see $CAM_LOG)"
fi

# 5. Expected-output & invariant check
echo "[5/5] Checking deterministic invariants (check_expected.py)..."
CHK_LOG="$OUT_DIR/check_expected.log"
if python3 "$CRATE_ROOT/scripts/artifact/check_expected.py" \
    --raw-dir "$OUT_DIR" --mode quick --check-msis >"$CHK_LOG" 2>&1; then
  record "expected_invariants" "PASS" "$(tail -n 1 "$CHK_LOG"): sizes, digests, MSIS grid"
else
  record "expected_invariants" "FAIL" "see $CHK_LOG"
  cat "$CHK_LOG" >&2 || true
fi

echo ""
echo "================= STELE KICK-THE-TIRES SUMMARY ================="
printf "%-28s %-8s %s\n" "CHECK" "STATUS" "DETAILS"
printf "%-28s %-8s %s\n" "----------------------------" "--------" "----------------------------------------"
for i in "${!CHECK_NAMES[@]}"; do
  printf "%-28s %-8s %s\n" "${CHECK_NAMES[$i]}" "${CHECK_STATUS[$i]}" "${CHECK_NOTES[$i]}"
done
echo "================================================================"
echo "wall time: $(( $(date +%s) - T_START )) s"
if [ "$FAILS" -eq 0 ]; then
  echo "OVERALL: PASS (${#CHECK_NAMES[@]} checks passed)"
  exit 0
else
  echo "OVERALL: FAIL ($FAILS of ${#CHECK_NAMES[@]} checks failed)"
  exit 1
fi
