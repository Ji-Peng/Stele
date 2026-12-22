# Reference Results (`bench/reference/`)

This directory holds the frozen, sanitized reference outputs from the paper's hardware platforms,
paired with `baselines/reference/`. All files carry CPU model tags rather than hostnames or user
identifiers. Every paper number and generated table row is derived deterministically from these
files by `scripts/artifact/make_paper_numbers.py`.

## Reference Hardware Platforms

| Platform tag | Hardware | Role in paper |
|---|---|---|
| `epyc9755` (`avx512`, `avx2-isa`) | AMD EPYC 9755 (Zen 5, 8 physical cores / 16 threads in one 32 MB L3 CCD; 976 GB RAM; performance governor) | Headline AVX-512 editor tier (`tab:headline`, `tab:headline-twelve`, `tab:new-edits`, `tab:real`), AVX2-only ISA comparison, 1 to 16 core scaling (`tab:scaling`), 16-core secondary runs, and all editor-side baselines (`tab:baselines`, `tab:res-scaling`). |
| `epyc7763` (`avx2`) | AMD EPYC 7763 (Zen 3, 8 physical cores / 16 threads in one 32 MB L3 CCD, `x86-64-v3`; performance governor) | Headline AVX2 editor tier (`tab:headline`, `tab:headline-twelve`, `tab:new-edits`). |
| RK3308B (`camera-*.csv`) | ArmSoM P2 Pro (Rockchip RK3308B, 4x Cortex-A35 @ 1.104 GHz, 32 KB L1D, 256 KB L2, 487 MiB usable of 512 MiB DRAM, no swap; performance governor) | Measured camera commitment (`tab:camera`), 4-core restart-band JPEG decode, camera kernel ablation, and camera-side baselines (`tab:camera-baselines`, `baselines/reference/camera-board.csv`). |
| Neoverse-N1 (`baselines/reference/camera-arm.csv`) | ARMv8.2-A Neoverse-N1 (4 pinned cores) | Peak RSS evidence for prior systems exceeding the 512 MiB camera DRAM budget (VerITAS Mode 2, HyperVerITAS). |
| `pixel8a` / `pixel10` (`phone-results.csv`) | Google Pixel 8a (Tensor G3, 7.4 GiB RAM) and Google Pixel 10 (Tensor G5, 11.3 GiB RAM), Android 17 | Phone verifier tier (`tab:phone`, pinned 1-thread big-core and all-core keyed ZK verification). |
| `applem4pro` (`editor-results-mac-m4pro.csv`) | Apple M4 Pro (macOS, 8 performance cores / 12 total cores) | Optional macOS reference (`README-macOS.md`, `tab-mac.tex`); not quoted in the paper. |

Toolchain: pinned Rust `1.99.1` (`rust-toolchain.toml`), zero external Rust crates, vendored
FIPS 204 ML-DSA-65 (`vendor/mldsa/`).

## File Inventory

| File / Directory | Producer | Consumed by |
|---|---|---|
| `editor-results.csv` | `scripts/artifact/collect_results.py` | `make_paper_numbers.py` (`tab:summary`, `tab:headline`, `tab:headline-twelve`, `tab:scaling`, `tab:res-scaling`, `tab:baselines`), `check_expected.py` |
| `editor-results-new-edits.csv` + `raw/newedits-*.log` | `scripts/artifact/collect_results.py` | `make_paper_numbers.py` (`tab:new-edits`) |
| `phone-results.csv` + `raw-phone/*/` | `scripts/artifact/collect_phone.py` | `make_paper_numbers.py` (`tab:phone`) |
| `camera-results.csv`, `camera-signer.csv` | `scripts/artifact/collect_camera.py` | `make_paper_numbers.py` (`tab:camera`, `tab:summary`, `fig:pipeline`), `check_expected.py` |
| `camera-decode.csv` | `scripts/artifact/collect_decode.py` | `make_paper_numbers.py` (`tab:camera`, capture latency) |
| `camera-ablation.csv`, `camera-ablation.md` | `scripts/artifact/collect_camera_ablation.py` | `make_paper_numbers.py` (Sec. 1 / Sec. 7.2 camera speedup macros) |
| `real-image.csv` | `scripts/artifact/collect_real_image.py` | `make_paper_numbers.py` (`tab:real`) |
| `proof-breakdown.csv` | `scripts/artifact/proof_breakdown.py` | `make_paper_numbers.py` (`tab:overview` macros), `check_expected.py` |
| `proof-digests.csv` | `scripts/artifact/collect_digests.py` | `check_expected.py` (exact SHAKE256 digests of deterministic non-ZK proofs) |
| `profiles-dump.json`, `profiles-ledger.txt` | `stele_profiles dump` / `stele_profiles ledger all` | `make_paper_numbers.py` (`tab:app-arity`, `\StKs*` macros), `recompute_constants.py` |
| `editor-results-mac-m4pro.csv`, `editor-results-epyc9755-2c7558fa.csv` | `scripts/artifact/collect_results.py` | `make_paper_numbers.py` (`tab-mac.tex`, optional; not used in the paper) |
| `editor-results-32t-epyc9355.csv` | `scripts/artifact/collect_results.py` | Archived 32-thread measurements on EPYC 9355 and EPYC 7763 (not used in the paper) |

Baseline reference CSVs live in `baselines/reference/`:
- `baselines/reference/summary.csv`: same-hardware editor baselines (8 EPYC 9755 cores / 16 threads, one CCD).
- `baselines/reference/camera-board.csv`: RK3308B camera-phase measurements and N1 > 512 MiB OOM records.
- `baselines/reference/camera-arm.csv`: 4-core Neoverse-N1 camera baseline measurements and peak RSS evidence.

## Regenerating Paper Tables and Checking Reference Logs

From the repository root:

```bash
# Regenerate all paper macros (stele-numbers.tex) and generated table rows (tab-*.tex):
python3 scripts/artifact/make_paper_numbers.py --out results/paper --check

# Regenerate editor-results-new-edits.csv and phone-results.csv from shipped raw logs:
python3 scripts/artifact/collect_results.py results/csv/editor-results-new-edits.csv bench/reference/raw/newedits-*.log
python3 scripts/artifact/collect_phone.py results/csv/phone-results.csv bench/reference/raw-phone/pixel8a-* bench/reference/raw-phone/pixel10-*

# Recompute all Module-SIS instances, arities, and knowledge-error ledgers from profiles-dump.json:
python3 scripts/artifact/recompute_constants.py --json bench/reference/profiles-dump.json --out results/constants --strict
```
