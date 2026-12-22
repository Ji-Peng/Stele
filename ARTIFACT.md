# Artifact Evaluation Guide: Stele

This artifact accompanies our paper on **Stele**, a dependency-free, post-quantum image-edit provenance system combining a two-level streaming Ajtai camera signer (9,584 B of persistent state on the 30 MP camera profile) with FIPS 204 ML-DSA-65 capture signatures, degree-4-extension sum-check edit proofs, a field-to-ring bridge, remainder range proofs, linear-only recursion with a simultaneous terminal, and a verifier that obtains the profile (registered or derived) from the public statement.

Target ACM Artifact Review and Badging v1.1 badges: **Artifacts Available**, **Artifacts Evaluated - Functional**, **Artifacts Evaluated - Reusable**, and **Results Reproduced**.

---

## 1. Abstract & Repository Layout

```text
<repository-root>/
├── README.md                  # Short entry point & quickstart
├── ARTIFACT.md                # This guide (USENIX/CCS Artifact Appendix structure)
├── README-macOS.md            # Building and running on Apple silicon (supported build; no paper numbers)
├── LICENSE                    # Dual MIT OR Apache-2.0 root license
├── CITATION.cff               # Citation metadata
├── rust-toolchain.toml        # Pinned Rust compiler (1.99.1, minimal profile)
├── Cargo.toml / Cargo.lock    # Dependency-free Rust crate (offline --locked builds)
├── build.rs                   # Offline C/assembly builder for vendored ML-DSA-65
├── .dockerignore              # Keeps Docker build context clean and self-contained
├── vendor/mldsa/              # Vendored FIPS 204 ML-DSA-65: pq-crystals/dilithium (AVX2, ref) + LICENSE
│   └── aarch64/               # mldsa-native v2.0.0 (AArch64 NEON), byte-identical outputs
├── src/                       # Library modules, unit/soundness tests, and benchmark binaries:
│   └── bin/
│       ├── bench.rs           # FIPS 204 ML-DSA-65 signature microbenchmark
│       ├── camera_bench.rs    # 4-core camera-envelope streaming signer benchmark
│       ├── compress_bench.rs  # End-to-end edit benchmark: commit, sign, prove, verify (all edits)
│       ├── stele_profiles.rs  # Profile export (JSON), derivation, knowledge-error ledger, verifier-key sizes
│       ├── kernel_bench.rs    # Micro-benchmarks of the editor's hot kernels
│       └── a35_probe.rs       # Cortex-A35 microarchitecture probe (camera tuning)
├── corpus/                    # Five public C2PA captures (licences in SOURCES.md, digests in real.sha256)
├── tools/
│   ├── msis_estimate.py       # Module-SIS Core-SVP parameter estimator
│   ├── gen_msis_table.py      # Regenerates msis_table.txt from the code's profile constants
│   ├── msis_table.txt         # Generated parameter table (every matrix of every registered profile)
│   ├── lattice_estimator/     # Cross-check of every Module-SIS instance with the lattice estimator
│   ├── jpegdec/               # Restart-band parallel JPEG decoder for the camera-side decode
│   ├── ct_scan.py             # Object-code scan of AArch64 functions for constant-time hazards
│   └── ccd_pin.sh             # Pins a run to N cores of one L3 domain (CCD)
├── scripts/artifact/          # Portable, cluster-independent AE harness:
│   ├── quick.sh               # Kick-the-tires (< 30 min on 4 cores / 8 GB RAM): 7 edits x 2 modes at 3 MP
│   ├── full.sh                # Headline matrix (7 edits x 2 modes x 3/12/30 MP), camera, real image; tables
│   ├── bench_camera.sh        # 4-core pinned ARM/portable camera benchmark + perf stat
│   ├── project_camera.py      # Analytical N1 -> Cortex-A35 projection & direct --board mode (not used by the paper)
│   ├── make_tables.py         # Raw logs -> normalized CSV -> LaTeX table snippets
│   ├── check_expected.py      # Zero-tolerance invariant & hardware-band tolerance checker
│   ├── real_image.sh          # Real camera JPEG -> canonical decode -> commit, sign, edit, prove, verify, PPM
│   ├── recompute_constants.py # Module-SIS table, arities, knowledge-error ledger from the code; paper diff
│   ├── make_paper_numbers.py  # Reference CSVs -> every number and generated table row of the paper
│   ├── paper_constants.py     # Protocol constants (arities, ledger) from the profile dump and ledger
│   ├── collect_results.py     # Raw editor logs -> editor-results.csv / editor-results-new-edits.csv
│   ├── collect_phone.py       # Phone logs (bench/reference/raw-phone/) -> phone-results.csv
│   ├── collect_camera.py      # Camera logs -> camera-results.csv rows, camera-signer.csv
│   ├── collect_camera_ablation.py  # A35 board ablation log -> camera-ablation.csv
│   ├── collect_decode.py      # A35 board decode log -> camera-decode.csv
│   ├── collect_digests.py     # Non-ZK proof digests -> bench/reference/proof-digests.csv
│   ├── collect_real_image.py  # Real-capture runs -> bench/reference/real-image.csv
│   ├── proof_breakdown.py     # Per-component proof sizes -> bench/reference/proof-breakdown.csv
│   ├── mac-matrix.sh          # Apple silicon editor matrix (see README-macOS.md)
│   └── make-archive.sh        # Clean anonymized tarball builder + automated deny-list audit
├── bench/reference/           # Frozen reference data (see bench/reference/README.md): editor, phone,
│   │                          # camera, decode, ablation, real images, proof sizes/digests, profiles/ledger
│   ├── README.md              # Hardware specs, file inventory, and regeneration commands
│   ├── raw/                   # Raw logs of editor-results-new-edits.csv (one per tier)
│   └── raw-phone/             # Raw logs of phone-results.csv (one directory per phone)
├── docker/
│   └── Dockerfile             # Clean Ubuntu 24.04 + pinned Rust 1.99.1 + build-essential
└── baselines/                 # Same-hardware reproduction scripts for prior systems
    ├── README.md              # Pinned 40-char commits, licenses, caveats, unified CSV schema
    ├── reference/             # Frozen baseline CSVs (summary.csv, camera-board.csv, camera-arm.csv)
    └── <system>/reproduce.sh  # Portable scripts (veritas-mode1/2, hyperveritas, vimz, tilesproof, c2pa-stock)
```

Optional lab-specific cluster and board wrappers are kept outside the release archive; none of the portable scripts in `scripts/artifact/` or `baselines/*/reproduce.sh` depend on Slurm.

---

## 2. Hardware & Software Requirements

### 2.1 Hardware Tiers

| Tier / Workload | Target Platform & ISA | Cores | RAM | Disk | Notes |
|---|---|---:|---:|---:|---|
| **Kick-the-Tires** (`quick.sh`) | Any Linux x86-64 (AVX2/AVX-512) or ARM64 | 4 | 8 GB | 2 GB | All 7 edits in both modes on the 3 MP profiles, unit/golden/tamper tests, signer smoke test; about 4 min on 4 threads of an AMD EPYC 9755 and 14 min on 4 Neoverse-N1 cores, build included. |
| **Editor (AVX2 Tier)** (`TIER=avx2`) | x86-64 with AVX2 (`x86-64-v3`) | 8 (16 threads) | 8 GB | 4 GB | 7 edits x 2 modes at 3, 12 and 30 MP and the additional edits at 12 and 30 MP; paper: AMD EPYC 7763, one CCD. |
| **Editor (AVX-512 Tier)** (`TIER=avx512`) | x86-64 with AVX-512 (e.g., AMD Zen 4/5, Intel Xeon) | 8 (16 threads) | 8 GB (peak RSS 0.1-1.2 GiB) | 4 GB | Headline paper tier (AMD EPYC 9755, 8 cores of one CCD); reference medians in `bench/reference/editor-results.csv` and, for the additional edits, `bench/reference/editor-results-new-edits.csv` (also the AVX2 build on the same cores). |
| **Camera (ARM64 Development Proxy)** (`bench_camera.sh`) | ARMv8-A server (e.g., Neoverse-N1, pinned to 4 cores) | 4 pinned | 2 GB (signer state 9,584 B; 30 MP frame 90 MB) | 2 GB | Measures AES-CE and `STELE_NO_AES_CE=1` portable fallback with `perf stat`; a development proxy, not a paper number. |
| **Camera (Direct Board Mode)** (`bench_camera.sh`, `tools/jpegdec/`, `CAMERA_ONLY=1 baselines/<sys>/reproduce.sh`) | Rockchip RK3308B (4x Cortex-A35 @ 1.104 GHz, 487 MB RAM) | 4 | 512 MB | 1 GB | Source of every camera number of the paper: Stele in `bench/reference/camera-results.csv`, decode in `camera-decode.csv`, baselines in `baselines/reference/camera-board.csv`. Needs the physical board. |
| **Phone Verifier Tier** (Section 7.3) | Android phone, ARMv8.2-A or later (paper: Pixel 8a, Pixel 10) | all | 4 GB | 1 GB | Static AArch64 `compress_bench` run over `adb`; reference data in `bench/reference/phone-results.csv`. |
| **Same-Hardware Baselines** (`baselines/*/reproduce.sh`) | x86-64 server (paper: AMD EPYC 9755, 8 cores of one CCD with SMT) | 8 (16 threads) | 16 GB (`1MP`) up to **520 GB** (`30MP`) | 30 GB | Most rows fit in 128 GB (HyperVerITAS 30 MP grayscale 115 GiB); VerITAS Mode 2 blur and grayscale at 12/30 MP need 124–509 GiB (`baselines/README.md`); use `SIZES="1MP"` on smaller hosts. |

### 2.2 Software Requirements

- **OS:** Linux (x86-64 or aarch64; tested on Ubuntu 24.04 LTS).
- **Rust toolchain:** Exact pinned `rustc 1.99.1` / `cargo 1.99.1` via `rust-toolchain.toml`. The `stele` crate has **zero external crates** and builds completely offline with `--locked`.
- **C toolchain:** `cc` (`gcc` or `clang`) and `ar` (`build-essential` on Debian/Ubuntu) to compile the vendored C/AVX2 FIPS 204 ML-DSA-65 code in `vendor/mldsa/`.
- **System utilities:** `bash`, `/usr/bin/time` (GNU time, for peak RSS), `taskset` (`util-linux`), `python3` (>= 3.10, standard library only), and optionally `perf` (`linux-tools`) for hardware cycle/instruction counters in `bench_camera.sh`.
- **Optional tools for extra experiments:** `cmake` and `git` (or a prebuilt `libjpeg-turbo 3.0.4` `djpeg` passed via `DJPEG=...`) for `scripts/artifact/real_image.sh`; `aarch64-linux-gnu-gcc` and `adb` for Android phone cross-builds (Section 7.3); SageMath (`sage`) for the optional `tools/lattice_estimator/` cross-check.
- **Optional container:** Docker (see `docker/Dockerfile`) for clean-room functional checks only. Every timing and memory number (`Results Reproduced`) must be reproduced natively on the host, so that `-C target-cpu=native`, core pinning and `perf` see the real hardware.

---

## 3. Time & Memory Estimates per Experiment

Measured wall-clock times (pinned 8-core runs, 16 threads, on an AMD EPYC 9755 node with AVX-512; the 4-core column of `quick.sh` uses 4 threads; a laptop or an AVX2-only CPU is about 2-4x slower).

| Experiment | Command | Scope | Wall-Clock Time | Peak RSS |
|---|---|---|---:|---:|
| **Kick-the-tires** | `bash scripts/artifact/quick.sh` | build + 20 unit/golden/tamper tests + 7 edits x {non-ZK, ZK} at 3 MP + 1 MP camera smoke + expected-output check | 4 min (EPYC 9755, 4 threads: 1 min build + 3 min run); 6 min run on an EPYC 7763 (AVX2 build); 14 min (Neoverse-N1, 4 threads: 4 min build + 10 min run) | <= 1 GiB |
| **Full editor matrix** | `bash scripts/artifact/full.sh` | 7 edits x {non-ZK, ZK} x {3, 12, 30} MP, 8 cores / 16 threads, 5 timed runs after 1 warm-up | 13 min (760 s) + 1 min build | 0.1-1.2 GiB per run |
| **Reduced editor matrix** | `BENCH_REPS=1 PROFILES=12mp,30mp bash scripts/artifact/full.sh` | 7 edits x {non-ZK, ZK} x {12, 30} MP, 1 timed run | 3.5 min (202 s) | as above |
| **Camera signer** | part of `full.sh` (or `bash scripts/artifact/bench_camera.sh`) | 12 and 30 MP, 1 and 4 threads, AES CE and portable AES, non-ZK and ZK | 1-2 min (included in the `full.sh` time) | about 0.1 GiB (frame included; signer state 9,584 B) |
| **Real camera JPEG** | `REAL_JPEG=<file.jpg> bash scripts/artifact/full.sh` (or `scripts/artifact/real_image.sh`) | canonical decode + 4 edits x 2 modes on the capture and on a pseudo-random frame | 2-10 min per capture (builds libjpeg-turbo once) | about 1 GiB |
| **Paper tables from logs** | `make_paper_numbers.py`, `collect_*.py`, `recompute_constants.py` | log post-processing | < 5 s | < 50 MB |
| **Additional edits** | Section 7.2 loop | 11 edits + 5 tone variants x {non-ZK, ZK} x {12, 30} MP, 5 timed runs | about 15 min (EPYC 9755, AVX-512) to 30 min (EPYC 7763) of timed runs per tier, plus the build | 0.1-0.9 GiB per run |
| **Phone verifier** | Section 7.3 | 17 ZK edits x {12, 30} MP, 5 timed runs | about 1 h per phone | not recorded |
| **Prior-system baselines** | `SIZES="1MP 12MP 30MP" bash baselines/<sys>/reproduce.sh` | 1 MP / 12 MP / 30 MP | 5 min (`1MP`) to **several hours** (`30MP`, esp. TilesProof) | 8 GB (`1MP`) to **509 GiB** (`30MP` VerITAS Mode 2 grayscale) |

---

## 4. Claims-to-Experiments Map

Every number in the paper's evaluation is generated by `scripts/artifact/make_paper_numbers.py` from the CSVs in `bench/reference/` (macros in `generated/stele-numbers.tex`, table rows in `generated/tab-*.tex`). The commands below regenerate those CSVs from a reviewer's own run; `full.sh` then rebuilds the paper tables into `results/paper/` with the fresh rows in place of the reference rows of the same tier.

| Paper item | Claim | Command | Output | Pass criterion |
|---|---|---|---|---|
| **Table `tab:summary`** (Sec. 1) | Summary comparison of Stele (12/30 MP ZK) and reproduced baselines (camera time/RAM, prove time, prover RAM, proof size) | `python3 scripts/artifact/make_paper_numbers.py --out results/paper --check` (using fresh or reference CSVs) | `results/paper/tab-intro.tex` | exits 0; values match `tab:camera`, `tab:headline`, `tab:headline-twelve`, `tab:baselines`, `tab:camera-baselines` |
| **Figure `fig:pipeline`** (Sec. 1) | End-to-end camera/editor/verifier architecture quoting camera TCB RAM (`camera-results.csv`) and ZK proof size range (`editor-results.csv`) | `bash scripts/artifact/full.sh` and `python3 scripts/artifact/make_paper_numbers.py --out results/paper --check` | `results/paper/stele-numbers.tex` (`\StCamRss*`, `\StZkProofKb*`) | camera RSS fits 512 MiB; ZK proof sizes match `bench/reference/editor-results.csv` (0 B tolerance) |
| **Table `tab:prelim-notation`** (Sec. 2) | Protocol and cryptographic notation summary | Conceptual notation table (no experiment) | N/A | Matches code types and parameters in `src/params.rs` |
| **Table `tab:overview`** (Sec. 4) | Non-ZK/ZK protocol message flow and per-component proof sizes at 30 MP (remainder commit, SC2, SC1, bridge, fold levels, terminal) | `full.sh` (`PROOF_BREAKDOWN` lines) + `scripts/artifact/proof_breakdown.py` | `results/csv/proof-breakdown.csv`, `results/paper/stele-numbers.tex` (`\StBd*`) | every component equals `bench/reference/proof-breakdown.csv` (0 B tolerance) |
| **Figure `fig:zk-layer`** (Sec. 5) and **Table `tab:app-zk-ledger`** (App. A) | Module-LWE-free ZK blinding channels and hybrid statistical-distance ledger (`< 2^-139.27` for `Q_RO <= 2^128`, `Q_E <= 2^96`) | `python3 scripts/artifact/recompute_constants.py --paper <paper dir> --strict` | `results/constants/report.txt` | `MISMATCHES (0)`; ledger totals meet `< 2^-139.27` |
| **Table `tab:msis`** (Sec. 6), **Table `tab:app-arity`** (App. A), knowledge-error constants | Module-SIS hardness of every matrix of every registered profile; arities, extraction counts, knowledge-error terms; lattice-estimator cross-check of all 1,059 instances | `python3 scripts/artifact/recompute_constants.py [--paper <paper dir>] --strict`; `python3 tools/gen_msis_table.py --check tools/msis_table.txt`; `stele_profiles ledger all`; optional `tools/lattice_estimator/` (Sec. 7.5) | `results/constants/{msis,arity,ledger}.csv`, `results/paper/tab-arity.tex`, `tools/msis_table.txt`, `tools/lattice_estimator/reference-table.md` | `MISMATCHES (0)`; every matrix `beta_SVP >= 500`; ledger rows equal `bench/reference/profiles-ledger.txt` |
| **Table `tab:camera`** (Sec. 8), camera macros, and kernel ablation speedup (Sec. 1, Sec. 7.2) | Camera commitment at 12 and 30 MP on 4 ARMv8-A cores (AES CE and portable AES, non-ZK and ZK), 4-core restart-band JPEG decode, streaming-signer working memory (9,584 B), and A35 kernel ablation speedup | `TIER=arm bash scripts/artifact/full.sh` (camera step) or `bash scripts/artifact/bench_camera.sh`; decode via `tools/jpegdec/` + `collect_decode.py`; ablation via `collect_camera_ablation.py` (Sec. 7.4) | `results/raw/camera_{12,30}mp_{aesce,no_aesce}.log`, `results/csv/camera-results.csv`, `results/csv/camera-signer.csv`, `results/paper/tab-camera.tex` | signer working memory equals `bench/reference/camera-signer.csv` (9,584 B); board timings and decode/ablation compared with `bench/reference/camera-{results,decode,ablation}.csv` |
| **Table `tab:headline`** (30 MP, Sec. 8) and **Table `tab:headline-twelve`** (12 MP, App. C) | Prove, verify and 1-thread keyed verify times, proof size and peak RSS for 7 edits x {non-ZK, ZK}, 8 cores / 16 threads, AVX-512 and AVX2 columns | `bash scripts/artifact/full.sh` (AVX-512 host) and `TIER=avx2 bash scripts/artifact/full.sh` | `results/raw/compress_*.log`, `results/csv/editor-results.csv`, `results/paper/tab-headline.tex` | `verified=true`; proof bytes equal `bench/reference/editor-results.csv` (0 B tolerance, ZK included); non-ZK digests equal `bench/reference/proof-digests.csv`; times and RSS within the bands of `check_expected.py` |
| **Table `tab:baselines`** (Sec. 8) and **Table `tab:camera-baselines`** (App. C) | Same-platform comparison (8 EPYC 9755 cores with SMT in one CCD) with VerITAS Mode 1/2, HyperVerITAS, VIMz, TilesProof at 12 and 30 MP; camera step on the A35 board and >512 MiB N1 RSS evidence | `SIZES="1MP 12MP 30MP" bash baselines/<sys>/reproduce.sh` (`SIZES="1MP 4K"` for VIMz); `CAMERA_ONLY=1 CAM_REPS=5 CAM_WARMUP=1 CAM_PERF=1 CPUS=0-3 bash baselines/<sys>/reproduce.sh` + `baselines/camera_arm_csv.py` | `baselines/reference/summary.csv`, `baselines/reference/camera-board.csv`, `baselines/reference/camera-arm.csv`, `results/paper/tab-{baselines,camera-baselines}.tex` | unified `RESULT,...` / `SKIP,...` schema; caveats in `baselines/README.md` |
| **Table `tab:res-scaling`** (Sec. 8) | Prove time and peak RSS at 1, 12 and 30 MP for Stele (crop, blur) and the baselines | 12/30 MP from `full.sh`; 1 MP rows as in Section 7.1; baselines as above | `results/csv/editor-results.csv`, `results/paper/tab-res-scaling.tex` | 1 MP rows are medians of 15; scaling matches `bench/reference/editor-results.csv` |
| **Table `tab:scaling`** (App. C) and 16-core secondary scaling (Sec. 8.4) | 30 MP prove time on 1-16 cores (crop, grayscale, blur; both modes) and 16-core (32-thread) 12/30 MP secondary runs | `for c in 1 2 4 8 16; do PIN_CORES=$c EDITS=crop,gray,blur PROFILES=30mp OUT_DIR=results/raw-$c bash scripts/artifact/full.sh --skip-camera --skip-micro; done`; secondary: `PIN_CORES=16 PROFILES=12mp,30mp bash scripts/artifact/full.sh --skip-camera --skip-micro` | `results/raw-*/compress_*.log`, `results/paper/tab-scaling.tex` | near-linear speedup from 1 to 8 cores in one CCD |
| **Table `tab:real`** (App. C) | Real C2PA captures vs. pseudo-random frames of the same geometry (5 public captures, 11.4-60.1 MP) | `bash scripts/artifact/real_image.sh corpus/real/*.jp*g` + `python3 scripts/artifact/collect_real_image.py --out results/csv/real-image.csv results/real_image/summary.csv` | `results/real_image/summary.csv`, `results/csv/real-image.csv`, `results/paper/tab-real.tex` | `verified=true` for all proofs; prove time within noise of the pseudo-random frame |
| **Table `tab:new-edits`** (App. C) | Rotations, 4x/8x downscale, crop compositions and tone curves at 12 and 30 MP, 8 cores / 16 threads, three tiers | Section 7.2 | `results/csv/editor-results-new-edits.csv`, `results/paper/tab-new-edits.tex` | `verified=true`; proof bytes equal `bench/reference/editor-results-new-edits.csv` |
| **Table `tab:phone`** (App. C) | ZK prove and keyed verify on two Android phones (1 thread on the fastest core, and all cores) | Section 7.3 | `results/csv/phone-results.csv`, `results/paper/tab-phone.tex` | `verified=true`; proof bytes equal `bench/reference/phone-results.csv` |
| ISA comparison (Sec. 8.3 text) | AVX2-only build on the AVX-512 core, 30 MP crop and blur | `TIER=avx2 EDITS=crop,blur PROFILES=30mp bash scripts/artifact/full.sh --skip-camera --skip-micro` on the AVX-512 host | `results/csv/editor-results.csv`, `results/paper/stele-numbers.tex` (`\StIsa*`) | AVX-512 faster than the AVX2-only build on the same core |
| Soundness and constant-time claims | Tamper rejection (forged pixels, shifted crop, bad ML-DSA-65 signature, wrong profile, out-of-range remainder, non-canonical bytes, ZK fold/terminal tampering, cross-mode replay), golden proof digests, and AArch64 constant-time scan | `bash scripts/artifact/quick.sh`; optional `python3 tools/ct_scan.py` on an AArch64 build | `results/quick/unit_tests.log` | every listed test passes |

---

## 5. Setup & Installation

### Option A: Native Host Build (Recommended for Performance Reproduction)

Ensure `rustup` (which automatically reads `rust-toolchain.toml` and selects Rust `1.99.1`), `gcc`/`clang`, `ar`, `python3`, and `/usr/bin/time` are installed. From the repository root:

```bash
# Quick compile verification (offline, locked)
cargo check --all-targets --locked

# Release build targeting host CPU
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked
```

ISA tier flags used by `scripts/artifact/full.sh`:
- `TIER=avx2`: `RUSTFLAGS="-C target-cpu=x86-64-v3 -C target-feature=+aes,+pclmulqdq,+vpclmulqdq,+vaes,+bmi1,+bmi2,+adx"` and `STELE_NO_AVX512=1` (the AVX-512 kernels are compiled out)
- `TIER=avx512`: `RUSTFLAGS="-C target-cpu=x86-64-v4 -C target-feature=+avx512ifma,+avx512vbmi,..."` (see `full.sh`; `target-cpu=native` resolves to `znver4`/`znver5` on AMD Zen 4/5, where LLVM crashes on the NTT kernel)
- `TIER=native`: `RUSTFLAGS="-C target-cpu=native"` (non-AMD-Zen-4/5 hosts)
- `TIER=arm`: `RUSTFLAGS="-C target-cpu=neoverse-n1"` (or `RUSTFLAGS="-C target-cpu=generic -C target-feature=+neon,+aes,+sha2"` on other ARMv8-A CPUs via `ARM_RUSTFLAGS`)

### Option B: Clean-Room Docker Container (Functional Checks Only)

The container is for functional checks only (build, tests, tamper rejection, proof sizes and digests). Reproduce every timing and memory number natively on the host, with Option A and the pinning commands of Section 7, since a container can change the CPU target, the core placement and access to `perf`.

```bash
docker build -f docker/Dockerfile -t stele-artifact .
docker run --rm stele-artifact bash scripts/artifact/quick.sh
```

---

## 6. Kick-the-Tires (< 30 Minutes on a 4-Core / 8 GB Laptop)

Run the self-contained smoke test:

```bash
bash scripts/artifact/quick.sh
```

Optional overrides: `THREADS=4 BENCH_REPS=1 bash scripts/artifact/quick.sh`; `QUICK_EDITS="crop downscale2x" QUICK_MODES="1"` runs a subset.

What `quick.sh` checks:
1. Offline `--locked` release build of the library and binaries (`compress_bench`, `camera_bench`).
2. 20 targeted unit tests:
   - streaming camera working memory (< 32 KiB, size-independent) and equivalence to the two-level commitment;
   - FIPS 204 ML-DSA-65 KAT, sign/verify, and bit-flip tamper rejection;
   - registered profile registry invariants and exact proof-size formulas;
   - golden digests of non-ZK proofs, non-ZK fold levels, profile digests and a 3 MP ZK crop proof under a fixed seed;
   - soundness / tamper rejection in both modes (forged pixels, bad signatures, unregistered profiles, out-of-range remainders, malformed wire bytes, ZK fold and terminal tampering, cross-mode replay).
3. End-to-end camera commitment, ML-DSA-65 signature, proof and verification for all seven edits (crop, grayscale, 3x3 blur, resize to 1080p, redaction, crop+redaction, 2x downscale) on the registered **3 MP** profiles, non-ZK and ZK (`compress_bench`, 14 runs). Non-ZK runs sign deterministically (`STELE_BENCH_DIGEST=1`), so their proofs are byte-reproducible.
4. Small camera-signer smoke run (`CAM_MP=1`) via `camera_bench`.
5. `scripts/artifact/check_expected.py`: every run verified; proof sizes and per-component sizes equal `bench/reference/`; non-ZK proof digests equal `bench/reference/proof-digests.csv`; Module-SIS estimator equals the grid in `tools/msis_table.txt`.
6. Prints an explicit `PASS` / `FAIL` summary table and exits `0` iff every check passes.

Measured: 18/18 checks PASS (101 expected-output checks, 0 WARN) on an AMD EPYC 9755 (AVX-512 build), an AMD EPYC 7763 (AVX2 build) and a Neoverse-N1 (NEON build), with identical proof sizes and non-ZK proof digests on all three; wall time after the build 3 min (EPYC 9755), 6 min (EPYC 7763) and 10 min (Neoverse-N1). The full matrix of `full.sh` (42 configurations, 5 timed runs each) passes 329 checks and reproduces the reference medians within 10% (median ratio 0.99) on the EPYC 9755.

---

## 7. Full Reproduction Workflow

### 7.1 Editor Benchmarks (seven headline edits, both modes, 3/12/30 MP) and the Camera Signer

```bash
bash scripts/artifact/full.sh                       # tier from the CPU: avx512, avx2 or arm
TIER=avx2 bash scripts/artifact/full.sh             # AVX2 tier (x86-64-v3 build, AVX-512 gated off)
EDITS=crop,downscale2x PROFILES=12mp BENCH_REPS=1 bash scripts/artifact/full.sh   # reduced
REAL_JPEG=/path/to/capture.jpg bash scripts/artifact/full.sh                       # + real image
```

`full.sh` runs every headline configuration: 7 edits x {non-ZK, ZK} x {3, 12, 30} MP with the registered profile and canonical geometry of each size (3 MP = 2048x1536, 12 MP = 4000x3000, 30 MP = 6000x5000; crop and redaction boxes as in the paper). Each run is pinned with `tools/ccd_pin.sh` to 8 physical cores of one L3 domain and their SMT siblings (16 threads, the paper's headline configuration; `PIN_CORES`, `SMT`, `THREADS` override it) and reports the median of `BENCH_REPS=5` timed runs after 1 warm-up, with peak RSS from `/usr/bin/time -v`. It then runs the camera signer (`bench_camera.sh` at 12 and 30 MP on 4 cores of one L3 domain (`CAMERA_CPUS`), AES CE and `STELE_NO_AES_CE=1`), the ML-DSA-65 micro-benchmark, and, with `REAL_JPEG`, the real-image pipeline of Section 7.5 below. A failed run is reported and the remaining runs continue; the script exits non-zero if any step or check failed.

Outputs:
- `results/raw/compress_<mp>_<edit>_<nonzk|zk>_<tier>.log`: hardware provenance (`stele_tier`, `lscpu`, kernel, `rustc`, pinned CPUs and L3 domains), the `compress_bench` CSV row, `PROOF_DIGEST` / `PROOF_BREAKDOWN` lines and `/usr/bin/time -v`. These are the logs `scripts/artifact/collect_results.py` reads.
- `results/csv/editor-results.csv`, `proof-breakdown.csv`, `camera-results.csv`, `camera-signer.csv`: the reference CSV formats of `bench/reference/`.
- `results/paper/`: `make_paper_numbers.py --fresh-editor results/csv/editor-results.csv` output; the run replaces the headline AVX-512 rows (or, with `TIER=avx2`, the AVX2 rows) of `tab-headline.tex` and of every macro derived from them; other configurations keep the reference rows. On `TIER=arm` the camera rows are replaced too.
- `results/csv/check_expected.txt`: the expected-output check of Section 8 below.

The 1 MP rows of `editor-results.csv` (Table `tab:res-scaling`; crop and blur, both modes) use the derived profile of a 1000x1000 frame and 15 timed runs: `E2E_EDIT=crop|blur E2E_ZK=0|1 E2E_PROFILE=derived E2E_W=1000 E2E_H=1000 E2E_THREADS=16 BENCH_REPS=15` with `compress_bench`, pinned as above.

### 7.2 Additional Edits (Table `tab:new-edits`)

Rotation by 90/180/270 degrees (optionally after a crop), 4x and 8x downscale, crop followed by grayscale, blur, resize or 2x/4x/8x downscale, and public monotone tone curves (brightness, contrast, levels, gamma) on the full frame or a crop window. These edits have no registered profile: `compress_bench` takes the profile from the deterministic profile builder (Section 7.5). The loop below writes one log in the format `collect_results.py` reads (provenance block, then one `== bench <item> ==` block per run; the item names the tone curve). Build with the `RUSTFLAGS` of the tier (Section 5) and set `TIER` to `avx512`, `avx2` or `arm`; an AVX2 build on an AVX-512 host is labelled `avx2-isa`.

```bash
cargo build --release --locked --bin compress_bench
mkdir -p results/raw results/csv
run() { echo "== bench $* =="; env "$@" E2E_THREADS=16 bash tools/ccd_pin.sh --smt on 8 -- \
          /usr/bin/time -v target/release/compress_bench 2>&1; }
{ echo "== provenance =="; lscpu; echo "stele_tier=$TIER"
  for P in hc12mp hc30mp; do for Z in 1 0; do
    for E in rotate90 rotate180 rotate270 down4 down8 crop_gray crop_blur crop_resize crop_down2 crop_down4 crop_down8; do
      run E2E_EDIT=$E E2E_ZK=$Z E2E_PROFILE=$P
    done
    for T in brightness:32 contrast:3/2 gamma:1/2 levels:16/235; do
      run E2E_EDIT=tone E2E_TONE=$T E2E_ZK=$Z E2E_PROFILE=$P
    done
    run E2E_EDIT=tone E2E_TONE=contrast:3/2 E2E_TONE_CROP=1 E2E_ZK=$Z E2E_PROFILE=$P
  done; done; } > results/raw/newedits.log
python3 scripts/artifact/collect_results.py results/csv/editor-results-new-edits.csv results/raw/newedits.log
```

The reference CSV is regenerated from the shipped raw logs (one per tier: AVX-512 and the AVX2 build on the EPYC 9755, AVX2 on the EPYC 7763) by

```bash
python3 scripts/artifact/collect_results.py bench/reference/editor-results-new-edits.csv \
  bench/reference/raw/newedits-*-31b5b76e.log
```

### 7.3 Phone Verifier Tier (Table `tab:phone`)

The paper's phone numbers come from two rented Android phones (Google Pixel 8a, Tensor G3; Google Pixel 10, Tensor G5). Cross-build a static AArch64 binary (needs `aarch64-linux-gnu-gcc`; `build.rs` picks it as the C compiler for this target):

```bash
rustup target add aarch64-unknown-linux-gnu
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
RUSTFLAGS="-C target-cpu=cortex-a76 -C target-feature=+crt-static" \
  cargo build --release --locked --target aarch64-unknown-linux-gnu --bin compress_bench
```

Push `target/aarch64-unknown-linux-gnu/release/compress_bench` to the phone (`adb push ... /data/local/tmp/`) and run each edit in ZK mode at `E2E_PROFILE=hc12mp` and `hc30mp`:

```bash
E2E_ZK=1 E2E_EDIT=<edit> E2E_PROFILE=<profile> E2E_THREADS=<nproc> VERIFY_THREADS=<nproc> \
  STELE_BENCH_VERIFY_CPU=<fastest core> BENCH_REPS=5 BENCH_COMMIT_REPS=0 \
  ./compress_bench > <profile>-<edit>.stdout
```

The edits are the seven headline edits, `rotate90`, `down4`, `down8`, `crop_gray`, `crop_blur`, `crop_resize`, `crop_down2`, and three tone runs (`E2E_TONE=contrast:3/2` on the full frame and with `E2E_TONE_CROP=1`, and `E2E_TONE=gamma:1/2`). Prove and the all-core keyed verify use every core; `STELE_BENCH_VERIFY_CPU` pins the 1-thread keyed verify to the core with the highest maximum frequency (from `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`). Put the logs of one phone in one directory with a `device.txt` whose first line reads `model=<model> soc=<SoC> mfr=<maker> ...`, then

```bash
python3 scripts/artifact/collect_phone.py bench/reference/phone-results.csv \
  bench/reference/raw-phone/pixel8a-31b5b76e bench/reference/raw-phone/pixel10-31b5b76e
```

regenerates the reference CSV from the shipped logs.

### 7.4 Camera-Side Benchmark (A35 Board and ARM Proxy)

`full.sh` runs this step at 12 and 30 MP (logs `results/raw/camera_{12,30}mp_{aesce,no_aesce}.log`). Standalone, on any 4-core aarch64 Linux board (the paper's numbers come from the RK3308B board) or another Linux host for portable testing:

```bash
# Runs pinned 4-core camera_bench twice: AES-CE enabled and STELE_NO_AES_CE=1
CPUS=0-3 CAM_MP=30 BENCH_REPS=5 bash scripts/artifact/bench_camera.sh
python3 scripts/artifact/collect_camera.py --results results/csv/camera-results.csv \
  --signer results/csv/camera-signer.csv results/raw/camera_*.log
```

On a physical 4-core Cortex-A35 board (such as the Rockchip RK3308B ArmSoM P2 Pro used for the paper's camera numbers), build a static binary (`-C target-cpu=cortex-a35 -C target-feature=+crt-static`), run `bench_camera.sh` at 12 and 30 MP, and build `tools/jpegdec/` against `libjpeg-turbo 3.0.4` to measure 4-core restart-band JPEG decoding (collected by `scripts/artifact/collect_decode.py`); `scripts/artifact/collect_camera_ablation.py` collects the A35 kernel ablation summarized in `bench/reference/camera-ablation.md`. `scripts/artifact/project_camera.py` is an optional analytical projection of Neoverse-N1 timings to a 4x Cortex-A35; the paper does not use it.

### 7.5 Arbitrary Geometries, Real Camera JPEGs, and Security Constants

Profiles are not tied to one image size or edit rectangle. The edit description (geometry, crop or redaction rectangle, resize target, rotation, downscale factor, tone curve and window) is part of the public statement; a registered profile admits every statement that fits its capture capacity, and any other statement gets a derived profile computed deterministically from it (`src/profile_builder.rs`; the verifier calls `profile_builder::edit_profile_for_statement`, so no registry entry is needed). Every derived matrix reaches `beta_SVP >= 500`, and every ZK profile, registered or derived, must keep each ZK witness within its 16-bit (Fold 6: 32-bit) storage type for all valid witnesses and challenges; the builder rejects any design that fails this zero-abort gate. Inspect or derive profiles with:

```bash
cargo run --release --locked --bin stele_profiles -- dump                      # every registered profile as JSON
cargo run --release --locked --bin stele_profiles -- derive 4080 3072 gray zk  # the profile of one statement
cargo run --release --locked --bin stele_profiles -- ledger all                # knowledge-error ledger rows
cargo run --release --locked --bin stele_profiles -- vk                        # verifier-key size per profile
```

`derive` accepts every edit family (`crop_rotate`, `downscale`, `crop_gray`, `crop_blur`, `crop_resize`, `crop_downscale`, `tone` with `curve=...`; see the header of `src/bin/stele_profiles.rs`). `ledger` prints one Markdown row per statement (`r_0`, fold arities, `M_ck`, `log2 K-hat`, the per-query and checkpoint errors, and the ZK zero-abort chain) for the additional-edit benchmark statements (`bench`), the real-capture geometries (`real`), or both plus every registered profile (`all`); `bench/reference/profiles-ledger.txt` is the reference output of `ledger all`.

End-to-end run on a real camera JPEG (canonical libjpeg-turbo 3.0.4 islow decode with fancy upsampling, camera commitment and ML-DSA-65 signature, edit, proof, verification under the statement-derived profile, lossless PPM/PGM of the verified edited image, and a pseudo-random frame of the same geometry for comparison):

```bash
EDITS="crop gray redact blur" MODES="0 1" THREADS=16 BENCH_REPS=5 \
  bash scripts/artifact/real_image.sh /path/to/camera.jpg      # -> results/real_image/summary.csv
```

`compress_bench` accepts the same inputs directly: `E2E_INPUT=<frame.ppm or raw RGB>`, `E2E_OUTPUT=<edited.ppm>`, `E2E_PROFILE=derived`. The five public C2PA captures of Table `tab:real` ship in `corpus/real/` (licences and digests in `corpus/SOURCES.md` and `corpus/real.sha256`): `bash scripts/artifact/real_image.sh corpus/real/*.jp*g`, then `python3 scripts/artifact/collect_real_image.py --out results/csv/real-image.csv results/real_image/summary.csv`.

The paper's Module-SIS table, arity table, and knowledge-error terms are regenerated from the code's profile parameters by

```bash
python3 scripts/artifact/recompute_constants.py [--paper <paper dir>] [--strict]   # -> results/constants/{msis,arity,ledger}.csv, report.txt
```

which runs `stele_profiles dump` and `stele_profiles ledger all` (or reads `--json` and `--ledger`), cross-checks `tools/msis_table.txt`, recomputes the ledger bounds from their integer columns (with `--strict`, any unsafe rounding is an error), and, with `--paper`, reports every cell that differs from the paper's tables (including `tab:msis`, `tab:app-arity`, and `tab:app-zk-ledger`). An independent SageMath cross-check of all 1,059 Module-SIS instances against `malb/lattice-estimator` is in `tools/lattice_estimator/` (see `tools/lattice_estimator/README.md`).

### 7.6 Regenerating CSVs & LaTeX Tables

Every number in the paper's evaluation tables, headline ranges and derived ratios is generated, never typed by hand:

```bash
python3 scripts/artifact/make_paper_numbers.py --out <paper>/generated --check
```

The script (Python 3 standard library only, < 1 s) reads the CSVs of `bench/reference/` (see `bench/reference/README.md` for hardware specs and inventory: editor, additional edits, phones, camera, signer working memory, decode, ablation, real captures, proof breakdown), the profile dump and ledger, `baselines/reference/summary.csv` and `baselines/reference/camera-board.csv`; its docstring lists every input and the flag that overrides it. It writes:

- `stele-numbers.tex`: one `\newcommand` per number quoted in the abstract, introduction, evaluation and conclusion (for example `\StZkProveThirtyMax`), each with a comment naming its source rows;
- `tab-*.tex`: the data rows of the generated tables (`tab-intro`, `tab-camera`, `tab-headline`, `tab-scaling`, `tab-res-scaling`, `tab-baselines`, `tab-camera-baselines`, `tab-real`, `tab-new-edits`, `tab-phone`, `tab-arity`); the paper keeps captions, headers and notes. It also writes `tab-mac.tex` from the macOS rows of `bench/reference/editor-results-mac-m4pro.csv` (`--mac`); the paper does not use it.

Editor rows are keyed by (tier, host, hardware threads, mode, edit, size); threads are hardware threads (SMT2, cores = threads / 2). Configurations: headline AVX-512 (`epyc9755`, 16 threads = 8 cores in one CCD, 1/3/12/30 MP), headline AVX2 (`epyc7763`, 16 threads, 12/30 MP), ISA-only (`avx2-isa` on `epyc9755`, 16 threads, 30 MP crop and blur), secondary (`epyc9755`, 32 threads, `StSec*` macros), and core scaling (`epyc9755`, 2-32 threads, 30 MP crop/gray/blur, `StScale*` and `StFigScale*`). The additional edits use the three tiers of `editor-results-new-edits.csv` at 16 threads. Every macro, including the comparisons with prior systems (`StRatio*`, `StFigZk*`, the Stele rows of `tab-baselines.tex`), uses the headline `epyc9755` 16-thread configuration, the platform on which every baseline also ran.

The header of `stele-numbers.tex` states the units (s; KB = 10^3 B; GiB for editor and baseline memory; MiB for camera memory), the camera platform (4x Cortex-A35 board at 1.104 GHz, measured, not projected) and the pairing rule for ratios against baselines (same edit and nominal size, headline `epyc9755` 16-thread rows). `--check` exits with status 1 if any expected profile or row is missing, or if a `camera-board.csv` row is inconsistent (measured and `fits_512mb` flags, RSS) or disagrees with `camera-results.csv` on Stele's camera rows; without it, missing values are rendered as a bold `??` and listed on stderr.

To rebuild the tables from your own run, pass the `collect_results.py` CSV of that run (one tier, one thread count); it replaces the headline AVX-512 rows (`--fresh-as head512`, default) or the headline AVX2 rows (`--fresh-as head2`), whatever CPU it ran on, and the generated header records the substitution. `full.sh` does this automatically; fresh additional-edit and phone CSVs go in through `--new-edits` and `--phone`:

```bash
python3 scripts/artifact/collect_results.py results/csv/editor-results.csv results/raw/compress_*.log
python3 scripts/artifact/make_paper_numbers.py --out results/paper \
  --fresh-editor results/csv/editor-results.csv --fresh-as head512
```

`scripts/artifact/make_tables.py --raw-dir results/raw --csv-dir results/csv --tex-dir results/tables` is an optional generic parser that turns raw logs of `compress_bench`, `camera_bench`, `bench` and `baselines/*/reproduce.sh` into normalized CSVs and LaTeX snippets; the paper's tables come from `make_paper_numbers.py`.

### 7.7 Same-Hardware Prior-System Baselines

See `baselines/README.md` for pinned 40-character upstream commits, licenses, and caveats. Every baseline defaults `CPUS` to the 8-core CCD set of `tools/ccd_pin.sh` (16 threads with SMT, the platform of Stele's headline), so editor-side comparisons run on the same cores. Run any baseline directly on a Linux host (no Slurm required):

```bash
SIZES="1MP" bash baselines/hyperveritas/reproduce.sh | tee results/raw/baseline_hyperveritas.log
# 1, 12 and 30 MP sweep (VerITAS Mode 1 needs 80 GiB at 30 MP):
SIZES="1MP 12MP 30MP" bash baselines/veritas-mode1/reproduce.sh | tee results/raw/baseline_veritas_mode1.log
```

### 7.8 Raw Logs

`editor-results.csv` ships as medians; its `log` column names the source log of every row. The additional-edit and phone CSVs ship with their raw logs (`bench/reference/raw/`, `bench/reference/raw-phone/`), from which `collect_results.py` and `collect_phone.py` regenerate them byte for byte (Sections 7.2 and 7.3).

---

## 8. Expected-Output Checks & Tolerances

```bash
python3 scripts/artifact/check_expected.py --raw-dir results/raw --tier avx512 --check-msis
```

Expected values are read from `bench/reference/`, never typed into the script.

- **Zero tolerance (FAIL on any discrepancy):**
  - `verified == true` for every edit run.
  - Proof bytes equal `bench/reference/editor-results.csv` for every registered profile at its canonical geometry: 42 profiles (7 edits x {non-ZK, ZK} x {3, 12, 30} MP), e.g. 30 MP crop 130,476 B (non-ZK) and 286,568 B (ZK). ZK proofs have a fixed length too: rejection sampling only changes coin values, and every serialized field has a fixed width (`compress_bench` asserts equal lengths across repetitions; all reference runs on five CPU models agree).
  - Header, fold and terminal sizes and every `PROOF_BREAKDOWN` component equal `bench/reference/proof-breakdown.csv`.
  - Non-ZK proof digests (`STELE_BENCH_DIGEST=1`) equal `bench/reference/proof-digests.csv`; the proof bytes are identical across ISAs (AVX-512, AVX2, NEON), thread counts and runs.
  - ML-DSA-65 signature 3,309 B, camera commitment 2,560 B, 64-hex camera and edit profile digests, one camera digest per camera profile.
  - Streaming-signer working memory equals `bench/reference/camera-signer.csv` (9,584 B at 12 and 30 MP) and is below 32 KiB for every geometry.
  - `--check-msis`: `tools/msis_estimate.py` reproduces the reference grid of `tools/msis_table.txt`.
- **Hardware-tolerant bands (WARN; FAIL only with `--strict-perf`):** prove time at most 1.25 x the headline reference median of the same profile x a tier factor (2 for AVX-512, 3 for `native`, 4 for AVX2, 6 for ARM) x 16 / threads (when fewer than 16 threads run); peak RSS at most 1.5 x the reference + 0.1 GiB.

---

## 9. Anonymized Archive Generation & Licensing

To build a clean, double-blind submission tarball (excluding `.git`, `results/`, `target/`, and cluster wrappers) and run the automated identifying-string deny-list audit:

```bash
# Dry-run: list staged files and run the deny-list scan without writing a tarball
bash scripts/artifact/make-archive.sh --dry-run

# Produce the anonymized tarball
bash scripts/artifact/make-archive.sh --out stele-artifact.tar.gz
```

Stele (including `baselines/native-poseidon/`) is dual-licensed under **MIT OR Apache-2.0** (see `LICENSE`). Vendored FIPS 204 ML-DSA-65 sources in `vendor/mldsa/` retain their upstream licenses (`vendor/mldsa/LICENSE` and `vendor/mldsa/aarch64/LICENSE`). Benchmark frames are deterministically generated pseudo-random RGB arrays. The five public C2PA captures in `corpus/real/` ship unmodified under their own licences (attribution in `corpus/SOURCES.md`). `CITATION.cff` carries an anonymous placeholder during double-blind review and will be updated with the final author list and permanent Zenodo DOI at camera-ready.
