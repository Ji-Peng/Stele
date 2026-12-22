# Image-Provenance Baseline Reproduction Harness

Same-hardware reproduction scripts for the prior image-provenance proof systems compared against `stele`. Every editor number of Stele and every baseline editor-side number runs on the same platform: 8 AMD EPYC 9755 cores with SMT (16 threads) pinned inside one CCD (32 MB L3) via `tools/ccd_pin.sh --smt on 8`. Camera-side numbers are measured on the 4x Cortex-A35 RK3308B board. Sizes are 1 MP (scaling), 12 MP and 30 MP. All baseline numbers are single runs, not medians of 5.

## Systems Overview

| System | Repo URL | Pinned Commit | License | Edits Supported | Max Image Size | Toolchain | What We Measure | Known Caveats |
|---|---|---|---|---|---|---|---|---|
| **VerITAS Mode 1** (`veritas-mode1`) | `https://github.com/zk-VerITAS/VerITAS` | `9947301146297c883e3c515c367e264eaee24178` | None specified | `hash` (Ajtai + Plonky2 FRI preimage); edits shared with Mode 2 (`crop`, `grayscale`, `blur`, `resize`) | 30 MP (`DEGREE=2^24` at 12 MP / ~40 GB RSS; `DEGREE=2^25` at 30 MP / ~80 GB RSS ZK) | Rust nightly (`nightly-2026-05-22`, `plonky2 0.2.2`), Python 3 | Camera Ajtai+Poseidon hash time & RSS; Mode 1 `R_VH` prove time, verify time, proof bytes, peak RSS | Upstream hardcodes `PIXELS`/`EXPONENT`/`DEGREE` as compile-time constants in `examples/veritas.rs` (single channel; paper assumes 3 RGB channels proved in parallel) and omits a standalone camera binary and proof-byte printout. `reproduce.sh` patches constants per size (`12MP` uses exact `PIXELS=12000000` = `4000x3000` padded to `DEGREE=2^24=16777216`), adds exact FRI proof-byte accounting, and adds `examples/camera_ajtai.rs` using upstream's exact LCG parameters. Default `VERITAS_ZK=true` (set `false` for non-ZK). At 12 MP (~40 GB RSS) and 30 MP (~80 GB RSS), run on a host with at least 128 GB RAM (or use `SIZES="1MP"` on smaller hosts). |
| **VerITAS Mode 2** (`veritas-mode2`) | `https://github.com/zk-VerITAS/VerITAS` | `9947301146297c883e3c515c367e264eaee24178` | None specified | `crop`, `grayscale`, `blur`, `resize` (+ `commit` camera FRI PCS) | 30 MP (`6000x5000`: crop `3008x2512`, resize to `1920x1080`, blur over a `1000x1000` window); 12 MP (`4000x3000`: crop `2000x1504`, resize to `1920x1080`, blur over a `1000x750` window) | Rust nightly (`nightly-2026-05-22`, `plonky2 0.2.2`) | Camera 3-channel FRI `PolynomialBatch::from_coeffs` time, cap bytes & RSS; per-edit Plonky2 prove time, verify time, proof bytes (uncompressed proof minus public inputs), peak RSS | **Does not bind the edit to the camera commitment in upstream code:** upstream only releases standalone Plonky2 edit circuits (`examples/{crop,gray,blur,resize}.rs`) with no cross-polynomial copy-constraint binding to the Mode 2 FRI camera commitment and no standalone camera binary. `crop`, `blur`, and `resize` are single-channel circuits (only `gray` is 3-channel RGB), and `examples/resize.rs` contains commented-out 30 MP constants requiring `count=1` regex patching. `reproduce.sh` adds `examples/camera_fri_commit.rs` and runs lighter `crop`/`resize` before `grayscale`/`blur`. Peak RSS at 12 MP: `commit` 13.9 GiB, `crop` 16.4 GiB, `resize` 62.5 GiB, `blur` 124.1 GiB, monolithic `grayscale` 246.7 GiB; at 30 MP `blur` needs 251.0 GiB and `grayscale` 508.5 GiB, so these rows need a node with more than 512 GB of RAM. |
| **HyperVerITAS** (`hyperveritas`) | `https://github.com/glgreiner/HyperVerITAS` | `915c48a29252067121832ea9c51fdaff5ec9a961` | MIT | `crop` (50%), `grayscale` (`blur`, `resize` skipped) | 12 MP (`4000x3000` zero-padded to `2^24` pixels) and 30 MP (`4000x7500` zero-padded to `2^25` pixels); supports `2^19`..`2^25` | Rust nightly (`nightly-2026-05-22`), Python 3 (`numpy`, `Pillow`), git submodules (`hyperplonk`, `plonkish_basefold`) | Camera PCS commit (`com_hash_*`) time & RSS; full-system prove time, verify time, proof bytes, peak RSS (`hv_crop_*`, `hv_gray_*`) | Requires power-of-two pixel counts: `1MP -> 2^20`, `12MP` -> `4000x3000` zero-padded to `2^24`, `30MP` -> `4000x7500` zero-padded to `2^25` (how HyperVerITAS proves a 30 MP photo). `4MP -> 2^22`, `8.4MP -> 2^23` and `16.8MP -> 2^24` are optional extra sizes. Default `HV_PCS=brakedown` (Mersenne-127 Brakedown, headline PQ config); set `HV_PCS="brakedown pst"` to also benchmark PST/Multilinear KZG. Upstream `images/helper.py` generates all sizes `19..25` in pure Python loops (~6.6 GB); `reproduce.sh` uses a vectorized NumPy generator for requested `$SIZES` only. At `2^25`, `crop` peaks near 92 GB RSS and `grayscale` near 115 GB RSS. |
| **VIMz** (`vimz`) | `https://github.com/zero-savvy/vimz` (branch `pets-2025-artifact`) | `9505c178cd7767bdbd74857617a6968df699d8de` | MIT | `hash` (camera/IVC commitment), `crop` (`fixedcrop`), `grayscale`, `blur`, `resize` (+ contrast, brightness, sharpness) | 4K (`3840x2160`, 8.29 MP); 12 MP and 8K/30 MP circuits omitted from repo | Rust stable (`nova-snark 0.23`, `nova-scotia 0.5`), `circom v2.2.1`, Node.js v16+, `g++`/`make`/`libgmp`/`nasm`/`nlohmann-json` (auto-falls back to `.wasm` witness gen), Python 3 | IVC hash (`hash_step`) + per-edit Nova prove time (`RecursiveSNARK + CompressedSNARK::prove`), verify time (`CompressedSNARK::verify`), bincode proof bytes, peak RSS | Must pin `pets-2025-artifact` (upstream `master` is WIP Sonobe refactor). Only `HD` (`1280x720`, 0.92 MP -> run for `1MP`) and `4K` (`3840x2160`, 8.29 MP -> pass `SIZES="1MP 4K"`) circom circuits exist; `4MP`, `12MP`, and `30MP` are skipped with reason (`4K` is the largest size VIMz runs). Circuit compilation takes minutes-to-hours on first run (cached across reruns). `4K/transformation_grayscale.json` is omitted upstream (synthesized by `reproduce.sh`, where `grayscale_step_4K.wasm` fails upstream witness lookup; `crop` at 4K and both `crop`/`grayscale` at HD succeed). Proof bytes are measured with `bincode` (binary), next to upstream's JSON file. |
| **Trust Nobody / TilesProof** (`tilesproof`) | `https://github.com/pierpaolodm/Privacy-PreservingProofs4EditedPhotos` | `da4d23d70475b48ad134b0cfa40b70d643f65e81` | None specified | `crop`, `grayscale`, `resize` (`TilesProof-MT` Poseidon; `TilesProof-C2PA` SHA-256 circuits also present); `blur` skipped | 12 and 30 MP via `N` independent Groth16 tiles of `33x1025` (32 tiles at 1 MP, 356 at 12 MP, 886 at 30 MP; 64 tiles of `33x2049` at 4 MP) | Rust stable (`circom v2.2.1`/`v2.2.3`), Node.js v16+ (`NODE_OPTIONS=--max-old-space-size=65536`), `snarkjs@0.7.6`, `circomlib@2.0.5`, `circomlibjs@0.1.7`, Python 3 (`numpy`, `Pillow`), `rapidsnark` (native Groth16 prover and verifier, C++, built by `reproduce.sh` at a pinned commit), PSE `ppot_0080_21.ptau` (~2.4 GB) | Camera tile Poseidon Merkle root time & RSS; per-size tile Groth16 setup (once/shape), total prove time, total verify time, proof bytes (256-byte binary Groth16 proof per tile, times `N`), max peak RSS | Upstream only wires `resize_and_hash.circom` in `generate_proof.py`, hardcodes an absolute `node_modules` path in `crop.circom`/`grayscale.circom`, has an indexing bug `i*height+j` in `grayscale.circom`, hardcodes `CIRCOMLIB_PATH` and `/bin/prover`, and uses TensorFlow for resize. `reproduce.sh` patches all paths/bugs in the workdir, composes `crop_and_hash`/`grayscale_and_hash`, uses exact integer subsampling matching `resize.circom`, fetches PSE's `ppot_0080_21.ptau` (`grayscale_33x1025` has 1.30M constraints and requires `pot21`), and builds `rapidsnark` user-locally (native prover, verified with rapidsnark's verifier; the WASM + `snarkjs` path is only a fallback that auto-skips `4MP`/`12MP`/`30MP` unless `TILES_FULL=1`). At 12 MP and 30 MP, proving takes several hours per edit. |
| **ZK-IMG** (`KHSS22`) | None (no official public code) | N/A | N/A | N/A (paper: crop, resize, color, conv; max 720p) | 0.92 MP (720p) in paper | Halo2 (unreleased) | Not runnable (quote paper Table 4/5) | Official implementation was never released (also confirmed in Eva, IEEE S&P 2025 §7). Excluded from runnable scripts. |
| **Eva** (`ZYO+25`) | `https://github.com/winderica/eva` | `291b40442f3254f67b750c03b90d5d722483643e` | MIT (Sonobe fork) | Video-only (H.264 macroblock edit/encode) | 720p video (3600 frames) | Rust + CUDA (`icicle` GPU MSM) + JM H.264 extracted dataset | Excluded (not CPU still-image) | Strictly targets H.264 video streams requiring JM-extracted macroblock/prediction/DCT datasets from Hugging Face and an NVIDIA CUDA GPU (`>=64 GB` RAM + GPU). Cannot run on arbitrary RGB still images or CPU-only hosts. |
| **zk-Cinema** (`FGZ+26`) | `https://github.com/sashafrolov/zk-Cinema` | `f6de0708a614286cd9bb21c3ae89e8c17468b4a0` | MIT (`spartan-experiments`) / None specified at root | Video-only (multi-frame 720p NeutronNova) | 720p video (3600 frames) | Rust + FFmpeg + `ppot_0080_24.ptau` | Excluded (not still-image) | Core `neutronnova_implementation` folds multi-frame 720p H.264 video sequences (`video_data/decomposed_frames`). Its `monorepo/` only re-wraps VerITAS, HyperVerITAS, VIMz, and Trust Nobody in Docker. |

## CSV Output Schema

Every `reproduce.sh` emits machine-readable lines to stdout:

```text
RESULT,<system>,<edit>,<size>,<phase>,<seconds>,<proof_bytes>,<peak_rss_kb>
SKIP,<system>,<edit>,<size>,<reason>
```

- `<phase>` is one of `camera`, `prove`, `verify`.
- `<proof_bytes>` is commitment/digest size for `camera`, serialized proof size for `prove`, and `0` (or proof size) for `verify` (`NA` if unavailable).
- For combined prove+verify binaries (VerITAS, HyperVerITAS, VIMz), `peak_rss_kb` is process-wide `Maximum resident set size (kbytes)` from `/usr/bin/time -v` (dominated by proving) on `prove` and `NA` on `verify`.
- Every timed invocation is pinned via `taskset -c "$CPUS"` and wrapped in `/usr/bin/time -v`. `CPUS` defaults to the 8-core set of `tools/ccd_pin.sh --print 8` (8 physical cores of one CCD plus SMT siblings, 16 CPUs; fallback: the affinity mask), and each `reproduce.sh` sets `RAYON_NUM_THREADS` and `OMP_NUM_THREADS` from the CPU count. Pass `CPUS=...` to override CPU placement on any Linux host.
- **Reference CSV (`baselines/reference/summary.csv`):** the `RESULT` rows of single runs at the geometries of the table above (HyperVerITAS also at the optional 8.4 and 16.8 MP sizes).

## Running Locally on Linux

Run directly from the repository root (no Slurm or cluster helper required):

```bash
mkdir -p results/raw

# Smoke test on 1 MP (fits in ~8-16 GB RAM); CPUS defaults to the 8-core CCD set of tools/ccd_pin.sh
SIZES="1MP" bash baselines/hyperveritas/reproduce.sh | tee results/raw/baseline_hyperveritas.log

# 1, 12 and 30 MP sweep (VerITAS Mode 1 needs 80 GiB at 30 MP; Mode 2 up to 509 GiB, see above)
SIZES="1MP 12MP 30MP" bash baselines/veritas-mode1/reproduce.sh | tee results/raw/baseline_veritas_mode1.log
SIZES="1MP 12MP 30MP" bash baselines/veritas-mode2/reproduce.sh | tee results/raw/baseline_veritas_mode2.log
SIZES="1MP 12MP 30MP" bash baselines/hyperveritas/reproduce.sh  | tee results/raw/baseline_hyperveritas.log
SIZES="1MP 4K"        bash baselines/vimz/reproduce.sh          | tee results/raw/baseline_vimz.log
SIZES="1MP 12MP 30MP" bash baselines/tilesproof/reproduce.sh    | tee results/raw/baseline_tilesproof.log
```

Filter results with `grep -E '^(RESULT|SKIP),' results/raw/baseline_*.log`, or parse them into CSV/LaTeX tables via `python3 scripts/artifact/make_tables.py`.

## Camera Phase

The camera processor is the 4x Cortex-A35 RK3308B board (ArmSoM P2 Pro, 1.104 GHz, 487 MB RAM, no swap). Frozen board measurements are in `baselines/reference/camera-board.csv` (columns `board_seconds`, `board_rss_kb`, `fits_512mb`). Systems whose camera phase does not fit 512 MiB (VerITAS Mode 2, HyperVerITAS) are not run on the board; their 4-core Neoverse-N1 peak RSS (`n1_rss_kb`, recorded in `baselines/reference/camera-arm.csv`) is the evidence, and `fits_512mb` is `no`.

**Measurement.** `CAMERA_ONLY=1 CAM_REPS=5 CAM_WARMUP=1 CAM_PERF=1` in each `reproduce.sh` (helpers in `camera_lib.sh`): 1 warm-up and 5 measured runs, time = the binary's own timer around the camera computation (input generation and loading excluded), median of the 5; peak RSS = maximum `Maximum resident set size` of `/usr/bin/time -v` (whole process, frame included); IPC = instructions / cycles of `perf stat` over the measured runs (whole process, so it serves only as a sanity check). `CAMRUN` lines in the logs hold every run.

**Camera phases.**

| System | Phase | What runs | Threads |
|---|---|---|---|
| VerITAS Mode 1 | `hash` / `hash-4t` | `examples/camera_ajtai.rs`: upstream LCG Ajtai hash (128 rows) of 3 channels + Poseidon digest | 1 (upstream sequential loop) / 4 (`CAM_THREADS=4`: pixel ranges with LCG jump-ahead, same digest) |
| VerITAS Mode 2 | `commit` | `examples/camera_fri_commit.rs`: Plonky2 `PolynomialBatch::from_coeffs` of 3 channels (IFFT, LDE, Merkle tree; `VERITAS_ZK=true`) | rayon, 4 |
| HyperVerITAS | `commit` | upstream `com_hash_brakedown` (Brakedown over Mersenne-127, 3 channels); RSS includes the JSON image load | rayon, 4 |
| TilesProof | `hash` | upstream-library camera hashing: circomlibjs Poseidon in Node.js | 1 |
| TilesProof | `hash-native` | `native-poseidon tiles`: Rust port of the same tile sponge and Merkle tree | 4 (tiles) |
| VIMz | `hash-native` | `native-poseidon vimz`: the image hash the camera signs (`hash_step.circom` row-hash chain, circom's vesta prime) | 4 (rows) |
| Stock C2PA | `sha256`, `sha256-noce`, `ecdsa-p256-sign`, `total`, `total-noce` | OpenSSL SHA-256 over the JPEG (crypto extensions, and `OPENSSL_armcap=0`), one ECDSA P-256 signature | 1 |

`native-poseidon/` implements circomlib's optimized Poseidon (sparse partial rounds) with arkworks fields; `ensure_native_poseidon` dumps the round constants from circomlibjs 0.1.7 and refuses to time anything unless Poseidon(2) and Poseidon(16) match circomlibjs. VIMz's upstream `hash` step is a Nova proof of the hash, i.e. editor-side work, so the camera row uses the native hash. JPEG sizes for the stock C2PA row are the quality-90 encodings of Stele's frames (`bench/reference/camera-decode.csv`). `fits_512mb` compares peak RSS with the 512 MiB camera DRAM, the rule of Stele's camera budget (`CAMERA_DRAM_MIB`). The Stele rows are in `bench/reference/camera-results.csv` (4 threads, ZK).

**Reproduce.** Run any system's camera phase directly on a 4-core aarch64 Linux board (or on a high-RAM aarch64 server to reproduce the >512 MiB peak RSS measurements in `baselines/reference/camera-arm.csv`):

```bash
mkdir -p results/raw/camera-baselines
for sys in c2pa-stock veritas-mode1 tilesproof vimz; do
  CAMERA_ONLY=1 CAM_REPS=5 CAM_WARMUP=1 CAM_PERF=1 CPUS=0-3 \
    bash "baselines/$sys/reproduce.sh" | tee "results/raw/camera-baselines/${sys}.log"
done
# Collect RK3308B board logs into the schema of baselines/reference/camera-board.csv:
python3 baselines/camera_arm_csv.py --board --out results/csv/camera-board.csv results/raw/camera-baselines/*.log
# Or collect 4-core Neoverse-N1 logs (including veritas-mode2 and hyperveritas):
python3 baselines/camera_arm_csv.py --out results/csv/camera-arm.csv results/raw/camera-baselines/*.log
```
