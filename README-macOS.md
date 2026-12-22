# Stele on macOS (Apple silicon)

Stele builds and runs on Apple silicon Macs (M1 or later) with the same sources as on Linux. On
AArch64 it uses the NEON kernels and the mldsa-native ML-DSA-65 backend; on macOS it also uses the
FEAT_SHA3 Keccak path. Proofs are byte-identical to the Linux builds. The paper reports no macOS
numbers; this guide is for building, testing and benchmarking on a Mac.

## Requirements

- Apple silicon Mac running macOS 14 or later, at least 8 GB of RAM (no run exceeds 1.5 GB) and
  about 10 GB of free disk space.
- Command Line Tools (clang, git, python3): `xcode-select --install`.
- `rustup`; the toolchain pinned in `rust-toolchain.toml` is installed on first use.
  `scripts/artifact/mac-matrix.sh` installs `rustup` itself if it is missing.

For stable timings, keep the Mac on AC power, turn Low Power Mode off and quit other applications.

## Build, test and run one edit

From the repository root:

```bash
cargo check --all-targets --locked
cargo test --profile ci --locked                 # full test suite
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked --bin compress_bench
E2E_EDIT=crop E2E_ZK=1 E2E_PROFILE=hc12mp E2E_THREADS=8 target/release/compress_bench
```

`compress_bench` takes the same environment variables as on Linux (see the header of
`src/bin/compress_bench.rs`). macOS has no `/usr/bin/time -v`; `/usr/bin/time -l` reports the
peak memory footprint, which `scripts/artifact/collect_results.py` reads in its place.

## Benchmark matrix

`scripts/artifact/mac-matrix.sh` builds for the chip it runs on (`-C target-cpu=apple-m4` on
M4-family chips, `native` otherwise), runs the full test suite, and then times every headline
edit at 12 and 30 MP, with and without zero knowledge, at three thread settings: up to 8 threads
on the performance cores, all cores, and 1, 2 and 4 threads for 30 MP crop, grayscale and blur.
Each timing is the median of 5 runs after one warm-up; a full run takes 1.5 to 2.5 hours and keeps
the Mac awake with `caffeinate` (closing the lid still puts it to sleep).

```bash
DRY_RUN=1 bash scripts/artifact/mac-matrix.sh      # print the run list
PARTS=a PROFILES=hc12mp EDITS=crop BENCH_REPS=1 SKIP_TESTS=1 bash scripts/artifact/mac-matrix.sh   # smoke run
bash scripts/artifact/mac-matrix.sh                # tests + full matrix
RESUME=1 bash scripts/artifact/mac-matrix.sh       # continue the latest run after an interruption
```

Results go to `results/mac/<date-time>/`: `machine.txt`, `build.log`, `test.log` and one
`run.log` per configuration (for example `a-crop-hc12mp-zk1-t8/run.log`). The logs show the home
directory as `~` and carry no host or user name. At the end the script collects them into
`mac-results.csv` (the format of `bench/reference/editor-results.csv`) with
`scripts/artifact/collect_results.py`.

The workflow `.github/workflows/stele-macos.yml` of the repository runs the build, the test suite
and a 12 MP crop smoke benchmark on a GitHub-hosted Apple silicon runner.

## Troubleshooting

- **`xcrun: error: invalid active developer path`:** the Command Line Tools are missing; run
  `xcode-select --install`.
- **The matrix stopped (sleep, power loss or Ctrl-C):** rerun with `RESUME=1`; finished
  configurations and a finished test suite are skipped.
