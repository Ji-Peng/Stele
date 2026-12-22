# Stele

Dependency-free Rust implementation of **Stele**, a post-quantum image-edit provenance system:
a two-level streaming camera-side Ajtai commitment signer (9,584 B working state)
with FIPS 204 ML-DSA-65 capture signatures, degree-4-extension sum-check edit proofs, a
field-to-ring bridge, remainder range proofs, linear-only recursion with a simultaneous terminal,
and a verifier that obtains the profile from the public statement. Edits: crop, grayscale, 3x3 blur, resize, redaction,
crop+redaction, 2x/4x/8x downscale, rotation by 90/180/270 (optionally after a crop), crop
followed by grayscale, blur, resize or downscale, and public monotone tone curves (brightness,
contrast, levels, gamma) on the frame or a crop window; each in a non-ZK and a zero-knowledge mode.

Linux on x86-64 and AArch64 is the primary platform; Apple silicon builds and runs as described in
[`README-macOS.md`](README-macOS.md).

## Quick Start (Kick-the-Tires)

Builds completely offline with the pinned toolchain in `rust-toolchain.toml` (zero external Rust
crates; vendored ML-DSA-65 C/AVX2 and AArch64 NEON sources compiled via system `cc`/`ar`).

```bash
# Quick compile check
cargo check --all-targets --locked

# Kick-the-tires smoke test (< 30 min on 4 cores / 8 GB RAM):
# builds --locked, runs unit, golden-digest and tamper-rejection tests, and proves/verifies
# all seven edits at 3 MP in both modes (non-ZK and ZK)
bash scripts/artifact/quick.sh
```

Or run the functional checks in a clean Ubuntu 24.04 container. The container is for functional checks only (build, tests, tamper rejection, proof sizes and digests). Reproduce every timing and memory number natively on the host, as described in `ARTIFACT.md`, since a container can change the CPU target, the core placement and access to `perf`.

```bash
docker build -f docker/Dockerfile -t stele-artifact .
docker run --rm stele-artifact
```

## Full Artifact Evaluation & Reproduction

See **[ARTIFACT.md](ARTIFACT.md)** for the complete Artifact Evaluation guide, including:

- Claims-to-experiments mapping (every evaluation table of the paper, its generated rows, and the command that regenerates them)
- Hardware and software requirements per tier (AVX2, AVX-512, Android phone verifier, RK3308B camera board)
- Portable local benchmark runners (`scripts/artifact/full.sh`, `scripts/artifact/bench_camera.sh`), the additional-edit and phone runs, paper-table regeneration from a fresh run (`scripts/artifact/make_paper_numbers.py --fresh-editor`), and invariant validation (`scripts/artifact/check_expected.py`)
- Same-hardware prior-system baselines (`baselines/README.md`), frozen reference data (`bench/reference/README.md`), public C2PA captures (`corpus/SOURCES.md`), the security parameter estimator (`tools/msis_estimate.py`), and the knowledge-error ledger (`stele_profiles ledger`)

## License

Dual-licensed under **MIT OR Apache-2.0** (see [LICENSE](LICENSE)). Vendored FIPS 204 ML-DSA-65
sources in `vendor/mldsa/` retain their upstream license ([vendor/mldsa/LICENSE](vendor/mldsa/LICENSE)).
