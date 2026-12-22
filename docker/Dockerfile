# Clean-room CPU container for Stele artifact evaluation (Ubuntu 24.04 + pinned Rust + C toolchain).
#
# Build (from the repository root):
#   docker build -f docker/Dockerfile -t stele-artifact .
#
# Run kick-the-tires (< 30 min on 4 cores / 8 GB RAM):
#   docker run --rm stele-artifact
#
# Run interactive shell or full benchmark:
#   docker run --rm -it stele-artifact bash
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/opt/cargo \
    PATH=/opt/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      curl \
      python3 \
      time \
      util-linux \
    && rm -rf /var/lib/apt/lists/*

# Non-root user with home under /opt/artifact (avoids host path conventions)
RUN useradd -m -d /opt/artifact -s /bin/bash artifact \
    && mkdir -p /opt/rustup /opt/cargo /workspace/stele \
    && chown -R artifact:artifact /opt/rustup /opt/cargo /workspace/stele

WORKDIR /workspace/stele

# Install rustup and the exact toolchain pinned in rust-toolchain.toml
COPY --chown=artifact:artifact rust-toolchain.toml /workspace/stele/rust-toolchain.toml
USER artifact
RUN TOOLCHAIN="$(sed -n 's/^channel *= *"\([^"]*\)"/\1/p' /workspace/stele/rust-toolchain.toml)" \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
       | sh -s -- -y --no-modify-path --profile minimal --default-toolchain "${TOOLCHAIN}" \
    && rustc -V \
    && cargo -V

# Copy artifact sources, reference data, and public C2PA captures
COPY --chown=artifact:artifact Cargo.toml Cargo.lock build.rs LICENSE ARTIFACT.md README.md README-macOS.md CITATION.cff /workspace/stele/
COPY --chown=artifact:artifact src /workspace/stele/src
COPY --chown=artifact:artifact vendor /workspace/stele/vendor
COPY --chown=artifact:artifact tools /workspace/stele/tools
COPY --chown=artifact:artifact scripts /workspace/stele/scripts
COPY --chown=artifact:artifact baselines /workspace/stele/baselines
COPY --chown=artifact:artifact bench/reference /workspace/stele/bench/reference
COPY --chown=artifact:artifact corpus /workspace/stele/corpus

# Pre-build kick-the-tires and profile binaries so runtime execution requires no network access
RUN cargo build --release --locked --bin compress_bench --bin camera_bench --bin stele_profiles

CMD ["bash", "scripts/artifact/quick.sh"]
