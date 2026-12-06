# syntax=docker/dockerfile:1.7
# Build stage tag must match the channel in rust-toolchain.toml (scripts/ci/smoke-image.sh checks it).
FROM rust:1.96.0-bookworm AS build

WORKDIR /workspace
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY src ./src

RUN cargo build --release --locked

FROM debian:bookworm-slim

# No curl/wget: the container healthcheck is the binary's own `healthcheck` subcommand.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 dcgaimodel \
    && useradd --system --uid 10001 --gid dcgaimodel --no-create-home --shell /usr/sbin/nologin dcgaimodel

WORKDIR /app

# Binary and frozen artifacts stay root-owned and read-only for the runtime user, so the
# container also runs with a read-only root filesystem (`docker run --read-only`).
COPY --from=build /workspace/target/release/dcgaimodel /usr/local/bin/dcgaimodel
COPY data/inference/frozen-v9/policy-packs-v5-compositional.json /app/data/inference/frozen-v9/policy-packs-v5-compositional.json
COPY data/experiments/v9-multiclass-cpu-100e/models/seed-20260826-normal-family-split.json /app/data/experiments/v9-multiclass-cpu-100e/models/seed-20260826-normal-family-split.json
COPY data/experiments/v9-multiclass-cpu-100e/models/seed-20260827-normal-family-split.json /app/data/experiments/v9-multiclass-cpu-100e/models/seed-20260827-normal-family-split.json
COPY data/experiments/v9-multiclass-cpu-100e/models/seed-20260828-normal-family-split.json /app/data/experiments/v9-multiclass-cpu-100e/models/seed-20260828-normal-family-split.json

USER 10001:10001
EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD ["/usr/local/bin/dcgaimodel", "healthcheck"]

ENTRYPOINT ["/usr/local/bin/dcgaimodel", "serve-shadow-inference", "--artifact-root", "/app", "--bind", "0.0.0.0:8080"]
