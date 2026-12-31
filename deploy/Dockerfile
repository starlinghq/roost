# Roost container image (R-046, stream J): the Native AOT `roost` binary, the Native AOT `roost-worker` and the per-SM kernel
# library with its manifest, on NVIDIA's CUDA runtime image. Build context: the directory deploy/stage-image.sh writes (never
# the repository). Nothing in this repository builds or pushes the image; see deploy/README.md.
#
#   deploy/stage-image.sh --kernel-assets <dir>
#   docker build -f deploy/Dockerfile -t roost:local artifacts/image-context
#   docker run --rm --gpus all roost:local                       # runs `roost doctor`
#
# Docker Hub multi-platform index. The staged checksum binds the Ubuntu amd64 cuBLASLt file to C5.
FROM nvidia/cuda:13.4.3-runtime-ubuntu24.04@sha256:f58bd7a0701fae3a2160f22e1d451b77b349bd9ef83dad76f5529aa413c149a8

# The runtime image already sets NVIDIA_VISIBLE_DEVICES=all and NVIDIA_DRIVER_CAPABILITIES=compute,utility; utility mounts
# nvidia-smi and NVML, which `roost doctor` uses. DOTNET_ variables are inert for Native AOT binaries and are not set.
COPY --chown=root:root opt/roost/ /opt/roost/
COPY --chown=root:root SHA256SUMS /opt/roost/SHA256SUMS

# The staged files must be the ones stage-image.sh listed; then the kernel libraries are checked against the manifest by the
# binary itself (no GPU needed with --no-gpu). A mismatch fails the build.
COPY cublaslt.sha256 /tmp/cublaslt.sha256
RUN sha256sum --check --strict /tmp/cublaslt.sha256 \
    && cd /opt/roost && sha256sum --check --strict SHA256SUMS \
    && /opt/roost/roost doctor --no-gpu --min-free-disk-gib 0 --min-free-memory-gib 0 \
    && useradd --system --uid 10001 --home-dir /nonexistent --shell /usr/sbin/nologin roost

USER 10001
WORKDIR /opt/roost
# The server listens on loopback unless told otherwise and has no authentication (R-037). In a container it needs
# `--host 0.0.0.0 --allow-non-loopback`, which the operator passes explicitly with the model arguments, behind their own
# network policy. vLLM's port.
EXPOSE 8000
ENTRYPOINT ["/opt/roost/roost"]
CMD ["doctor"]
