#!/usr/bin/env bash
# Build a policy image that serves a fine-tuned GR00T checkpoint, on top of NovaFox's v1 image (GR00T N1.7 DROID
# serving at a positronic main of 2026-11-20), as docs/nebius-competition.md "Build the image" does.
#
# Usage: build_policy_image.sh <checkpoint dir> <image tag> [--push]
#   Without --push the image is loaded into the local Docker only.
set -euo pipefail
ckpt="${1:?checkpoint dir}"
tag="${2:?image tag}"
mode="--load"
[ "${3:-}" = --push ] && mode="--push"
base=${BASE_IMAGE:-docker.io/arunmurugesan0110/novafox-policy@sha256:0ddd1968d2f0b9a897b62962a7cd692c9d23d8057065e65dc2f25b942ee21ce3}  # our v1 image (GR00T N1.7 DROID serving, positronic main of 2026-11-20); see README
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
cat > "$ctx/Dockerfile" <<DOCKERFILE
# syntax=docker/dockerfile:1.7-labs
FROM $base
# The server does not read the optimizer, scheduler or RNG state.
COPY --link --exclude=optimizer.pt --exclude=scheduler.pt --exclude=rng_state.pth --exclude=training_args.bin \
     --from=ckpt . /opt/checkpoint
ENV GROOT_MODEL_SOURCE=/opt/checkpoint
DOCKERFILE
docker buildx build --builder default --platform linux/amd64 --provenance=false --sbom=false \
  --build-context ckpt="$ckpt" -t "$tag" $mode "$ctx"
