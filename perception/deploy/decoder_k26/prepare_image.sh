#!/bin/bash
# On a compatible Orin JP6.1, bake the compiled plan into a ready inference image.
# Arguments: installed base image tag, ready image tag.
set -euo pipefail
base_image=${1:?supply the JP6 candidate image tag}
ready_image=${2:?supply a fresh output image tag}
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/plans"
docker run --rm --runtime nvidia -v "$stage/plans:/build-plans" --entrypoint /bin/bash "$base_image" -c '. /etc/dla-fallback.env && python3 /deploy/decoder_k26/engine.py --cache /build-plans'
cat > "$stage/Dockerfile" <<'DOCKER'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
COPY plans/ /opt/vision-depth/plans/
DOCKER
docker build --build-arg "BASE_IMAGE=$base_image" -t "$ready_image" "$stage"
