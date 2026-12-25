#!/usr/bin/env bash
# Remove Xeon CI containers and the throwaway cache overlays of untrusted ones.
#
#   xeon_ci_remove_container.sh NAME [NAME...]

set -uo pipefail

OVERLAY_ROOT="$HOME/.cache/sglang-xeon-ci-pr-overlay"
# Host-side helper (whiteouts, removing root-owned overlay files). Never the
# sglang_xeon image: on PR runs that image is built from the PR's Dockerfile.
HELPER_IMAGE=${XEON_CI_HELPER_IMAGE:-busybox:1.37@sha256:a7dbc319b1438115a207e11930dc4bb3e643dcb3ec0bdd694bb36cd8fad289ec}

for name in "$@"; do
  docker rm -f "$name" >/dev/null 2>&1 || true
  for c in huggingface sgl_eval; do
    docker volume rm -f "${name}-${c}" >/dev/null 2>&1 || true
  done
  if [[ -d $OVERLAY_ROOT/$name && ! -L $OVERLAY_ROOT/$name ]]; then
    # Root-owned files from the container; mount only this container's directory.
    docker run --rm -v "$OVERLAY_ROOT/$name:/o" "$HELPER_IMAGE" \
      find /o -mindepth 1 -delete >/dev/null 2>&1 || true
    rm -rf "${OVERLAY_ROOT:?}/$name" 2>/dev/null \
      || echo "::warning::Could not remove overlay $OVERLAY_ROOT/$name"
  fi
done
exit 0
