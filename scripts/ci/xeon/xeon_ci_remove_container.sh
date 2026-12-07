#!/usr/bin/env bash
# Remove Xeon CI containers and the throwaway cache overlays of untrusted ones.
#
#   xeon_ci_remove_container.sh NAME [NAME...]

set -uo pipefail

IMAGE=${XEON_CI_IMAGE:-sglang_xeon}
OVERLAY_ROOT="$HOME/.cache/sglang-xeon-ci-pr-overlay"

for name in "$@"; do
  docker rm -f "$name" >/dev/null 2>&1 || true
  for c in huggingface sgl_eval; do
    docker volume rm -f "${name}-${c}" >/dev/null 2>&1 || true
  done
  if [[ -d $OVERLAY_ROOT/$name ]]; then
    docker run --rm --entrypoint rm -v "$OVERLAY_ROOT:/o" "$IMAGE" -rf "/o/$name" >/dev/null 2>&1 \
      || rm -rf "${OVERLAY_ROOT:?}/$name" 2>/dev/null \
      || echo "::warning::Could not remove overlay $OVERLAY_ROOT/$name"
  fi
done
exit 0
