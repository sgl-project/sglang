#!/usr/bin/env bash
# Start a Xeon CI container from the sglang_xeon image.
#
#   xeon_ci_start_container.sh --name NAME [--image IMAGE] [-- EXTRA_DOCKER_RUN_ARGS...]
#
# PR jobs run the PR's code in this container and are treated as untrusted:
#   - no Hugging Face token (none in the environment, none in the HF cache view),
#     and HF_HUB_OFFLINE=1: models load from the host cache only (an anonymous
#     Hub lookup of a gated repo such as meta-llama fails with 401 even when the
#     model is cached);
#   - the HF and sgl_eval caches are throwaway overlays over the host caches:
#     cached files are readable, but every write lands in a per-container upper
#     layer, so a PR cannot plant files that a later trusted run loads;
#   - no bind mount of the runner workspace: the checkout is copied in, so root
#     in the container cannot leave files (e.g. .git/hooks) that later run on the
#     host.
# Trusted runs (push to main, schedule, workflow_dispatch, workflow_call) keep the
# token (in the environment only) and read-write bind mounts.
# XEON_CI_UNTRUSTED=1|0 overrides the event check.
#
# Run this script from a trusted checkout (the base branch), never from the PR.
# Remove containers with xeon_ci_remove_container.sh so their overlays go too.

set -euo pipefail

NAME=""
IMAGE="sglang_xeon"
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) NAME=$2; shift 2 ;;
    --image) IMAGE=$2; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n $NAME ]] || { echo "--name is required" >&2; exit 2; }

case "${XEON_CI_UNTRUSTED:-}" in
  1|0) UNTRUSTED=$XEON_CI_UNTRUSTED ;;
  *)
    case "${GITHUB_EVENT_NAME:-}" in
      pull_request|pull_request_target) UNTRUSTED=1 ;;
      *) UNTRUSTED=0 ;;
    esac
    ;;
esac

WORKSPACE=${GITHUB_WORKSPACE:-$PWD}
CACHES=(huggingface sgl_eval)
OVERLAY_ROOT="$HOME/.cache/sglang-xeon-ci-pr-overlay"
# Host-side helper (whiteouts, removing root-owned overlay files). Never the
# sglang_xeon image: on PR runs that image is built from the PR's Dockerfile.
HELPER_IMAGE=${XEON_CI_HELPER_IMAGE:-busybox:1.37@sha256:a7dbc319b1438115a207e11930dc4bb3e643dcb3ec0bdd694bb36cd8fad289ec}

docker rm -f "$NAME" >/dev/null 2>&1 || true

# ---- Hugging Face token -------------------------------------------------------
TOKEN_ARGS=()
if [[ $UNTRUSTED == 1 ]]; then
  echo "Untrusted (PR) job: starting $NAME without a Hugging Face token, offline (HF_HUB_OFFLINE=1)."
  unset HF_TOKEN
  TOKEN_ARGS=(-e HF_HUB_OFFLINE=1)
else
  if [[ -z ${HF_TOKEN:-} && -r $HOME/huggingface_token.txt ]]; then
    HF_TOKEN=$(tr -d '[:space:]' < "$HOME/huggingface_token.txt")
  fi
  if [[ -n ${HF_TOKEN:-} ]]; then
    # Read from the host, not a GitHub secret, so GitHub would not mask it.
    if [[ -n ${GITHUB_ACTIONS:-} ]]; then
      { set +x; } 2>/dev/null
      echo "::add-mask::${HF_TOKEN}"
    fi
    export HF_TOKEN
    # By name, so the value never appears in docker's argv.
    TOKEN_ARGS=(-e HF_TOKEN)
  fi
fi

# ---- caches -------------------------------------------------------------------
CACHE_ARGS=()
remove_overlay() {  # remove_overlay <container name>
  local n=$1 c
  for c in "${CACHES[@]}"; do
    docker volume rm -f "${n}-${c}" >/dev/null 2>&1 || true
  done
  if [[ -d $OVERLAY_ROOT/$n && ! -L $OVERLAY_ROOT/$n ]]; then
    # Upper layers hold root-owned files written in the container. Mount only this
    # container's directory into the helper, never the whole overlay root.
    docker run --rm -v "$OVERLAY_ROOT/$n:/o" "$HELPER_IMAGE" \
      find /o -mindepth 1 -delete >/dev/null 2>&1 || true
    rm -rf "${OVERLAY_ROOT:?}/$n" 2>/dev/null || true
  fi
}

if [[ $UNTRUSTED == 1 ]]; then
  mkdir -p "$OVERLAY_ROOT"
  # Serialise against concurrent starts on this host while pruning.
  exec {LOCK_FD}>"$OVERLAY_ROOT/.lock"
  flock "$LOCK_FD"
  shopt -s nullglob
  for dir in "$OVERLAY_ROOT"/*/; do
    n=$(basename "$dir")
    if [[ $n == "$NAME" ]] || ! docker ps -a --format '{{.Names}}' | grep -qx "$n"; then
      remove_overlay "$n"
    fi
  done
  shopt -u nullglob
  for c in "${CACHES[@]}"; do
    lower="$HOME/.cache/$c"
    mkdir -p "$lower" "$OVERLAY_ROOT/$NAME/$c/upper" "$OVERLAY_ROOT/$NAME/$c/work"
    if [[ $c == huggingface ]]; then
      # Hide any token an earlier `hf auth login` stored in the host cache:
      # a 0/0 character device in the upper layer is an overlayfs whiteout.
      docker run --rm -v "$OVERLAY_ROOT/$NAME/$c/upper:/u" "$HELPER_IMAGE" \
        sh -c 'mknod /u/token c 0 0 && mknod /u/stored_tokens c 0 0'
    fi
    docker volume create --driver local \
      --opt type=overlay --opt device=overlay \
      --opt "o=lowerdir=$lower,upperdir=$OVERLAY_ROOT/$NAME/$c/upper,workdir=$OVERLAY_ROOT/$NAME/$c/work" \
      "${NAME}-${c}" >/dev/null
    CACHE_ARGS+=(-v "${NAME}-${c}:/root/.cache/$c")
  done
  echo "Using throwaway overlays of the host caches: ${CACHES[*]}"
else
  for c in "${CACHES[@]}"; do
    mkdir -p "$HOME/.cache/$c"
    CACHE_ARGS+=(-v "$HOME/.cache/$c:/root/.cache/$c")
  done
fi

# ---- workspace ----------------------------------------------------------------
WORKSPACE_ARGS=(-v "$WORKSPACE:/sglang-checkout/")
[[ $UNTRUSTED == 1 ]] && WORKSPACE_ARGS=()

docker run -dt \
  "${WORKSPACE_ARGS[@]}" \
  "${CACHE_ARGS[@]}" \
  "${TOKEN_ARGS[@]}" \
  "${EXTRA[@]}" \
  --name "$NAME" \
  "$IMAGE" >/dev/null

if [[ $UNTRUSTED == 1 ]]; then
  # docker cp copies symlinks as links and does not follow them out of the tree.
  docker exec "$NAME" mkdir -p /sglang-checkout
  docker cp "$WORKSPACE/." "$NAME:/sglang-checkout"
  if [[ -n ${LOCK_FD:-} ]]; then flock -u "$LOCK_FD"; fi
fi
docker exec "$NAME" git config --global --add safe.directory /sglang-checkout >/dev/null 2>&1 || true
echo "Started $NAME (untrusted=$UNTRUSTED)"
