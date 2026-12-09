#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

: "${PPU_CI_RUNTIME_IMAGE:?}" "${PPU_CI_SOURCE_SHA:?}" "${PPU_CI_WHEEL_DIR:?}"
: "${PPU_CI_ARTIFACT_DIR:?}" "${PPU_CI_HF_HUB_DIR:?}" "${PPU_CI_EVAL_CACHE:?}"
fail() { printf 'PPU CI: %s\n' "$1" >&2; exit 1; }

repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
repo=$(realpath -e "$repo")
wheels=$(realpath -e "$PPU_CI_WHEEL_DIR")
hf_hub=$(realpath -e "$PPU_CI_HF_HUB_DIR")
eval_cache=$(realpath -e "$PPU_CI_EVAL_CACHE")
mkdir -p "$PPU_CI_ARTIFACT_DIR"
artifacts=$(realpath -e "$PPU_CI_ARTIFACT_DIR")
[[ "$(git -C "$repo" rev-parse HEAD)" == "$PPU_CI_SOURCE_SHA" ]] || fail 'Source SHA mismatch'

if [[ -n "${PPU_CI_DEVICES:-}" ]]; then
    [[ $PPU_CI_DEVICES =~ ^[0-9]+(,[0-9]+)*$ ]] || fail 'Invalid PPU_CI_DEVICES'
    IFS=, read -ra pool <<< "$PPU_CI_DEVICES"
else
    dev=${PPU_CI_DEVICE:-${NVIDIA_VISIBLE_DEVICES:-}}
    [[ $dev =~ ^[0-9]+$ ]] || fail 'Expected a numeric PPU device'
    pool=("$dev")
fi
lock_timeout=${PPU_CI_LOCK_TIMEOUT_SEC:-2700}
[[ $lock_timeout =~ ^[0-9]+$ ]] || fail 'Invalid PPU_CI_LOCK_TIMEOUT_SEC'
trap 'exit 130' INT
trap 'exit 143' TERM

# Keep the selected lock inode in place across jobs. Only this shell holds fd 9
# for the duration of the container; Docker must not inherit it.
started=$SECONDS
while :; do
    for dev in "${pool[@]}"; do
        exec 9>>"/tmp/sglang-ppu-ci-device-$dev.lock"
        if flock -n 9; then
            assigned_dev=$dev
            break 2
        fi
        exec 9>&-
    done
    (( SECONDS - started < 10#$lock_timeout )) || fail 'Timed out waiting for a PPU device'
    sleep 1 & wait "$!" || true
done

if ! image_id=$(docker image inspect "$PPU_CI_RUNTIME_IMAGE" --format '{{.Id}}' 9>&- 2>/dev/null); then
    docker pull "$PPU_CI_RUNTIME_IMAGE" 9>&-
    image_id=$(docker image inspect "$PPU_CI_RUNTIME_IMAGE" --format '{{.Id}}' 9>&-)
fi
mounts=(
    --mount "type=bind,source=$repo,target=/source,readonly"
    --mount "type=bind,source=$wheels,target=/wheels,readonly"
    --mount "type=bind,source=$hf_hub,target=/hf-hub,readonly"
    --mount "type=bind,source=$eval_cache,target=/eval-cache,readonly"
    --mount "type=bind,source=$artifacts,target=/artifacts"
)
# ModelScope checkpoints may live outside the Hub but be linked from snapshots/.
declare -A seen_mounts=()
while IFS= read -r -d '' link; do
    tgt=$(realpath -e "$link" 2>/dev/null || true)
    [[ -n "$tgt" ]] || continue
    if [[ "$tgt" != "$hf_hub" && "$tgt" != "$hf_hub"/* && -z "${seen_mounts[$tgt]:-}" ]]; then
        seen_mounts["$tgt"]=1
        mounts+=(--mount "type=bind,source=$tgt,target=$tgt,readonly")
    fi
done < <(find "$hf_hub" -maxdepth 3 -path '*/snapshots/*' -type l -print0 2>/dev/null)

extra_envs=()
if [[ -n "${PPU_CI_JIT_CACHE_ROOT:-}" ]]; then
    img_hash=${image_id#sha256:}
    jit_dir="$PPU_CI_JIT_CACHE_ROOT/${img_hash:0:12}"
    mkdir -p "$jit_dir"
    mounts+=(--mount "type=bind,source=$jit_dir,target=/jit-cache")
    extra_envs+=(--env PPU_CI_JIT_CACHE_CONTAINER_DIR=/jit-cache)
fi
for key in PPU_CI_SUITE PPU_CI_TIMEOUT_PER_FILE PPU_CI_NIGHTLY PPU_CI_CONTINUE_ON_ERROR; do
    if [[ -n "${!key:-}" ]]; then extra_envs+=(--env "$key=${!key}"); fi
done

container="sglang-ppu-ci-$(id -u)-$$"
cleanup() {
    local rc=$?
    trap - EXIT
    set +e
    docker rm -f "$container" 9>&- >/dev/null 2>&1 || true
    exec 9>&- 2>/dev/null || true
    exit "$rc"
}
trap cleanup EXIT
docker run --rm --name "$container" --runtime=runc --shm-size=16g \
    --device=/dev/alixpu --device=/dev/alixpu_ctl --device=/dev/alixpu_sep \
    --device="/dev/alixpu_ppu$assigned_dev" \
    --env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=0 \
    --env "PPU_CI_SOURCE_SHA=$PPU_CI_SOURCE_SHA" \
    --env PPU_CI_WHEEL_DIR=/wheels --env PPU_CI_ARTIFACT_DIR=/artifacts \
    --env PPU_CI_EVAL_CACHE=/eval-cache \
    --env "HOST_UID=$(id -u)" --env "HOST_GID=$(id -g)" \
    --env SGLANG_IS_IN_CI=1 \
    "${mounts[@]}" "${extra_envs[@]}" \
    --entrypoint bash "$image_id" /source/scripts/ci/ppu/build_and_test.sh test 9>&- &
wait "$!"
