#!/usr/bin/env bash
set -euo pipefail

# Shell, Git and Docker diagnostics can contain private mount paths. Only our
# path-free diagnostics (and the validating Python helpers') go to the console.
exec 3>&2 2>/dev/null
fail() { printf 'PPU CI: %s\n' "$*" >&3; exit 2; }
for name in PPU_CI_RUNTIME_IMAGE PPU_CI_SOURCE_SHA; do
    [[ -n "${!name:-}" ]] || fail "Set $name explicitly"
done
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
decimal() {
    [[ $1 =~ ^[0-9]+$ ]] || return 1
    local n=${1#"${1%%[!0]*}"}
    printf '%s' "${n:-0}"
}
# Both operands canonical; compare even device IDs/timeouts wider than int64.
less_than() { (( ${#1} < ${#2} )) || { (( ${#1} == ${#2} )) && [[ $1 < $2 ]]; }; }
if [[ -n "${PPU_CI_DEVICES:-}" ]]; then
    [[ $PPU_CI_DEVICES =~ ^[0-9]+(,[0-9]+)*$ ]] || fail 'Invalid numeric device pool'
    IFS=, read -ra candidates <<< "$PPU_CI_DEVICES"
    declare -A seen=()
    pool=()
    for raw in "${candidates[@]}"; do
        dev=$(decimal "$raw")
        [[ -z ${seen[$dev]:-} ]] || fail 'Duplicate numeric device'
        seen[$dev]=1
        pool+=("$dev")
    done
    mapfile -t pool < <(printf '%s\n' "${pool[@]}" | sort -n)
    num_shards=$(decimal "${PPU_CI_NUM_SHARDS:-$(( ${#pool[@]} >= 2 ? 2 : 1 ))}") || fail 'Invalid PPU_CI_NUM_SHARDS'
    [[ $num_shards != 0 ]] && ! less_than "${#pool[@]}" "$num_shards" || fail 'Invalid PPU_CI_NUM_SHARDS'
    lock_timeout=${PPU_CI_LOCK_TIMEOUT_SEC:-2700}
else
    dev=$(decimal "${PPU_CI_DEVICE:-${NVIDIA_VISIBLE_DEVICES:-}}") || fail 'Select exactly one numeric device with PPU_CI_DEVICE'
    pool=("$dev")
    num_shards=$(decimal "${PPU_CI_NUM_SHARDS:-1}") && [[ $num_shards == 1 ]] || fail 'Invalid PPU_CI_NUM_SHARDS'
    lock_timeout=${PPU_CI_LOCK_TIMEOUT_SEC:-0}
fi
lock_timeout=$(decimal "$lock_timeout") || fail 'Invalid PPU_CI_LOCK_TIMEOUT_SEC'
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
repo=$(realpath -e "$repo")
[[ "$(git -C "$repo" rev-parse HEAD)" == "$PPU_CI_SOURCE_SHA" ]] || fail 'HEAD must equal PPU_CI_SOURCE_SHA exactly'
status=$(git -C "$repo" status --porcelain=v1 --untracked-files=normal --ignored --ignore-submodules=none)
[[ -z "$status" ]] || fail 'Source must be pristine, including untracked and ignored files'
helpers="$repo/scripts/ci/ppu"
paths=$(python3 "$helpers/prepare_runtime.py" resolve-host-mounts --repo "$repo" 2>&3) || exit 2
wheels=$(jq -r .wheel_dir <<< "$paths")
artifact_parent=$(jq -r .artifact_parent <<< "$paths")
cache=$(jq -r .eval_cache <<< "$paths")
model_map=$(jq -c .model_map <<< "$paths")
host_runtime() { python3 "$helpers/host_runtime.py" "$@" 2>&3; }
jit_root=''
jit_cache_dir=''
if [[ -n ${PPU_CI_JIT_CACHE_ROOT:-} ]]; then
    jit_root=$(host_runtime jit-root "$repo" <<< "$paths") || exit 2
fi

lock_fds=()
release_devices() {
    local fd
    for fd in "${lock_fds[@]}"; do exec {fd}>&-; done
    lock_fds=()
}
trap 'exit 130' INT
trap 'exit 143' TERM
started=$SECONDS
while :; do
    assigned_devs=()
    for dev in "${pool[@]}"; do
        # Never unlink: another launcher may already have opened the same inode.
        exec {fd}>>"/tmp/sglang-ppu-ci-device-$dev.lock"
        if flock -n "$fd"; then
            lock_fds+=("$fd")
            assigned_devs+=("$dev")
            (( ${#lock_fds[@]} < num_shards )) || break
        else
            exec {fd}>&-
        fi
    done
    (( ${#lock_fds[@]} != num_shards )) || break
    release_devices
    less_than "$((SECONDS - started))" "$lock_timeout" || fail "PPU device ${pool[*]} is busy"
    sleep 0.2 & wait_pid=$!
    wait "$wait_pid"
done

# Always run this in a child. The parent owns every lease through chown.
docker_exec() { release_devices; exec docker "$@" 3>&- 8>&- 9>&-; }
timed_docker() { local limit=$1; shift; (release_devices; exec timeout -k 0.2 "$limit" docker "$@" 3>&- 8>&- 9>&-); }
now_ms() { date +%s%3N; }
remaining_sec() {
    local reserve_ms=${1:-0} floor_ms=${2:-0} rem_ms
    rem_ms=$(( deadline_ms - $(now_ms) - reserve_ms ))
    (( rem_ms >= floor_ms )) || rem_ms=$floor_ms
    (( rem_ms > 200 )) || return 1
    printf '%d.%03d' "$((rem_ms / 1000))" "$((rem_ms % 1000))"
}
private=$(mktemp -d "$artifact_parent/runtime.XXXXXXXX")
uid=$(id -u)
gid=$(id -g)
prefix="sglang-ppu-ci-$uid-$$-${private##*.}"
containers=() pids=() dirs=() jit_mount=() jit_paths=()
image_id='' pull_pid=''
cleanup() {
    local code=$? failed=0 pid container limit rm_limit
    local budget_ms=${PPU_CI_CLEANUP_BUDGET_MS:-6400}
    local deadline_ms=$(( $(now_ms) + budget_ms ))
    local stops=() rms=()
    trap - EXIT
    trap '' INT TERM
    set +e
    for container in "${containers[@]}"; do
        timed_docker 2.5 stop --time=2 "$container" >/dev/null & stops+=("$!")
    done
    for pid in "${stops[@]}"; do wait "$pid"; done
    # Give every shard the same removal window; a stuck rm must not starve its peers.
    rm_limit=$(remaining_sec 700 500)
    for container in "${containers[@]}"; do
        timed_docker "$rm_limit" rm --force "$container" >/dev/null & rms+=("$!")
    done
    for pid in "${rms[@]}"; do wait "$pid" || failed=1; done
    for pid in ${pull_pid:+"$pull_pid"} "${pids[@]}"; do
        kill "$pid" 2>/dev/null
        wait "$pid"
    done
    if [[ "$image_id" =~ ^sha256:[0-9a-f]{64}$ ]]; then
        if limit=$(remaining_sec 500) && timed_docker "$limit" run --rm --name "$prefix-ownership" --runtime=runc --network=none \
            --env NVIDIA_VISIBLE_DEVICES=void --user 0:0 \
            --mount "type=bind,source=$private,target=/artifacts" "${jit_mount[@]}" \
            --entrypoint chown "$image_id" -hR -- "$uid:$gid" /artifacts "${jit_paths[@]}" \
            >/dev/null; then
            :
        else
            failed=1
            timed_docker 0.4 rm --force "$prefix-ownership" >/dev/null || true
        fi
    fi
    # A shard can leave root-owned counts unreadable to the runner until chown.
    if (( code == 0 && failed == 0 )); then
        host_runtime summarize "$private" "$num_shards" || code=1
    fi
    if [[ -n "$jit_cache_dir" ]]; then
        exec 8>&- 9>&-
        if (( code != 130 && code != 143 )); then
            if limit=$(remaining_sec 200); then
                timeout -k 0.2 "$limit" python3 "$helpers/host_runtime.py" prune "$jit_cache_dir" 2>&3 || failed=1
            else
                failed=1
            fi
        fi
    fi
    release_devices
    if (( failed )); then
        printf 'PPU CI: container cleanup or ownership recovery failed\n' >&3
        (( code )) || code=1
    fi
    exit "$code"
}
trap cleanup EXIT

if ! image_id=$(docker_exec image inspect "$PPU_CI_RUNTIME_IMAGE" --format '{{.Id}}'); then
    pull_log=$(host_runtime pull-log "$repo" <<< "$paths") || exit 2
    home_resolved=$(realpath -e "$HOME")
    printf 'PPU CI: Private image pull log: ~/%s\n' "${pull_log#"$home_resolved"/}"
    docker_exec pull "$PPU_CI_RUNTIME_IMAGE" >"$pull_log" 2>&1 & pull_pid=$!
    wait "$pull_pid" || { code=$?; pull_pid=''; printf 'PPU CI: Failed to pull runtime image\n' >&3; exit "$code"; }
    pull_pid=''
    image_id=$(docker_exec image inspect "$PPU_CI_RUNTIME_IMAGE" --format '{{.Id}}' 2>>"$pull_log") || {
        code=$?; printf 'PPU CI: Failed to inspect runtime image after pull\n' >&3; exit "$code"
    }
fi
[[ "$image_id" =~ ^sha256:[0-9a-f]{64}$ ]] || { image_id=''; fail 'Docker did not resolve an immutable image ID'; }
printf '%s\n' "$image_id" > "$private/runtime-image-id.txt"
printf '%s\n' "$PPU_CI_SOURCE_SHA" > "$private/source-sha.txt"
jq '.provenance' <<< "$paths" > "$private/model-manifest.json"
printf 'PPU CI artifacts: %s\n' "${private##*/}"

common=(--runtime=runc --shm-size=16g --device=/dev/alixpu --device=/dev/alixpu_ctl --device=/dev/alixpu_sep
    --mount "type=bind,source=$repo,target=/source,readonly"
    --mount "type=bind,source=$wheels,target=/wheels,readonly"
    --mount "type=bind,source=$cache,target=/eval-cache,readonly"
    --env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=0
    --env "PPU_CI_SOURCE_SHA=$PPU_CI_SOURCE_SHA" --env PPU_CI_WHEEL_DIR=/wheels
    --env PPU_CI_ARTIFACT_DIR=/artifacts --env PPU_CI_EVAL_CACHE=/eval-cache
    --env "PPU_CI_MODEL_MAP_JSON=$model_map" --env SGLANG_IS_IN_CI=1)
while IFS= read -r mount; do common+=(--mount "$mount"); done < <(
    jq -r '.mounts[] | "type=bind,source=\(.source),target=\(.target),readonly"' <<< "$paths"
)
for key in PPU_CI_SUITE PPU_CI_TIMEOUT_PER_FILE PPU_CI_NIGHTLY PPU_CI_CONTINUE_ON_ERROR; do
    if [[ -n ${!key:-} ]]; then common+=(--env "$key=${!key}"); fi
done
if [[ -n "$jit_root" ]]; then
    key=$(host_runtime cache-key "$repo" "$image_id")
    dir="$jit_root/$key"
    exec 9>>"$jit_root/.prune.lock"
    flock -s 9
    [[ ! -L "$dir" && ! -L "$dir/.in_use" && ! -L "$dir/.last_used" ]] || fail 'Invalid JIT cache symlink'
    mkdir -p -m 0700 "$dir"
    exec 8>>"$dir/.in_use"
    flock -s 8
    touch "$dir/.last_used"
    exec 9>&-
    jit_cache_dir=$dir
    jit_mount=(--mount "type=bind,source=$dir,target=/jit-cache")
    jit_paths=(/jit-cache)
    common+=("${jit_mount[@]}" --env PPU_CI_JIT_CACHE_CONTAINER_DIR=/jit-cache)
fi

for ((i=0; i<num_shards; i++)); do
    dir=$private name="$prefix-test" partition=()
    if (( num_shards > 1 )); then
        dir="$private/shard-$i" name="$prefix-shard$i-test"
        mkdir -m 0700 "$dir"
        partition=(--env "PPU_CI_PARTITION_ID=$i" --env "PPU_CI_PARTITION_SIZE=$num_shards")
    fi
    containers+=("$name") dirs+=("$dir")
    container_id=$(docker_exec create --name "$name" "${common[@]}" --device="/dev/alixpu_ppu${assigned_devs[$i]}" \
        --mount "type=bind,source=$dir,target=/artifacts" "${partition[@]}" \
        --entrypoint bash "$image_id" /source/scripts/ci/ppu/build_and_test.sh test) || {
        code=$?; printf 'PPU CI: Failed to create test container\n' >&3; exit "$code"
    }
    printf '%s\n' "$container_id" > "$dir/container-id.txt"
done
for i in "${!containers[@]}"; do
    # The test entry point tees merged container output to stdout and test.log.
    # Docker's own stderr (e.g. bind failures) can name private host paths.
    docker_exec start --attach "${containers[$i]}" >"${dirs[$i]}/docker.log" & pids+=("$!")
done
code=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { rc=$?; (( code )) || code=$rc; }
    unset 'pids[i]'
done
exit "$code"
