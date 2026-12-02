#!/usr/bin/env bash
# Run the pinned cluster-run backend with private scheduler streams.
set -euo pipefail
umask 077

if [[ -n "${PPU_CI_K8S_CONFIG_SHA256:-}" &&
    "${PPU_CI_K8S_LOADED_CONFIG_SHA256:-}" != "$PPU_CI_K8S_CONFIG_SHA256" ]]; then
    exec python3 -B scripts/ci/ppu/recipe_cluster_config.py
fi

mode=${TIER:?}
root=${PPU_CI_K8S_HOST_SCRATCH_ROOT:-${PPU_CI_PRIVATE_RESULTS_ROOT:-}}
pod_root=${PPU_CI_K8S_PRIVATE_WORKER_ROOT:-}
if [[ "$root" != /* || "$pod_root" != /* || ! -d "$root" || -L "$root" ]]; then
    echo "::error::PPU cluster private storage is not configured"
    exit 2
fi
if ! raw=$(mktemp -d "$root/cluster.${GITHUB_RUN_ID}.${GITHUB_RUN_ATTEMPT}.XXXXXXXX" 2>/dev/null); then
    echo "::error::PPU cluster private storage is unavailable"
    exit 2
fi

exec 3>&1 > "$raw/launcher.log" 2>&1
export PPU_CI_ARTIFACT_DIR="$raw"
export PATH="/opt/bin:$PATH"
infra="$GITHUB_WORKSPACE/.ppu-infra/cluster-run/scripts"
export INPUT_NAMESPACE=ppu-sched INPUT_NNODES=0 INPUT_LAUNCH_MODE=each-node
export INPUT_SOURCE_DIR=/workspace/source INPUT_DMESG_POLICY=never INPUT_CLEANUP_POLICY=always
export GITHUB_OUTPUT="$raw/scheduler-output" GITHUB_ENV="$raw/scheduler-env"
export GITHUB_STEP_SUMMARY="$raw/scheduler-summary"
export GITHUB_PATH="$raw/scheduler-path" GITHUB_STATE="$raw/scheduler-state"
: > "$GITHUB_OUTPUT"

read_output() {
    awk -F= -v key="$1" '$1 == key {print substr($0, length(key)+2)}' "$GITHUB_OUTPUT" | tail -1
}

resolve_scheduled_epoch() {
    local count="${1:-1}" pod_list="" pod_json="" i from_list=true
    pod_list=$(timeout 15s kubectl get pods -n "$INPUT_NAMESPACE" -l "ppu-job=$JOB_NAME" -o json 2>/dev/null || true)
    if [[ -z "$pod_list" ]]; then
        from_list=false
        pod_list='{"items":[]}'
        for (( i = 0; i < count; i++ )); do
            pod_json=$(timeout 15s kubectl -n "$INPUT_NAMESPACE" get pod "$JOB_NAME-worker-$i" -o json 2>/dev/null || true)
            [[ -n "$pod_json" ]] || return 1
            pod_list=$(jq --argjson p "$pod_json" '.items += [$p]' <<< "$pod_list") || return 1
        done
    fi
    POD_LIST_JSON="$pod_list" EXPECTED_WORKERS="$count" START_EPOCH="$JOB_START_TIME" FROM_POD_LIST="$from_list" \
        python3 -I -B - <<'PY'
import datetime, json, os, re

start = int(os.environ["START_EPOCH"])
count = int(os.environ["EXPECTED_WORKERS"])
from_list = os.environ["FROM_POD_LIST"] == "true"
prefix = os.environ["JOB_NAME"] + "-worker-"
ts_re = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d+)?(Z|[+-]\d{2}:\d{2})$")
data = json.loads(os.environ["POD_LIST_JSON"])
items = data.get("items") if isinstance(data, dict) else None
if not isinstance(items, list) or len(items) < count:
    raise SystemExit(1)
if not from_list and all(
    isinstance(item, dict) and "conditions" not in (item.get("status") or {})
    for item in items
):
    print(start)
    raise SystemExit(0)
by_name = {
    item.get("metadata", {}).get("name"): item
    for item in items
    if isinstance(item, dict)
}
epochs = []
for idx in range(count):
    pod = by_name.get(f"{prefix}{idx}") if by_name.get(f"{prefix}{idx}") else (items[idx] if not from_list else None)
    if not isinstance(pod, dict):
        raise SystemExit(1)
    conds = (pod.get("status") or {}).get("conditions") or []
    sched = next(
        (
            c.get("lastTransitionTime")
            for c in conds
            if isinstance(c, dict)
            and c.get("type") == "PodScheduled"
            and c.get("status") == "True"
        ),
        None,
    )
    m = ts_re.fullmatch(str(sched or "").strip())
    if not m:
        raise SystemExit(1)
    tz = "+00:00" if m.group(2) == "Z" else m.group(2)
    dt = datetime.datetime.fromisoformat(m.group(1) + tz)
    epochs.append(int(dt.timestamp()))
print(max(start, min(epochs)))
PY
}

record_runtime_image() {
    local public_digest
    public_digest=$(python3 -B scripts/ci/ppu/recipe_image.py verify-pod "$1" \
        --expected-repo "$EXPECTED_IMAGE_REPO" \
        --expected-digest "$EXPECTED_IMAGE_DIGEST") || return 1
    if [[ "$SKIP_WHEEL_INSTALL" == true ]]; then
        jq -n --arg image "$public_digest" --arg tree "$RECIPE_TREE_SHA256" \
            '{runtime_image:$image, recipe_tree_sha256:$tree, install_mode:"prebuilt_image"}' \
            > "$raw/provenance.tmp" &&
            mv -- "$raw/provenance.tmp" "$raw/provenance.json"
    else
        jq --arg image "$public_digest" '. + {runtime_image:$image, install_mode:"wheel_overlay"}' \
            wheels/recipe-manifest.json > "$raw/provenance.tmp" &&
            mv -- "$raw/provenance.tmp" "$raw/provenance.json"
    fi
}

export JOB_NAME="" SOURCE_STAGE_DIR="" INPUT_JOB_STATUS=failed INPUT_WORKFLOW_STATUS=failure
phase() { printf '%s\n' "$1" > "$raw/recipe-phase.txt"; }
child=""
keepalive_pid=""
stop_keepalive() {
    if [[ -n "$keepalive_pid" ]]; then
        kill -TERM "$keepalive_pid" 2>/dev/null || true
        wait "$keepalive_pid" 2>/dev/null || true
        keepalive_pid=""
    fi
}
run_backend() {
    local label=$1 script=$2 rc=0 keepalive_s=${PPU_CI_KEEPALIVE_INTERVAL_SECONDS:-600}
    [[ "$label" == cluster_submit || "$label" == cluster_worker ]] || return 2
    [[ "$keepalive_s" =~ ^[1-9][0-9]*$ ]] || keepalive_s=600
    bash "$script" &
    child=$!
    python3 -B -c '
import sys, time
label, interval = sys.argv[1], int(sys.argv[2])
elapsed = 0
while True:
    time.sleep(interval)
    elapsed += interval
    sys.stdout.write(f"[ppu-ci] keepalive phase={label} elapsed_s={elapsed}\n")
    sys.stdout.flush()
' "$label" "$keepalive_s" </dev/null >&3 2>/dev/null &
    keepalive_pid=$!
    wait "$child" || rc=$?
    child=""
    stop_keepalive
    return "$rc"
}
finish() {
    local rc=$?
    trap - EXIT
    trap '' TERM INT
    set +e
    stop_keepalive
    if [[ -n "$child" ]]; then
        kill -TERM "$child" 2>/dev/null
        wait "$child" 2>/dev/null
    fi
    if [[ -n "$JOB_NAME" && -n "$SOURCE_STAGE_DIR" ]]; then
        timeout 15s kubectl -n "$INPUT_NAMESPACE" get pod "$JOB_NAME-worker-0" -o json > "$raw/pod-status.json" || true
        if [[ "$mode" != legacy && ! -f "$raw/provenance.json" && -s "$raw/pod-status.json" ]]; then
            record_runtime_image "$raw/pod-status.json" || true
        fi
        if ! bash "$infra/cleanup.sh" ||
            ! remaining=$(timeout 15s kubectl -n "$INPUT_NAMESPACE" get pods -l "ppu-job=$JOB_NAME" -o name) ||
            [[ -n "$remaining" || -e "$SOURCE_STAGE_DIR" ]]; then
            rc=1
            phase cleanup
        fi
    fi
    if [[ "$mode" == legacy ]]; then
        export PPU_LEGACY_RETAINED=true RECIPE_OUTCOME=failure
        (
            cd "$raw" || exit 1
            find . -type d -exec chmod 700 '{}' +
            find . -type f -exec chmod 600 '{}' +
            sums=$(mktemp)
            find . -type f -print0 | sort -z | xargs -0 -r sha256sum > "$sums"
            mv -- "$sums" SHA256SUMS
        ) || { rc=1; export PPU_LEGACY_RETAINED=false; }
        (( rc == 0 )) && export RECIPE_OUTCOME=success
        local candidate
        if ! candidate=$(mktemp 2>/dev/null) ||
            ! python3 -B scripts/ci/ppu/recipe_report.py "$candidate" 2>/dev/null ||
            ! python3 -B scripts/ci/ppu/recipe_publish.py "$candidate" \
                ppu-public/legacy.json "$public_summary" >&3 2>/dev/null; then
            echo "::error::Single-device evidence could not be published" >&3
            rc=1
        fi
        if [[ -n "$candidate" ]]; then
            rm -- "$candidate" 2>/dev/null || rc=1
        fi
        if (( rc != 0 )); then
            echo "::error::Legacy PPU cluster job failed" >&3
        fi
        exit "$rc"
    fi
    export RECIPE_OUTCOME=failure
    (( rc == 0 )) && export RECIPE_OUTCOME=success
    python3 -B scripts/ci/ppu/recipe_report.py "$raw/public-candidate.json" || rc=1
    if [[ ! -f "$raw/public-candidate.json" ]] ||
        ! python3 -B scripts/ci/ppu/recipe_publish.py "$raw/public-candidate.json" \
            ppu-public/recipe.json "$public_summary" >&3; then
        echo "::error::PPU cluster result could not be published" >&3
        rc=1
    fi
    exit "$rc"
}
public_summary=${PPU_PUBLIC_SUMMARY:?}
trap finish EXIT
trap 'INPUT_WORKFLOW_STATUS=cancelled; exit 143' TERM
trap 'INPUT_WORKFLOW_STATUS=cancelled; exit 130' INT

phase runner_preflight
[[ "$(git rev-parse HEAD)" == "${PPU_CI_SOURCE_SHA:?}" ]]
[[ "$(git -C "$infra" rev-parse HEAD)" == 96e25147971f5d2a04d828f8ad508cae38a4fa8a ]]
command -v kubectl >/dev/null
stage_root=${PPU_CI_K8S_STAGE_ROOT:?}
[[ "$stage_root" == /* && -d "$stage_root" && ! -L "$stage_root" ]]
SKIP_WHEEL_INSTALL=${PPU_CI_SKIP_WHEEL_INSTALL:-false}
[[ "$SKIP_WHEEL_INSTALL" == true || "$SKIP_WHEEL_INSTALL" == false ]]
EXPECTED_IMAGE_REPO=""
EXPECTED_IMAGE_DIGEST=""
RECIPE_TREE_SHA256=""
EXEC_TIMEOUT_MINUTES=""
case "$mode" in
    fast_sanity|model_sanity)
        [[ "$MODEL_KEY" =~ ^[a-z0-9][a-z0-9.-]*$ && -f "test/ppu/policy/models/$MODEL_KEY.yaml" ]]
        export PPU_CI_BOARD="${PPU_CI_BOARD:-ZW-M890P}"
        case "$PPU_CI_BOARD" in
            ZW-M890P) [[ "${RECIPE_PPU_COUNT:?}" =~ ^(2|4|8)$ ]] ;;
            OAM-810E) [[ "${RECIPE_PPU_COUNT:?}" =~ ^(1|4|8|16)$ ]] ;;
            *) exit 2 ;;
        esac
        python3 -B scripts/ci/ppu/recipe_publish.py --check-board "$MODEL_KEY" "$PPU_CI_BOARD"
        INPUT_NODE_SELECTOR="board-type=$PPU_CI_BOARD"
        INPUT_NPROC_PER_NODE=$RECIPE_PPU_COUNT
        INPUT_TIMEOUT_MINUTES=330
        if [[ "$mode" == fast_sanity ]]; then
            INPUT_TIMEOUT_MINUTES=${PPU_CI_FAST_SANITY_QUEUE_TIMEOUT_MINUTES:-90}
            EXEC_TIMEOUT_MINUTES=${PPU_CI_FAST_SANITY_EXEC_TIMEOUT_MINUTES:-30}
            [[ "$INPUT_TIMEOUT_MINUTES" =~ ^[1-9][0-9]*$ && "$EXEC_TIMEOUT_MINUTES" =~ ^[1-9][0-9]*$ ]] || exit 2
        fi
        resolved_image_json=$(python3 -B scripts/ci/ppu/recipe_image.py resolve \
            --image-tag "${PPU_CI_RUNTIME_IMAGE_TAG:-}" \
            --image-digest "${PPU_CI_RUNTIME_IMAGE_DIGEST:-}")
        INPUT_IMAGE=$(jq -er '.pull_ref' <<< "$resolved_image_json")
        EXPECTED_IMAGE_REPO=$(jq -er '.expected_repo' <<< "$resolved_image_json")
        EXPECTED_IMAGE_DIGEST=$(jq -r '.expected_digest // ""' <<< "$resolved_image_json")
        PPU_CI_RECIPE_IMAGE_KEY=$(jq -er '.image_key' <<< "$resolved_image_json")
        [[ "$PPU_CI_RECIPE_IMAGE_KEY" =~ ^[0-9a-f]{64}$ ]]
        [[ "${PPU_CI_JIT_ROOT:?}" == /* && "$PPU_CI_JIT_ROOT" != *[:,$'\r\n']* ]]
        export INPUT_HOST_VOLUMES="$PPU_CI_JIT_ROOT:/recipe-jit"
        export PPU_CI_RECIPE_IMAGE_KEY
        export CONTAINER_OPTIONS='shm_size: "128Gi"'
        if [[ "$PPU_CI_BOARD" == OAM-810E && "$RECIPE_PPU_COUNT" == 16 ]]; then
            export CONTAINER_OPTIONS="${CONTAINER_OPTIONS}"$'\nmemory: "1600Gi"'
        fi
        phase wheel_verification
        if [[ "$SKIP_WHEEL_INSTALL" == true ]]; then
            [[ -n "${PPU_CI_RUNTIME_IMAGE_TAG:-}${PPU_CI_RUNTIME_IMAGE_DIGEST:-}" ]]
            [[ ! -e wheels ]]
            RECIPE_TREE_SHA256=$(python3 -B scripts/ci/ppu/recipe_bundle.py checkout-digest "$PPU_CI_SOURCE_SHA")
            [[ "$RECIPE_TREE_SHA256" =~ ^[0-9a-f]{64}$ ]]
            export PPU_CI_RECIPE_TREE_SHA256="$RECIPE_TREE_SHA256"
        else
            [[ -d wheels && ! -L wheels ]]
            python3 -B scripts/ci/ppu/recipe_bundle.py check wheels "$PPU_CI_SOURCE_SHA"
        fi
        export PPU_CI_SKIP_WHEEL_INSTALL="$SKIP_WHEEL_INSTALL"
        if [[ "$mode" == model_sanity ]]; then
            (cd evalscope-wheels && sha256sum -- *.whl | cmp -s SHA256SUMS -)
        fi
        ;;
    legacy)
        [[ "$SKIP_WHEEL_INSTALL" == false ]]
        [[ -d wheels && ! -L wheels ]]
        [[ "${PPU_CI_BOARD:?}" == ZW-M890P || "$PPU_CI_BOARD" == OAM-810E ]]
        INPUT_NODE_SELECTOR="board-type=$PPU_CI_BOARD"
        INPUT_NPROC_PER_NODE=1
        INPUT_TIMEOUT_MINUTES=45
        INPUT_IMAGE=${PPU_CI_RUNTIME_IMAGE:?}
        export CONTAINER_OPTIONS='shm_size: "16Gi"'
        ;;
    *) exit 2 ;;
esac
export INPUT_NODE_SELECTOR INPUT_NPROC_PER_NODE INPUT_TIMEOUT_MINUTES INPUT_IMAGE
export INPUT_COMMAND="exec bash /workspace/source/scripts/ci/ppu/run_recipe_pod.sh"
PPU_CI_WORKER_ARTIFACT_DIR="${pod_root%/}/$(basename -- "$raw")"
export PPU_CI_WORKER_ARTIFACT_DIR
USER_ENV_JSON=$(python3 -B - <<'PY'
import json
import os
import re
import sys
from pathlib import PurePosixPath

sys.path.insert(0, "scripts/ci/ppu")
from recipe_cluster_config import PINNED_MODEL_REVISION_SPECS

keys = ["TIER", "PPU_CI_SOURCE_SHA", "PPU_CI_WORKER_ARTIFACT_DIR"]
if os.environ["TIER"] == "legacy":
    keys += [
        "PPU_CI_TARGET_MODEL_PATH", "PPU_CI_EAGLE3_MODEL_PATH",
        "PPU_CI_DFLASH_MODEL_PATH", "PPU_CI_EVAL_CACHE",
    ]
else:
    keys += [
        "MODEL_KEY",
        "PPU_CI_BOARD",
        "RECIPE_PPU_COUNT",
        "PPU_CI_RECIPE_IMAGE_KEY",
        "PPU_CI_HF_CACHE_ROOT",
        "PPU_CI_SKIP_WHEEL_INSTALL",
    ]
    if os.environ.get("PPU_CI_SKIP_WHEEL_INSTALL") == "true":
        keys += ["PPU_CI_RECIPE_TREE_SHA256"]
    if os.environ["TIER"] == "model_sanity":
        keys += ["PPU_CI_GSM8K_PATH"]
values = {key: os.environ[key] for key in keys}
stop_grace = os.environ.get("PPU_CI_POD_STOP_GRACE_SECONDS")
if stop_grace is not None and stop_grace != "":
    if not re.fullmatch(r"[0-9]+", stop_grace) or int(stop_grace) > 25:
        raise ValueError("invalid worker input")
    values["PPU_CI_POD_STOP_GRACE_SECONDS"] = stop_grace
if os.environ["TIER"] != "legacy":
    spec = PINNED_MODEL_REVISION_SPECS.get(os.environ["MODEL_KEY"])
    if spec is not None:
        revision_key, pinned_repo = spec
        revision = os.environ[revision_key]
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("expected a pinned model snapshot")
        values["PPU_CI_HF_MODEL_REVISION"] = revision
        values["PPU_CI_HF_MODEL_REVISION_REPO"] = pinned_repo
for key, value in values.items():
    if not value or any(ord(char) < 32 for char in value):
        raise ValueError("invalid worker input")
    if key.startswith("PPU_CI_") and key not in (
        "PPU_CI_BOARD",
        "PPU_CI_SOURCE_SHA",
        "PPU_CI_RECIPE_IMAGE_KEY",
        "PPU_CI_HF_MODEL_REVISION",
        "PPU_CI_HF_MODEL_REVISION_REPO",
        "PPU_CI_SKIP_WHEEL_INSTALL",
        "PPU_CI_RECIPE_TREE_SHA256",
        "PPU_CI_POD_STOP_GRACE_SECONDS",
    ):
        if not PurePosixPath(value).is_absolute() or ".." in PurePosixPath(value).parts:
            raise ValueError("expected an absolute worker path")
print(json.dumps(values))
PY
)
export USER_ENV_JSON

# Transfer the candidate revision, its Git metadata and checked wheel bundle.
# Cluster Run translates the CPU runner's staging mount into the worker view.
phase cluster_submit
job_hash=$(printf '%s' "$raw" | sha256sum | cut -c1-16)
export JOB_NAME="sglang-recipe-$job_hash"
stage_dir=$(mktemp -d "${stage_root%/}/$JOB_NAME.XXXXXXXX")
export SOURCE_STAGE_DIR="$stage_dir/source.tar.gz"
tar -czf "$SOURCE_STAGE_DIR" --exclude='./.ppu-infra' --exclude='./.git/config' \
    --exclude='./.git/config.worktree' --exclude='./.git/hooks' \
    --exclude='./.git/modules' --exclude='./.git/worktrees' -C "$GITHUB_WORKSPACE" .
run_backend cluster_submit "$infra/submit.sh"
[[ $(read_output job_status) == scheduled ]]
export JOB_START_TIME JOB_DEADLINE
JOB_START_TIME=$(read_output start_time)
JOB_DEADLINE=$(read_output deadline)
[[ "$JOB_START_TIME" =~ ^[0-9]+$ && "$JOB_DEADLINE" =~ ^[0-9]+$ ]]
if [[ -n "$EXEC_TIMEOUT_MINUTES" ]]; then
    scheduled_epoch=$(resolve_scheduled_epoch 1)
    [[ "$scheduled_epoch" =~ ^[0-9]+$ ]] || exit 1
    JOB_DEADLINE=$(( scheduled_epoch + EXEC_TIMEOUT_MINUTES * 60 ))
fi

phase cluster_worker
run_backend cluster_worker "$infra/monitor.sh"
INPUT_JOB_STATUS=$(read_output job_status)
[[ "$INPUT_JOB_STATUS" == succeeded ]]
queue_s=$(read_output queue_duration_seconds)
[[ "$queue_s" =~ ^[0-9]+$ ]] || exit 1
if [[ "$mode" != legacy ]]; then
    # The kubelet reports the worker's resolved pullable image reference.
    phase image_resolution
    timeout 15s kubectl -n "$INPUT_NAMESPACE" get pod "$JOB_NAME-worker-0" -o json > "$raw/pod-status.json"
    record_runtime_image "$raw/pod-status.json"
    jq --argjson queue "$queue_s" '.queue_s = $queue' "$raw/results/summary.json" > "$raw/summary.tmp"
    mv -- "$raw/summary.tmp" "$raw/results/summary.json"
fi
INPUT_WORKFLOW_STATUS=success
