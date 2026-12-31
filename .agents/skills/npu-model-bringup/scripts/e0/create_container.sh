#!/usr/bin/env bash
# Host only. Return a Docker inspection for the coordinator to verify before start.
set -euo pipefail

die() { printf 'E0 Docker: %s\n' "$*" >&2; exit 1; }
check_storage() {
    local model=$1 root free mount
    root=$(docker info --format '{{.DockerRootDir}}')
    [[ -d $root ]] || die 'cannot identify Docker storage'
    free=$(df -PB1 -- "$root" | awk 'NR == 2 {print $4}')
    [[ $free =~ ^[0-9]+$ ]] || die 'cannot read Docker free space'
    # Allow at least 1 GiB for code, benchmark dependencies and the writable layer.
    (( free >= 1073741824 )) || die "Docker storage $root has $free bytes available; do not pull or create"
    if [[ $model == /mnt/* ]]; then
        mount=$(findmnt -n -o TARGET -T "$model") || die 'check the model data mount'
        [[ -n $mount && $mount != / ]] || die 'model path is on the root filesystem, not a mounted data volume'
    fi
}

resolve_image() {
    local image=$1 action=$2
    if [[ $action == apply && $image != sha256:* ]] &&
        [[ -z $(docker image ls --quiet --no-trunc -- "$image") ]]; then
        docker pull --quiet -- "$image" >&2
    fi
    docker image inspect --format '{{.Id}}' -- "$image"
}

driver_dir=/usr/local/Ascend/driver/lib64/driver

driver_env() {
    # A CANN device stub can shadow the mounted HAL in non-login docker exec.
    docker image inspect --format '{{json .Config.Env}}' -- "$1" | python3 -I -B -c '
import json, sys
prefix = "LD_LIBRARY_PATH="
env = json.load(sys.stdin) or []
value = next((v[len(prefix):] for v in env if v.startswith(prefix)), "")
paths = value.split(":")
stub = None
for i, path in enumerate(paths):
    path = path.rstrip("/")
    if path == sys.argv[1]:
        if stub is not None:
            paths.insert(stub, paths.pop(i))
            print(prefix + ":".join(paths))
        break
    if stub is None and path.endswith("/devlib/device"):
        stub = i
' "$driver_dir"
}

create() {
    local model=$1 expected=$2 platform=$3 node path override
    local -a devices=() ids=() mounts=() env_args=()
    [[ $name =~ ^bringup-e0-[a-f0-9]{16}$ && $image_id =~ ^sha256:[a-f0-9]{64}$ ]] || die 'invalid binding'
    [[ $model == /*/* && $model != /home/weights && $model != *','* && -d $model ]] || die 'expected a model directory'
    [[ $(realpath -e -- "$model") == "$model" ]] || die 'use the canonical model directory'
    [[ -n $(find "$model" -mindepth 1 -maxdepth 1 -print -quit) ]] || die 'empty model directory'
    for node in /dev/davinci[0-9]*; do
        [[ $node =~ ^/dev/davinci[0-9]+$ && -c $node ]] || continue
        ids+=("${node#/dev/davinci}")
        devices+=(--device "$node")
    done
    ((${#ids[@]})) || die 'no Ascend device nodes'
    [[ $(printf '%s\n' "${ids[@]}" | sort -n | paste -sd, -) == "$expected" ]] || die 'device set changed since probe'
    for node in /dev/davinci_manager /dev/hisi_hdc; do
        [[ -c $node ]] || die "missing $node"
        devices+=(--device "$node")
    done
    if [[ -c /dev/devmm_svm ]]; then devices+=(--device /dev/devmm_svm); fi
    for path in /usr/local/sbin /usr/local/Ascend/driver /etc/ascend_install.info "$model"; do
        [[ -e $path ]] || die "missing mount source $path"
        mounts+=(--mount "type=bind,src=$path,dst=$path,readonly")
    done
    for path in /usr/local/Ascend/firmware /usr/local/dcmi /var/queue_schedule /etc/hccn.conf; do
        if [[ -e $path ]]; then mounts+=(--mount "type=bind,src=$path,dst=$path,readonly"); fi
    done
    case $platform in
        A3) ;;
        A5) env_args+=(--env ASCEND_USE_FIA=1) ;;
        *) die 'unsupported platform' ;;
    esac
    [[ $(resolve_image "$image_id" check) == "$image_id" ]] || die 'image ID changed'
    if [[ -f $driver_dir/libascend_hal.so ]]; then
        override=$(driver_env "$image_id") || die 'cannot inspect image library paths'
        if [[ -n $override ]]; then env_args+=(--env "$override"); fi
    fi
    docker create --name "$name" --label "sglang.bringup.e0=$name" \
        --privileged --network host --ipc host --shm-size 16g --ulimit memlock=-1:-1 \
        "${devices[@]}" "${mounts[@]}" "${env_args[@]}" --entrypoint sleep "$image_id" infinity
}

inventory() {
    docker exec -i "$1" python3 -I -B - "$2" "$3" <<'PY'
import json, os, platform, re, subprocess, sys
from pathlib import Path

weights, root = map(Path, sys.argv[1:])
parent = next(p for p in (root, *root.parents) if p.exists())
if not parent.is_dir() or not os.access(parent, os.W_OK):
    sys.exit('Need a writable work directory')
if any(p.resolve() != p for p in [root, root/'repos', root/'aisbench']):
    sys.exit('Work directory cannot contain symlinks')
files = [p for p in weights.rglob('*') if p.is_file()]
if not files:
    sys.exit('No files in the model directory')
toolkit = Path(os.getenv('ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest'))
version = None
for marker in [*toolkit.glob('*-linux/ascend_toolkit_install.info'), toolkit/'compiler/version.info', toolkit/'version.cfg']:
    if marker.is_file():
        match = re.search(r'^version=([^\s]+)', marker.read_text(), re.I | re.M)
        if match:
            version = match[1]
            break
# Driver diagnostics may appear on stdout when the child exits.
probe = """
import torch_npu as n
print('E0_COUNT', n.__version__, n.npu.device_count())
with open('/proc/self/maps') as maps:
    for line in maps:
        if '/libascend_hal.so' in line:
            print('E0_HAL', line.split(None, 5)[5].strip())
            break
"""
check = subprocess.run([sys.executable, '-I', '-B', '-c', probe],
    text=True, capture_output=True, timeout=60)
match = re.search(r'^E0_COUNT (\S+) (\d+)$', check.stdout, re.M)
hal = re.search(r'^E0_HAL (/.+)$', check.stdout, re.M)
count = int(match[2]) if match and not check.returncode else None
ids = sorted(int(d.name[7:]) for d in Path('/dev').glob('davinci[0-9]*') if d.name[7:].isdigit() and d.is_char_device())
print(json.dumps(dict(python=sys.version.split()[0], architecture=platform.machine(),
    torch_npu=match[1] if match else None, torch_npu_count=count, device_ids=ids,
    hal_library=hal[1] if hal else None,
    runtime_error=None if count == len(ids) and count else (check.stderr+check.stdout)[-400:],
    cann=version, ascend_use_fia=os.getenv('ASCEND_USE_FIA'), weights_path=str(weights),
    weights_files=len(files), weights_bytes=sum(p.stat().st_size for p in files))))
PY
}

case ${1:-} in
    driver-env) driver_env "$2"; exit ;;
    inventory) inventory "$2" "$3" "$4"; exit ;;
    image)
        if [[ $3 == apply ]]; then check_storage "$4"; fi
        resolve_image "$2" "$3"; exit ;;
    storage) check_storage "$2"; exit ;;
    inspect) id=$2 ;;
    create)
        [[ $7 == --privileged ]] || die 'privileged creation requires explicit approval'
        name=$2 image_id=$3
        names=$(docker container ls -a --format '{{.Names}}')
        if grep -Fxq -- "$name" <<< "$names"; then
            id=$name
        else
            check_storage "$4"
            id=$(create "$4" "$5" "$6")
            [[ $id =~ ^[0-9a-f]{64}$ ]] || die 'unknown create outcome; retry same binding'
        fi ;;
    *) die 'expected image, inspect, create, storage, driver-env or inventory' ;;
esac
docker container inspect --format '{{json .}}' -- "$id"
