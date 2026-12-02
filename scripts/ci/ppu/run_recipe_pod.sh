#!/usr/bin/env bash
# The device plugin assigns the requested cards to this isolated worker Pod.
set -euo pipefail
umask 077
root_artifact_dir=${PPU_CI_WORKER_ARTIFACT_DIR:?}
[[ -d "$root_artifact_dir" && ! -L "$root_artifact_dir" &&
    $(stat -c %a -- "$root_artifact_dir") == 700 ]] || exit 2

nnodes=${RECIPE_NNODES:-1}
node_rank=${NODE_RANK:-0}
[[ "$nnodes" =~ ^[1-9][0-9]*$ && "$node_rank" =~ ^[0-9]+$ ]] || exit 2
(( node_rank < nnodes )) || exit 2

ranks_dir=""
barrier_dir=""
if (( nnodes > 1 )); then
    ranks_dir="$root_artifact_dir/ranks"
    barrier_dir="$ranks_dir/barrier"
    mkdir -p "$ranks_dir" "$barrier_dir"
    if (( node_rank == 0 )); then
        export PPU_CI_ARTIFACT_DIR="$root_artifact_dir"
    else
        export PPU_CI_ARTIFACT_DIR="$ranks_dir/rank-$node_rank"
        mkdir -p "$PPU_CI_ARTIFACT_DIR"
    fi
    export PPU_CI_RANKS_DIR="$ranks_dir"
    export PPU_CI_NNODES="$nnodes"
    export PPU_CI_NODE_RANK="$node_rank"
else
    export PPU_CI_ARTIFACT_DIR="$root_artifact_dir"
fi

exec > "$PPU_CI_ARTIFACT_DIR/runtime.log" 2>&1

write_barrier_fallback() {
    local code=$1
    [[ -n "$barrier_dir" && -d "$barrier_dir" ]] || return 0
    local target tmp
    if (( node_rank == 0 )); then
        target="$barrier_dir/rank0.done"
        if [[ ! -f "$target" ]]; then
            tmp="${target}.partial.$$"
            printf '{"status":"%s","exit_code":%d,"source":"pod_trap"}\n' \
                "$( (( code == 0 )) && echo ok || echo error )" "$code" > "$tmp"
            mv -- "$tmp" "$target" || true
        fi
    else
        local propagated=false
        local exit_reason="pod_trap"
        if [[ -f "$barrier_dir/fail-rank-0.json" ]]; then
            propagated=true
            exit_reason="peer_failed"
        elif [[ -f "$barrier_dir/rank0.done" ]] &&
            ! grep -Eq '"status"[[:space:]]*:[[:space:]]*"ok"' "$barrier_dir/rank0.done" 2>/dev/null; then
            propagated=true
            exit_reason="rank0_error"
        else
            local _peer_fail
            for _peer_fail in "$barrier_dir"/fail-rank-*.json; do
                if [[ -f "$_peer_fail" && "$_peer_fail" != "$barrier_dir/fail-rank-${node_rank}.json" ]]; then
                    propagated=true
                    exit_reason="peer_failed"
                    break
                fi
            done
        fi
        if (( code != 0 )) && [[ "$propagated" != true ]]; then
            target="$barrier_dir/fail-rank-${node_rank}.json"
            if [[ ! -f "$target" ]]; then
                tmp="${target}.partial.$$"
                printf '{"rank":%d,"exit_code":%d,"source":"pod_trap"}\n' "$node_rank" "$code" > "$tmp"
                mv -- "$tmp" "$target" || true
            fi
        fi
        target="$barrier_dir/exit-rank-${node_rank}.json"
        if [[ ! -f "$target" ]]; then
            tmp="${target}.partial.$$"
            printf '{"rank":%d,"exit_code":%d,"reason":"%s","source":"pod_trap"}\n' \
                "$node_rank" "$code" "$exit_reason" > "$tmp"
            mv -- "$tmp" "$target" || true
        fi
    fi
    if [[ -n "$ranks_dir" && -d "$ranks_dir" ]]; then
        local status_tmp="$ranks_dir/rank-${node_rank}.status.partial.$$"
        printf '%s\n' "$code" > "$status_tmp"
        mv -- "$status_tmp" "$ranks_dir/rank-${node_rank}.status" || true
    fi
}

# The runtime image may use a different UID than the CPU runner.
# Return ownership before the runner validates and retains private evidence.
if [[ ! "${PPU_CI_POD_STOP_GRACE_SECONDS:-}" =~ ^[0-9]{1,2}$ ]] || (( 10#$PPU_CI_POD_STOP_GRACE_SECONDS > 25 )); then
    PPU_CI_POD_STOP_GRACE_SECONDS=22
fi
export PPU_CI_POD_STOP_GRACE_SECONDS
workload_pid=""
workload_pgid=""
defer_signals=0
pending_sig=""
pending_code=0
stop_workload() {
    local sig=${1:-TERM}
    local pgid=${workload_pgid:-}
    [[ -n "$pgid" ]] || return 0
    local helper_rc=0
    python3 -I -B - "$pgid" "$sig" "$PPU_CI_POD_STOP_GRACE_SECONDS" <<'PY' 2>/dev/null || helper_rc=$?
import os
import signal
import subprocess
import sys
import time

root_pgid = int(sys.argv[1])
sig_name = sys.argv[2]
grace = int(sys.argv[3])
sig_num = signal.SIGINT if sig_name == "INT" else signal.SIGTERM
own_pid = os.getpid()
pod_pid = os.getppid()
own_pgrp = os.getpgrp()
tracked_pids = {root_pgid}
tracked_pgids = {root_pgid}
ps_failed_once = False
start_mono = time.monotonic()
deadline = start_mono + grace


def _parse_proc_rows():
    rows = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return None
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8", errors="replace") as fh:
                raw = fh.read()
        except OSError:
            continue
        rparen = raw.rfind(")")
        if rparen == -1:
            continue
        fields = raw[rparen + 2 :].split()
        if len(fields) < 3:
            continue
        try:
            p = int(name)
            st = fields[0]
            pp = int(fields[1])
            pg = int(fields[2])
        except ValueError:
            continue
        if p <= 1 or p in (own_pid, pod_pid) or pp == own_pid:
            continue
        rows.append((p, pp, pg, st))
    return rows


pid_pgid = {}


def scan(max_wait):
    global ps_failed_once
    ps_timeout = min(0.8 if not ps_failed_once else 0.2, max(0.05, max_wait))
    rows = None
    proc = None
    try:
        proc = subprocess.Popen(
            ["ps", "-axo", "pid=,ppid=,pgid=,stat="],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        out, _ = proc.communicate(timeout=ps_timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"ps exited {proc.returncode}")
        rows = []
        for line in out.splitlines():
            parts = line.split(None, 3)
            if len(parts) != 4:
                continue
            try:
                p, pp, pg = int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                continue
            if p <= 1 or p in (own_pid, pod_pid) or pp == own_pid:
                continue
            rows.append((p, pp, pg, parts[3]))
    except Exception:
        ps_failed_once = True
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.kill()
            except OSError:
                pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=0.05)
            except Exception:
                pass
        if os.path.isdir("/proc"):
            rows = _parse_proc_rows()
    if rows is None:
        return False, [], False
    for p, _pp, pg, _st in rows:
        pid_pgid[p] = pg
    changed = True
    while changed:
        changed = False
        for p, pp, pg, _ in rows:
            if (
                p in tracked_pids
                or (pg > 1 and pg != own_pgrp and pg in tracked_pgids)
                or pp in tracked_pids
                or pp == pod_pid
                or (pod_pid == 1 and pp == 1)
            ):
                if p not in tracked_pids:
                    tracked_pids.add(p)
                    changed = True
                if pg > 1 and pg != own_pgrp and pg not in tracked_pgids:
                    tracked_pgids.add(pg)
                    changed = True
    live_pids = []
    live_root = False
    for p, _pp, pg, st in rows:
        if st.startswith("Z"):
            continue
        if p in tracked_pids or (pg != own_pgrp and pg in tracked_pgids):
            live_pids.append(p)
            if pg == root_pgid:
                live_root = True
    return True, live_pids, live_root


def is_proc_zombie(pid):
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
            raw = fh.read()
    except OSError:
        return False
    rparen = raw.rfind(")")
    if rparen == -1:
        return False
    return raw[rparen + 2 :].lstrip().startswith("Z")


def probe_tracked_alive():
    for pg in tracked_pgids:
        if pg <= 1 or pg == own_pgrp:
            continue
        try:
            os.killpg(pg, 0)
            if not is_proc_zombie(pg):
                return True
        except (ProcessLookupError, PermissionError):
            pass
    for p in tracked_pids:
        if p <= 1 or p in (own_pid, pod_pid):
            continue
        try:
            os.kill(p, 0)
            if not is_proc_zombie(p):
                return True
        except (ProcessLookupError, PermissionError):
            pass
    return False


signaled_pgids = set()
signaled_orphan_pids = set()


def send_graceful(signo, *, include_root, targets):
    if include_root and root_pgid > 1 and root_pgid != own_pgrp:
        if root_pgid not in signaled_pgids:
            try:
                os.killpg(root_pgid, signo)
                signaled_pgids.add(root_pgid)
            except OSError:
                if root_pgid not in signaled_orphan_pids:
                    try:
                        os.kill(root_pgid, signo)
                        signaled_orphan_pids.add(root_pgid)
                    except OSError:
                        pass
        return
    for pg in sorted(tracked_pgids):
        if pg > 1 and pg != own_pgrp and pg != root_pgid and pg not in signaled_pgids:
            try:
                os.killpg(pg, signo)
                signaled_pgids.add(pg)
            except OSError:
                pass
    for p in targets:
        pg = pid_pgid.get(p)
        if (
            p <= 1
            or p in (own_pid, pod_pid)
            or p in signaled_orphan_pids
            or (pg is not None and pg in signaled_pgids)
            or (p == root_pgid and root_pgid in signaled_pgids)
        ):
            continue
        try:
            os.kill(p, signo)
            signaled_orphan_pids.add(p)
        except OSError:
            pass


def send_kill(targets):
    for pg in sorted(tracked_pgids):
        if pg > 1 and pg != own_pgrp:
            try:
                os.killpg(pg, signal.SIGKILL)
            except OSError:
                pass
    for p in targets:
        if p > 1 and p not in (own_pid, pod_pid):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass


ps_ok, live_pids, live_root = scan(max(0.05, grace if grace > 0 else 0.8))
if ps_ok and not live_pids:
    raise SystemExit(0)
if (ps_ok and live_root) or (not ps_ok):
    send_graceful(sig_num, include_root=True, targets=[])
if ps_ok and not live_root:
    send_graceful(sig_num, include_root=False, targets=live_pids)

while True:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        break
    time.sleep(min(0.05, remaining))
    remaining = deadline - time.monotonic()
    ps_ok, live_pids, live_root = scan(max(0.05, remaining))
    if ps_ok:
        if not live_pids:
            raise SystemExit(0)
        if live_root and root_pgid not in signaled_pgids:
            send_graceful(sig_num, include_root=True, targets=[])
        if not live_root:
            send_graceful(sig_num, include_root=False, targets=live_pids)
    else:
        send_graceful(sig_num, include_root=False, targets=sorted(tracked_pids))
        if not probe_tracked_alive():
            raise SystemExit(0)

kill_deadline = time.monotonic() + 2.0
while True:
    send_kill(live_pids if ps_ok else sorted(tracked_pids))
    if time.monotonic() >= kill_deadline:
        ps_ok, live_pids, live_root = scan(0.2)
        if (ps_ok and not live_pids) or (not ps_ok and not probe_tracked_alive()):
            raise SystemExit(0)
        if (ps_ok and (live_root or root_pgid in live_pids)) or (not ps_ok):
            for probe in (os.killpg, os.kill):
                try:
                    probe(root_pgid, 0)
                    if not is_proc_zombie(root_pgid):
                        raise SystemExit(2)
                except (ProcessLookupError, PermissionError):
                    pass
        raise SystemExit(1)
    time.sleep(0.05)
    ps_ok, live_pids, _ = scan(0.2)
    if (ps_ok and not live_pids) or (not ps_ok and not probe_tracked_alive()):
        raise SystemExit(0)
PY
    if (( helper_rc != 0 )); then
        kill -KILL -- "-$pgid" "$pgid" 2>/dev/null || true
    fi
    if [[ -n "${workload_pid:-}" ]]; then
        if (( helper_rc == 0 )) || ! kill -0 "$workload_pid" 2>/dev/null; then
            wait "$workload_pid" 2>/dev/null || true
        elif (( helper_rc != 2 )); then
            local ticks=0 st=""
            while (( ticks < 10 )) && kill -0 "$workload_pid" 2>/dev/null; do
                st=""
                if [[ -r "/proc/$workload_pid/stat" ]]; then
                    st=$(sed -n 's/.*) \([^ ]\).*/\1/p' "/proc/$workload_pid/stat" 2>/dev/null || true)
                    [[ "$st" == Z* ]] && break
                fi
                kill -KILL "$workload_pid" 2>/dev/null || true
                sleep 0.05
                ticks=$((ticks + 1))
            done
            if ! kill -0 "$workload_pid" 2>/dev/null || [[ "$st" == Z* ]]; then
                wait "$workload_pid" 2>/dev/null || true
            fi
        fi
    fi
    workload_pid=""
    workload_pgid=""
    return "$helper_rc"
}
on_signal() {
    local sig=$1 code=$2
    trap '' TERM INT
    set +e
    stop_workload "$sig"
    exit "$code"
}
handle_signal() {
    if (( defer_signals )); then
        if [[ -z "$pending_sig" ]]; then
            pending_sig=$1
            pending_code=$2
        fi
        return 0
    fi
    on_signal "$1" "$2"
}
run_pod_workload() {
    local rc=0
    defer_signals=1
    python3 -I -B -c 'import os, signal, sys; os.setsid(); signal.signal(signal.SIGINT, signal.SIG_DFL); signal.signal(signal.SIGQUIT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])' "$@" </dev/null &
    workload_pid=$!
    workload_pgid=$workload_pid
    defer_signals=0
    if [[ -n "$pending_sig" ]]; then
        on_signal "$pending_sig" "$pending_code"
    fi
    wait "$workload_pid" || rc=$?
    workload_pid=""
    return "$rc"
}
run_pod_capture() {
    local __out_var=$1 rc=0 val=""
    shift
    local cap_file="$PPU_CI_ARTIFACT_DIR/.pod-capture.$$"
    rm -f -- "$cap_file"
    run_pod_workload "$@" > "$cap_file" || rc=$?
    if (( rc == 0 )); then
        val=$(tr -d '\r\n' < "$cap_file")
    fi
    rm -f -- "$cap_file"
    (( rc == 0 )) || return "$rc"
    printf -v "$__out_var" '%s' "$val"
}
finish() {
    code=$?
    trap - EXIT
    trap '' TERM INT
    set +e
    local stop_rc=0
    stop_workload TERM || stop_rc=$?
    rm -f -- "$PPU_CI_ARTIFACT_DIR"/.pod-capture.* 2>/dev/null || true
    if (( stop_rc != 0 )); then
        echo "Warning: stop_workload left unkillable process(es) or scan failure (rc=$stop_rc)" >&2
        if (( code == 0 )); then
            code=1
        fi
    fi
    write_barrier_fallback "$code"
    if [[ "$(stat -c %u -- "$root_artifact_dir")" != "$(id -u)" ]]; then
        if (( nnodes > 1 )); then
            if (( node_rank > 0 )); then
                chown -Rh --reference="$root_artifact_dir" "$PPU_CI_ARTIFACT_DIR" 2>/dev/null || code=1
                for _owned in \
                    "$ranks_dir/rank-${node_rank}.status" \
                    "$barrier_dir/fail-rank-${node_rank}.json" \
                    "$barrier_dir/exit-rank-${node_rank}.json"; do
                    [[ -e "$_owned" ]] && chown -h --reference="$root_artifact_dir" "$_owned" 2>/dev/null || true
                done
            else
                chown -Rh --reference="$root_artifact_dir" "$root_artifact_dir" 2>/dev/null || true
                for _owned in \
                    "$ranks_dir" \
                    "$barrier_dir" \
                    "$ranks_dir/rendezvous" \
                    "$ranks_dir/rank-0.status" \
                    "$barrier_dir/rank0.done"; do
                    [[ -e "$_owned" ]] && chown -h --reference="$root_artifact_dir" "$_owned" 2>/dev/null || true
                done
            fi
        else
            chown -Rh --reference="$root_artifact_dir" "$PPU_CI_ARTIFACT_DIR" || code=1
        fi
    fi
    exit "$code"
}
trap finish EXIT
trap 'handle_signal TERM 143' TERM
trap 'handle_signal INT 130' INT

cd /workspace/source
# Cluster Run preserves the CPU runner's checkout ownership in the archive.
# Trust this one unpacked checkout, then verify its candidate revision.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$PWD"
export PPU_CI_WHEEL_DIR="$PWD/wheels" PPU_CI_RECIPE_SOURCE_DIR="$PWD"
[[ $(git rev-parse HEAD) == "${PPU_CI_SOURCE_SHA:?}" ]]
if [[ "$TIER" == legacy ]]; then
    export SGLANG_TEST_METRICS_FILE="$PPU_CI_ARTIFACT_DIR/suite-metrics.jsonl"
    run_pod_workload bash scripts/ci/ppu/build_and_test.sh legacy
    exit
fi
printf '%s\n' wheel_verification > "$PPU_CI_ARTIFACT_DIR/worker-phase.txt"
skip_wheel_install="${PPU_CI_SKIP_WHEEL_INSTALL:-false}"
[[ "$skip_wheel_install" == true || "$skip_wheel_install" == false ]] || exit 2
if [[ "$skip_wheel_install" == true ]]; then
    [[ "${PPU_CI_RECIPE_TREE_SHA256:?}" =~ ^[0-9a-f]{64}$ ]]
    run_pod_capture actual_tree python3 -B scripts/ci/ppu/recipe_bundle.py checkout-digest "$PPU_CI_SOURCE_SHA"
    [[ "$actual_tree" == "$PPU_CI_RECIPE_TREE_SHA256" ]]
    cache_key="$actual_tree"
else
    run_pod_workload python3 -B scripts/ci/ppu/recipe_bundle.py check "$PPU_CI_WHEEL_DIR" "$PPU_CI_SOURCE_SHA"
    run_pod_capture cache_key python3 -B scripts/ci/ppu/recipe_bundle.py cache-key "$PPU_CI_WHEEL_DIR" "$PPU_CI_SOURCE_SHA"
fi
[[ -d "${PPU_CI_HF_CACHE_ROOT:?}/hub" && -d /recipe-jit ]]
if (( nnodes > 1 )); then
    [[ "${RECIPE_PPU_COUNT:?}" == 8 ]]
    printf '%s\n' multinode_network > "$PPU_CI_ARTIFACT_DIR/worker-phase.txt"
    run_pod_capture PPU_CI_DIST_INIT_ADDR bash scripts/ci/ppu/recipe_multinode_rendezvous.sh "$ranks_dir"
    export PPU_CI_DIST_INIT_ADDR
    hca_list_file="$PPU_CI_ARTIFACT_DIR/roce-hca-list.txt"
    run_pod_capture NCCL_IB_GID_INDEX bash scripts/ci/ppu/recipe_multinode_gid_index.sh --hca-list-file "$hca_list_file"
    export NCCL_IB_GID_INDEX
    if [[ -s "$hca_list_file" ]]; then
        detected_hcas=$(tr -d '\r\n' < "$hca_list_file")
        existing_hcas="${NCCL_IB_HCA:-${PCCL_IB_HCA:-}}"
        effective_hcas=$(python3 -I -B - "$detected_hcas" "$existing_hcas" <<'PY'
import os
from pathlib import Path
import re
import sys

sysfs = Path(os.environ.get("RECIPE_GID_SYSFS_ROOT", "/sys/class/infiniband"))


def active_ports_for(dev: str) -> list[int]:
    ports_dir = sysfs / dev / "ports"
    if not ports_dir.is_dir():
        return [1]
    ports: list[int] = []
    for pdir in sorted(ports_dir.iterdir(), key=lambda p: (not p.name.isdigit(), int(p.name) if p.name.isdigit() else 0)):
        if not pdir.name.isdigit() or int(pdir.name) <= 0 or not (pdir / "gids").is_dir():
            continue
        state_file = pdir / "state"
        if state_file.is_file():
            try:
                state_txt = state_file.read_text(encoding="utf-8", errors="replace").lower()
            except OSError:
                continue
            if "active" not in state_txt:
                continue
        ports.append(int(pdir.name))
    return ports or [1]


def parse_port(raw_port: str) -> int:
    match = re.match(r"[0-9]+", raw_port)
    return int(match.group(0)) if match else 0


dev_order: list[str] = []
eligible_ports: dict[str, list[int]] = {}
all_active_ports: dict[str, list[int]] = {}
for raw_item in sys.argv[1].lstrip("=").split(","):
    token = raw_item.strip().lstrip("=")
    if not token:
        continue
    dev, sep, port_str = token.partition(":")
    if not dev:
        continue
    if dev not in eligible_ports:
        dev_order.append(dev)
        eligible_ports[dev] = []
        all_active_ports[dev] = active_ports_for(dev)
    if sep:
        pnum = parse_port(port_str)
        if pnum > 0 and pnum not in eligible_ports[dev]:
            eligible_ports[dev].append(pnum)
    else:
        for pnum in all_active_ports[dev]:
            if pnum not in eligible_ports[dev]:
                eligible_ports[dev].append(pnum)

existing = sys.argv[2].strip()
if not existing:
    out_default: list[str] = []
    for dev in dev_order:
        elig = eligible_ports[dev]
        if not elig:
            continue
        if elig == all_active_ports[dev]:
            out_default.append(dev)
        else:
            out_default.extend(f"{dev}:{p}" for p in elig)
    print("=" + ",".join(out_default))
    raise SystemExit(0)

invert = existing.startswith("^")
rest = existing[1:] if invert else existing
exact = rest.startswith("=")
body = rest[1:] if exact else rest

entries: list[tuple[str, int | None]] = []
for raw_tok in body.split(","):
    if not raw_tok:
        continue
    prefix, sep, port_str = raw_tok.partition(":")
    if not prefix:
        continue
    entries.append((prefix, parse_port(port_str) if sep else None))


def dev_matches(dev: str, prefix: str) -> bool:
    return dev == prefix if exact else dev.startswith(prefix)


out_tokens: list[str] = []
for dev in dev_order:
    elig = eligible_ports[dev]
    matched = [(prefix, port) for prefix, port in entries if dev_matches(dev, prefix)]
    if not invert:
        if not matched:
            continue
        wildcard = any(port is None for _, port in matched)
        req_ports = {port for _, port in matched if port is not None}
        kept = [p for p in elig if wildcard or p in req_ports]
        if not kept:
            continue
        if wildcard and kept == all_active_ports[dev]:
            out_tokens.append(dev)
        else:
            out_tokens.extend(f"{dev}:{p}" for p in kept)
    else:
        if any(port is None for _, port in matched):
            continue
        excluded_ports = {port for _, port in matched if port is not None}
        kept = [p for p in elig if p not in excluded_ports]
        if not kept:
            continue
        if kept == all_active_ports[dev]:
            out_tokens.append(dev)
        else:
            out_tokens.extend(f"{dev}:{p}" for p in kept)

if not out_tokens:
    raise SystemExit(
        "gid: existing NCCL_IB_HCA/PCCL_IB_HCA excludes all RoCE rails supporting the selected GID index"
    )
print("=" + ",".join(out_tokens))
PY
)
        export NCCL_IB_HCA="$effective_hcas"
        export PCCL_IB_HCA="$effective_hcas"
    elif [[ -n "${NCCL_IB_GID_INDEX:-}" && -n "${NCCL_IB_HCA:-${PCCL_IB_HCA:-}}" && -d "${RECIPE_GID_SYSFS_ROOT:-/sys/class/infiniband}" ]]; then
        existing_hcas="${NCCL_IB_HCA:-${PCCL_IB_HCA:-}}"
        effective_hcas=$(python3 -I -B - "$NCCL_IB_GID_INDEX" "$existing_hcas" <<'PY'
import os
from pathlib import Path
import re
import sys

chosen = int(sys.argv[1])
existing = sys.argv[2].strip()
sysfs = Path(os.environ.get("RECIPE_GID_SYSFS_ROOT", "/sys/class/infiniband"))


def port_supports_gid(pdir: Path, idx: int) -> bool:
    if not (pdir / "gids").is_dir():
        return False
    state_file = pdir / "state"
    if state_file.is_file():
        try:
            if "active" not in state_file.read_text(encoding="utf-8", errors="replace").lower():
                return False
        except OSError:
            return False
    types_dir = pdir / "gid_attrs/types"
    if not types_dir.is_dir():
        types_dir = pdir / "gid_attr/types"
    for gfile in (pdir / "gids").iterdir():
        if not gfile.is_file() or not gfile.name.isdigit() or int(gfile.name) != idx:
            continue
        val = re.sub(r"\s+", "", gfile.read_text(encoding="utf-8", errors="replace").lower())
        if not val or val == "0000:0000:0000:0000:0000:0000:0000:0000" or val.startswith("fe80:"):
            return False
        if types_dir.is_dir():
            tfile = types_dir / gfile.name
            if not tfile.is_file() or "roce v2" not in tfile.read_text(encoding="utf-8", errors="replace").lower():
                return False
        return True
    return False


def parse_port(raw_port: str) -> int:
    match = re.match(r"[0-9]+", raw_port)
    return int(match.group(0)) if match else 0


invert = existing.startswith("^")
rest = existing[1:] if invert else existing
exact = rest.startswith("=")
body = rest[1:] if exact else rest
entries = []
for raw_tok in body.split(","):
    if not raw_tok:
        continue
    prefix, sep, port_str = raw_tok.partition(":")
    if prefix:
        entries.append((prefix, parse_port(port_str) if sep else None))


def dev_matches(dev: str, prefix: str) -> bool:
    return dev == prefix if exact else dev.startswith(prefix)


out_tokens: list[str] = []
for dev_dir in sorted(sysfs.iterdir()):
    ports_dir = dev_dir / "ports"
    if not dev_dir.is_dir() or not ports_dir.is_dir():
        continue
    dev = dev_dir.name
    elig = sorted(
        int(p.name)
        for p in ports_dir.iterdir()
        if p.name.isdigit() and int(p.name) > 0 and port_supports_gid(p, chosen)
    )
    if not elig:
        continue
    matched = [(prefix, port) for prefix, port in entries if dev_matches(dev, prefix)]
    if not invert:
        if not matched:
            continue
        wildcard = any(port is None for _, port in matched)
        req_ports = {port for _, port in matched if port is not None}
        kept = [p for p in elig if wildcard or p in req_ports]
        if kept:
            out_tokens.append(dev if wildcard and len(kept) == len(elig) else ",".join(f"{dev}:{p}" for p in kept))
    else:
        if any(port is None for _, port in matched):
            continue
        excluded_ports = {port for _, port in matched if port is not None}
        kept = [p for p in elig if p not in excluded_ports]
        if kept:
            out_tokens.append(dev if len(kept) == len(elig) else ",".join(f"{dev}:{p}" for p in kept))

if not out_tokens:
    raise SystemExit(
        "gid: existing NCCL_IB_HCA/PCCL_IB_HCA excludes all RoCE rails supporting the selected GID index"
    )
print("=" + ",".join(out_tokens))
PY
)
        export NCCL_IB_HCA="$effective_hcas"
        export PCCL_IB_HCA="$effective_hcas"
    fi
    GLOO_SOCKET_IFNAME=""
    run_pod_capture GLOO_SOCKET_IFNAME bash scripts/ci/ppu/recipe_multinode_gloo_iface.sh "$PPU_CI_DIST_INIT_ADDR"
    export GLOO_SOCKET_IFNAME
    # Align MASTER_ADDR/MASTER_PORT with the resolved rendezvous IP so nothing
    # in the runtime or PCCL stack tries to resolve the cluster-internal
    # *.svc.cluster.local hostname injected under hostNetwork, and bind NCCL
    # out-of-band bootstrap to the exact peer-facing interface (`=iface` avoids
    # NCCL prefix matching VLAN subinterfaces such as bond0.100).
    export MASTER_ADDR="${PPU_CI_DIST_INIT_ADDR%:*}"
    export MASTER_PORT="${PPU_CI_DIST_INIT_ADDR##*:}"
    export NNODES="$nnodes"
    export RANK="$node_rank"
    export NCCL_SOCKET_IFNAME="=${GLOO_SOCKET_IFNAME}"
    export PCCL_SOCKET_IFNAME="=${GLOO_SOCKET_IFNAME}"
    export PCCL_IB_GID_INDEX="$NCCL_IB_GID_INDEX"
    # Disable MNNVL and cuMem cross-node fabric auto-enablement (engine.py sets
    # NCCL_MNNVL_ENABLE=1 and NCCL_CUMEM_ENABLE=1 when nnodes>1 on SAIL, while
    # ZW-M890P multi-node runs over RoCE v2 without an IMEX daemon) and disable
    # custom all-reduce v2 multinode. Mirror both PCCL_* and NCCL_* names and
    # enable WARN-level private logs for deterministic diagnostics.
    export PCCL_MNNVL_ENABLE=0
    export NCCL_MNNVL_ENABLE=0
    export PCCL_CUMEM_ENABLE=0
    export NCCL_CUMEM_ENABLE=0
    # Stage cross-node RoCE v2 RDMA through host pinned memory (LOC = disable GDR)
    # to avoid ibv_reg_mr_iova2 EFAULT on device buffers across ZW-M890P nodes.
    export PCCL_NET_GDR_LEVEL=LOC
    export NCCL_NET_GDR_LEVEL=LOC
    export PCCL_DMABUF_ENABLE=0
    export NCCL_DMABUF_ENABLE=0
    export PCCL_DEBUG=WARN
    export NCCL_DEBUG=WARN
    export SGLANG_ENABLE_CUSTOM_ALL_REDUCE_V2_MULTINODE=0
    export SGLANG_WARMUP_TIMEOUT="${SGLANG_WARMUP_TIMEOUT:-3600}"
    echo "multinode: rank=${node_rank}/${nnodes} dist_init_addr=${PPU_CI_DIST_INIT_ADDR} gid=${NCCL_IB_GID_INDEX} iface=${GLOO_SOCKET_IFNAME}"
else
    [[ "${RECIPE_PPU_COUNT:?}" =~ ^(1|2|4|8|16)$ ]]
fi
if [[ "$TIER" == model_sanity ]] && (( node_rank == 0 )); then
    [[ -d "${PPU_CI_GSM8K_PATH:?}" ]]
    export PPU_CI_EVAL_WHEEL_DIR="$PWD/evalscope-wheels"
fi
[[ "${PPU_CI_RECIPE_IMAGE_KEY:?}" =~ ^[0-9a-f]{64}$ ]]
export PPU_CI_SKIP_WHEEL_INSTALL="$skip_wheel_install"
if (( nnodes > 1 )); then
    export PPU_CI_RECIPE_JIT_DIR="/recipe-jit/sglang-ci/$PPU_CI_RECIPE_IMAGE_KEY/$cache_key/$MODEL_KEY/rank-$node_rank"
else
    export PPU_CI_RECIPE_JIT_DIR="/recipe-jit/sglang-ci/$PPU_CI_RECIPE_IMAGE_KEY/$cache_key/$MODEL_KEY"
fi
run_pod_workload bash scripts/ci/ppu/recipe_container.sh "test/ppu/policy/models/$MODEL_KEY.yaml" "$TIER" --queue-s 0
