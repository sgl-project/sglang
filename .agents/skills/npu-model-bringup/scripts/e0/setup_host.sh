#!/usr/bin/env bash
# Coordinator: verify the exact SSH route before registering or probing it.
set -euo pipefail
umask 077
cli=$1 alias=$2 platform=$3 action=$4 scratch=$5 deadline=$6
host=$7 port=$8 user=$9 key=${10}
shift 10
"$@" 'python3 -I -' > "$scratch/remote.json" <<'PY'
import json, platform, re, subprocess, sys, time
info = subprocess.check_output(['npu-smi','info'], text=True, timeout=20)
inventory = subprocess.check_output(['npu-smi','info','-l'], text=True, timeout=20)
socs = sorted(set(re.findall(r'Ascend(?:910|950)[A-Za-z0-9_]*', info)))
cards = re.search(r'Total Count\s*:\s*(\d+)', inventory)
if not cards or not socs:
    sys.exit('Missing physical card count or Ascend product in npu-smi')
print(json.dumps(dict(python=platform.python_version(),tz=time.strftime('%z'),
                      products=socs,physical_cards=int(cards[1]))))
PY

registry() {
    "$cli" host list --json > "$scratch/registry.json"
    python3 -I - "$scratch/registry.json" "$alias" "$host" "$port" "$user" <<'PY'
import json, sys
path, alias, *expected = sys.argv[1:]
machines = json.load(open(path))['machines']
entry = next((m for m in machines if m['alias']==alias), None)
if not entry:
    print('missing')
else:
    for k,v in zip(('host','port','user'),expected):
        if v and str(entry['ssh_'+k]) != v:
            sys.exit('Registered SSH '+k+' differs from the requested endpoint')
    print('single' if len(machines)==1 else 'multiple')
PY
}

status=$(registry)
if [[ $status == missing && $action == apply ]]; then
    args=(host add "$alias" --no-probe --machine-type "$platform")
    if [[ -n $host ]]; then args+=(--host "$host"); fi
    if [[ -n $port ]]; then args+=(--port "$port"); fi
    if [[ -n $user ]]; then args+=(--user "$user"); fi
    if [[ -n $key ]]; then args+=(--identity-file "$key"); fi
    "$cli" "${args[@]}" --json > "$scratch/registration.json"
    status=$(registry)
fi
[[ $status != missing ]] || { printf 'Host not registered; see E0.2\n' >&2; exit 1; }
# Remote doctor probes the whole registry; avoid contacting unrelated machines.
if [[ $status == single ]]; then
    "$cli" doctor --remote --json > "$scratch/remote-doctor.json"
fi
probe() {
    "$cli" probe "$alias" --refresh --timeout "$deadline" --json > "$scratch/probe.json"
}
if ! probe; then
    # MindIE also imposes a shorter per-host deadline independent of --timeout.
    if ! grep -q 'probe_deadline_exceeded' "$scratch/probe.json"; then
        printf 'Host probe failed; see E0.2\n' >&2
        exit 1
    fi
    printf '[E0] probe_deadline_exceeded; retrying once\n' >&2
    probe || { printf 'Host probe deadline exceeded twice; see E0.2\n' >&2; exit 1; }
fi
cat "$scratch/probe.json"
