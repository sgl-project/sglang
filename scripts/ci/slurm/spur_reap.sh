#!/usr/bin/env bash
# Remove the docker containers a Spur job left behind, then print what happened.
#
# Usage: spur_reap.sh <spur-job-id>...
#
# Containers are started -d (detached) on Spur, so scancel alone leaves them
# holding GPU memory. For each job: expand its compressed NodeList (Spur before
# v0.15.0 has no `scontrol show hostnames`), ssh to every node and remove only the
# containers labelled spur_job_id=<job>, so another leg's containers on the same
# node are left alone. Each node is bounded by `timeout`: `docker rm -f` on a
# container stuck in the GPU driver never returns, and that must not block the
# caller. Always exits 0; the result per node is logged, not enforced.
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for job in "$@"; do
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "[reap] skip non-numeric job id: $job" >&2; continue; }
    nodelist=$(scontrol show job "$job" 2>/dev/null | tr ' ' '\n' | sed -n 's/^NodeList=//p')
    nodes=$(python3 "$SCRIPT_DIR/expand_hostlist.py" "$nodelist") || true
    if [[ -z "$nodes" ]]; then
        echo "[reap] job $job: no nodes resolved from NodeList='${nodelist}'" >&2
        continue
    fi
    # Nodes in parallel, so the wall time is one timeout, not one per node.
    for node in $nodes; do
        (
            out=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 -n "$node" \
                "ids=\$(docker ps -aq --filter label=spur_job_id=$job) || exit; [ -z \"\$ids\" ] || docker rm -f \$ids" 2>&1)
            rc=$?
            echo "[reap] job $job node $node rc=$rc removed: $(echo "$out" | tr '\n' ' ')" >&2
        ) &
    done
    wait
done
exit 0
