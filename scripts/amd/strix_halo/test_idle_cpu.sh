#!/usr/bin/env bash
# Measure idle CPU of a running SGLang/YuE2 server on Strix Halo (WSL2).
#
# It samples /proc/<pid>/task/*/stat for the server processes, so it reports
# actual CPU time rather than `ps %CPU` (which is a lifetime average and stays
# high after model load).  It also prints a short vmstat window and fails if
# the combined idle CPU is above a threshold.
#
# Usage:
#   bash scripts/amd/strix_halo/test_idle_cpu.sh
#   bash scripts/amd/strix_halo/test_idle_cpu.sh --seconds 15 --threshold 25
#   bash scripts/amd/strix_halo/test_idle_cpu.sh --pid 12345
#   bash scripts/amd/strix_halo/test_idle_cpu.sh --url http://127.0.0.1:30065/health
#   PORT=30065 HEALTH_URL=http://127.0.0.1:30065/health bash ...
#
# Exit codes: 0 = pass, 1 = above threshold, 2 = no server process found.
set -euo pipefail

DURATION=10
THRESHOLD_PCT=25
TARGET_PID=""
PORT="${PORT:-30065}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:${PORT}/health}"

usage() {
    sed -n '2,16p' "$0"
    exit 0
}

die() {
    echo "error: $*" >&2
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --seconds|-s) DURATION="$2"; shift 2 ;;
        --threshold|-t) THRESHOLD_PCT="$2"; shift 2 ;;
        --pid) TARGET_PID="$2"; shift 2 ;;
        --url) HEALTH_URL="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

case "$DURATION" in
    ''|*[!0-9]*) die "--seconds must be a positive integer" ;;
esac
[ "$DURATION" -gt 0 ] || die "--seconds must be > 0"

find_pid_by_comm() {
    ps -eo pid=,comm= | awk -v c="$1" '$2 == c {print $1; exit}'
}

MAIN_PID=""
WORKER_PID=""

if [ -n "$TARGET_PID" ]; then
    [ -d "/proc/$TARGET_PID" ] || die "pid $TARGET_PID does not exist"
else
    MAIN_PID="$(find_pid_by_comm sglang || true)"
    WORKER_PID="$(find_pid_by_comm 'sgl_diffusion::' || true)"
fi

PIDS=()
[ -n "$MAIN_PID" ] && PIDS+=("$MAIN_PID")
[ -n "$WORKER_PID" ] && PIDS+=("$WORKER_PID")
[ "${#PIDS[@]}" -gt 0 ] || die "no 'sglang'/'sgl_diffusion::' process found"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

snapshot() {
    local out="$1" p t tid ticks comm
    : >"$out"
    for p in "${PIDS[@]}"; do
        [ -d "/proc/$p" ] || continue
        for t in "/proc/$p"/task/*; do
            [ -r "$t/stat" ] || continue
            tid="${t##*/}"
            ticks="$(awk '{print $14 + $15}' "$t/stat" 2>/dev/null || echo 0)"
            comm="$(tr ' ' '_' <"$t/comm" 2>/dev/null || echo '?')"
            printf '%s %s %s %s\n' "$p" "$tid" "$ticks" "$comm" >>"$out"
        done
    done
}

label_for_pid() {
    if [ "$1" = "$MAIN_PID" ]; then
        echo "main  (sglang)"
    elif [ "$1" = "$WORKER_PID" ]; then
        echo "worker(sgl_diffusion)"
    else
        echo "pid $1"
    fi
}

echo "=== Strix Halo idle CPU test ==="
echo "duration: ${DURATION}s   threshold: ${THRESHOLD_PCT}% of one core"
for p in "${PIDS[@]}"; do
    printf 'process: %-28s pid=%s\n' "$(label_for_pid "$p")" "$p"
done
if command -v curl >/dev/null 2>&1; then
    if curl -sf --max-time 3 "$HEALTH_URL" >/dev/null 2>&1; then
        echo "health: OK ($HEALTH_URL)"
    else
        echo "health: FAIL ($HEALTH_URL)"
    fi
fi

snapshot "$TMP/before"
sleep "$DURATION"
snapshot "$TMP/after"

# Join before/after snapshots and compute per-thread tick deltas.
awk '
    FNR == NR { before[$1 " " $2] = $3; next }
    {
        key = $1 " " $2
        if (!(key in before)) next
        delta = $3 - before[key]
        if (delta < 0) delta = 0
        print delta, $1, $2, $4
    }
' "$TMP/before" "$TMP/after" >"$TMP/threads"

TOTAL_TICKS="$(awk '{s += $1} END {print s + 0}' "$TMP/threads")"
CLK_TCK="$(getconf CLK_TCK 2>/dev/null || echo 100)"
PCT="$(awk -v t="$TOTAL_TICKS" -v hz="$CLK_TCK" -v sec="$DURATION" \
    'BEGIN {printf "%.2f", t * 100.0 / (hz * sec)}')"

echo
echo "CPU time (ticks over ${DURATION}s, CLK_TCK=${CLK_TCK}):"
for p in "${PIDS[@]}"; do
    pticks="$(awk -v p="$p" '$2 == p {s += $1} END {print s + 0}' "$TMP/threads")"
    ppct="$(awk -v t="$pticks" -v hz="$CLK_TCK" -v sec="$DURATION" \
        'BEGIN {printf "%.2f", t * 100.0 / (hz * sec)}')"
    printf '  %-28s %6.2f%% of one core  (%s ticks)\n' \
        "$(label_for_pid "$p")" "$ppct" "$pticks"
done
printf '  %-28s %6.2f%% of one core  (%s ticks)\n' "TOTAL" "$PCT" "$TOTAL_TICKS"

echo
echo "top threads:"
if [ -s "$TMP/threads" ]; then
    awk -v hz="$CLK_TCK" -v sec="$DURATION" \
        '{printf "%.2f %s %s %s\n", $1 * 100.0 / (hz * sec), $2, $3, $4}' \
        "$TMP/threads" | sort -k1,1nr | head -10 |
        while read -r pct pid tid comm; do
            printf '  %6.2f%%  pid=%-7s tid=%-7s %s\n' "$pct" "$pid" "$tid" "$comm"
        done
else
    echo "  (no thread samples)"
fi

if command -v vmstat >/dev/null 2>&1; then
    echo
    echo "=== vmstat (1s x 3) ==="
    vmstat 1 3 | tee "$TMP/vmstat"
    VM_IDLE="$(awk 'NR > 2 {idle += $15; n++} END {
        if (n) printf "%.1f", idle / n; else print "n/a"
    }' "$TMP/vmstat")"
    echo "vmstat average idle: ${VM_IDLE}%"
fi

echo
if awk -v p="$PCT" -v t="$THRESHOLD_PCT" 'BEGIN {exit (p <= t ? 0 : 1)}'; then
    echo "RESULT: PASS  (${PCT}% <= ${THRESHOLD_PCT}% of one core)"
    exit 0
fi
echo "RESULT: FAIL  (${PCT}% > ${THRESHOLD_PCT}% of one core)"
echo "Check the top threads above; ROCr AsyncEventsLoop spinning is the usual"
echo "cause on WSL2.  Rebuild/refresh the patched runtime with:"
echo "  bash scripts/amd/strix_halo/build_hsa_idle_runtime.sh"
exit 1
