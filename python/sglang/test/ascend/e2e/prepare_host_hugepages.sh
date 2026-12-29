#!/usr/bin/env bash
# Best-effort 1GB hugepage diagnostics / cleanup / reservation for multi-node NPU cases.
#
# This script is intentionally advisory: it never exits non-zero on insufficient
# hugepages or failed sysfs writes, so it cannot fail-fast the calling test.
# Callers should inspect stdout for "WARNING:" lines.
#
# Usage:
#   prepare_host_hugepages.sh [--target-gb 64] [--hugepage-kb 1048576] [--dry-run]

set -u

TARGET_GB=64
HUGEPAGE_KB=1048576
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $0 [options]
  --target-gb N       Free 1GB hugepage capacity to prepare in GiB (default: 64)
  --hugepage-kb N     Hugepage size in KiB (default: 1048576 = 1 GiB)
  --dry-run           Print diagnostics and planned writes without changing sysfs
  -h, --help          Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --target-gb)
            if [ $# -lt 2 ]; then
                echo "[prepare_host_hugepages] WARNING: --target-gb requires a value; using default ${TARGET_GB}"
                shift
            else
                TARGET_GB="$2"
                shift 2
            fi
            ;;
        --hugepage-kb)
            if [ $# -lt 2 ]; then
                echo "[prepare_host_hugepages] WARNING: --hugepage-kb requires a value; using default ${HUGEPAGE_KB}"
                shift
            else
                HUGEPAGE_KB="$2"
                shift 2
            fi
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[prepare_host_hugepages] WARNING: unknown argument '$1' (ignored)"
            shift
            ;;
    esac
done

case "${TARGET_GB}" in
    ''|*[!0-9]*)
        echo "[prepare_host_hugepages] WARNING: invalid --target-gb '${TARGET_GB}'; using 64"
        TARGET_GB=64
        ;;
esac
case "${HUGEPAGE_KB}" in
    ''|*[!0-9]*|0)
        echo "[prepare_host_hugepages] WARNING: invalid --hugepage-kb '${HUGEPAGE_KB}'; using 1048576"
        HUGEPAGE_KB=1048576
        ;;
esac

TARGET_PAGES=$(( TARGET_GB * 1024 * 1024 / HUGEPAGE_KB ))
if [ "${TARGET_PAGES}" -lt 1 ]; then
    TARGET_PAGES=1
fi

log() {
    echo "[prepare_host_hugepages] $*"
}

warn() {
    echo "[prepare_host_hugepages] WARNING: $*"
}

log "host=$(hostname 2>/dev/null || echo unknown) pod_ip=${POD_IP:-unknown} date=$(date 2>/dev/null || echo unknown)"
log "computed target: ${TARGET_PAGES} x ${HUGEPAGE_KB}kB pages (target_gb=${TARGET_GB}, dry_run=${DRY_RUN})"

# ---------------------------------------------------------------------------
# 1. Diagnostics
# ---------------------------------------------------------------------------
log "--- /proc/meminfo hugepage fields ---"
if [ -r /proc/meminfo ]; then
    grep -i "^Huge" /proc/meminfo || warn "no Huge* fields in /proc/meminfo"
else
    warn "cannot read /proc/meminfo"
fi

log "--- /proc/cmdline ---"
if [ -r /proc/cmdline ]; then
    cat /proc/cmdline
else
    warn "cannot read /proc/cmdline"
fi

log "--- NUMA memory info ---"
for meminfo in /sys/devices/system/node/node*/meminfo; do
    if [ -r "${meminfo}" ]; then
        node_name=$(basename "$(dirname "$(dirname "${meminfo}")")")
        line=$(grep -E "MemTotal|MemFree|HugePages" "${meminfo}" 2>/dev/null | tr '\n' ' ')
        log "  ${node_name}: ${line}"
    fi
done

NODE_DIRS=()
if compgen -G "/sys/devices/system/node/node*/hugepages/hugepages-${HUGEPAGE_KB}kB" >/dev/null; then
    while IFS= read -r d; do
        NODE_DIRS+=("$d")
    done < <(ls -d /sys/devices/system/node/node*/hugepages/hugepages-${HUGEPAGE_KB}kB 2>/dev/null | sort -V)
elif [ -d "/sys/kernel/mm/hugepages/hugepages-${HUGEPAGE_KB}kB" ]; then
    NODE_DIRS=("/sys/kernel/mm/hugepages/hugepages-${HUGEPAGE_KB}kB")
fi

log "--- ${HUGEPAGE_KB}kB hugepage sysfs ---"
if [ "${#NODE_DIRS[@]}" -eq 0 ]; then
    warn "no hugepages-${HUGEPAGE_KB}kB sysfs directory found; diagnostics only, cannot inspect or reserve ${TARGET_GB} GiB hugepages"
    exit 0
fi

NODE_NR=()
NODE_FREE=()
NODE_USED=()
TOTAL_NR=0
TOTAL_FREE=0
TOTAL_USED=0

refresh_state() {
    TOTAL_NR=0
    TOTAL_FREE=0
    TOTAL_USED=0
    local idx d nr free used
    for idx in "${!NODE_DIRS[@]}"; do
        d="${NODE_DIRS[$idx]}"
        nr=$(cat "${d}/nr_hugepages" 2>/dev/null || echo 0)
        free=$(cat "${d}/free_hugepages" 2>/dev/null || echo 0)
        case "${nr}" in ''|*[!0-9]*) nr=0 ;; esac
        case "${free}" in ''|*[!0-9]*) free=0 ;; esac
        used=$((nr - free))
        if [ "${used}" -lt 0 ]; then
            used=0
        fi
        NODE_NR[$idx]=${nr}
        NODE_FREE[$idx]=${free}
        NODE_USED[$idx]=${used}
        TOTAL_NR=$((TOTAL_NR + nr))
        TOTAL_FREE=$((TOTAL_FREE + free))
        TOTAL_USED=$((TOTAL_USED + used))
    done
}

print_state() {
    local label="$1" idx d nr free used surplus resv
    log "--- ${label} ---"
    for idx in "${!NODE_DIRS[@]}"; do
        d="${NODE_DIRS[$idx]}"
        nr=$(cat "${d}/nr_hugepages" 2>/dev/null || echo "${NODE_NR[$idx]:-?}")
        free=$(cat "${d}/free_hugepages" 2>/dev/null || echo "${NODE_FREE[$idx]:-?}")
        used=$((nr - free))
        if [ "${used}" -lt 0 ]; then
            used=0
        fi
        surplus=$(cat "${d}/surplus_hugepages" 2>/dev/null || echo "?")
        resv=$(cat "${d}/resv_hugepages" 2>/dev/null || echo "?")
        log "  ${d}: nr=${nr} free=${free} used=${used} surplus=${surplus} resv=${resv}"
    done
    log "  summary(${label}): total_nr=${TOTAL_NR} total_free=${TOTAL_FREE} total_used=${TOTAL_USED} target_free=${TARGET_PAGES}"
}

write_nr() {
    local d="$1" value="$2"
    if [ "${DRY_RUN}" = "1" ]; then
        log "  [dry-run] would write ${value} -> ${d}/nr_hugepages"
        return 0
    fi
    if echo "${value}" > "${d}/nr_hugepages" 2>/tmp/prepare_host_hugepages.err; then
        log "  wrote ${value} -> ${d}/nr_hugepages"
        return 0
    fi
    warn "failed to write ${value} -> ${d}/nr_hugepages: $(cat /tmp/prepare_host_hugepages.err 2>/dev/null)"
    return 1
}

distribute_pages() {
    # Add `pages` pages across NUMA nodes in up to 3 rounds; the kernel may
    # clamp a write (e.g. when contiguous 1GB memory is unavailable).
    local pages="$1"
    local round idx d add remaining nodes_remaining
    local n=${#NODE_DIRS[@]}
    for round in 1 2 3; do
        if [ "${pages}" -le 0 ]; then
            break
        fi
        remaining=${pages}
        nodes_remaining=${n}
        for idx in "${!NODE_DIRS[@]}"; do
            d="${NODE_DIRS[$idx]}"
            if [ "${remaining}" -le 0 ] || [ "${nodes_remaining}" -le 0 ]; then
                break
            fi
            add=$(( (remaining + nodes_remaining - 1) / nodes_remaining ))
            cur_nr=$(cat "${d}/nr_hugepages" 2>/dev/null || echo 0)
            case "${cur_nr}" in ''|*[!0-9]*) cur_nr=0 ;; esac
            if [ "${DRY_RUN}" = "1" ]; then
                write_nr "${d}" $((cur_nr + add))
            else
                write_nr "${d}" $((cur_nr + add)) || true
            fi
            remaining=$((remaining - add))
            nodes_remaining=$((nodes_remaining - 1))
        done
        refresh_state
        pages=$((TARGET_PAGES - TOTAL_FREE))
        log "  reserve round ${round}: total_free=${TOTAL_FREE}, remaining_deficit=${pages}"
    done
}

refresh_state
print_state "before"

# ---------------------------------------------------------------------------
# 2. Cleanup / reservation attempts
# ---------------------------------------------------------------------------
if [ "${TOTAL_FREE}" -ge "${TARGET_PAGES}" ]; then
    log "OK: free ${HUGEPAGE_KB}kB hugepages (${TOTAL_FREE}) already >= target (${TARGET_PAGES}); no cleanup needed"
    exit 0
fi

warn "insufficient free ${HUGEPAGE_KB}kB hugepages before test: need ${TARGET_PAGES}, free ${TOTAL_FREE}, total_nr ${TOTAL_NR}, used ${TOTAL_USED}"

# Phase 1: try adding pages directly while preserving existing reservation.
deficit=$(( TARGET_PAGES - TOTAL_FREE ))
log "reserve attempt 1: try to allocate ${deficit} additional free pages without releasing existing pages"
distribute_pages "${deficit}"
print_state "after direct reserve"
if [ "${TOTAL_FREE}" -ge "${TARGET_PAGES}" ]; then
    log "OK: runtime reservation reached target (${TOTAL_FREE} >= ${TARGET_PAGES})"
    exit 0
fi

# Phase 2: cleanup then reserve from scratch, only if no page is currently in use.
if [ "${TOTAL_USED}" -gt 0 ]; then
    warn "cannot cleanup/reserve from scratch: ${TOTAL_USED} x ${HUGEPAGE_KB}kB hugepages are in use; leaving existing pages untouched"
else
    log "cleanup attempt: no ${HUGEPAGE_KB}kB hugepages in use; releasing free reservation and retrying from scratch"
    if [ "${DRY_RUN}" = "0" ]; then
        for d in "${NODE_DIRS[@]}"; do
            write_nr "${d}" 0 || true
        done
        if [ -w /proc/sys/vm/compact_memory ]; then
            if echo 1 > /proc/sys/vm/compact_memory 2>/tmp/prepare_host_hugepages.err; then
                log "triggered /proc/sys/vm/compact_memory"
            else
                warn "failed to trigger compact_memory: $(cat /tmp/prepare_host_hugepages.err 2>/dev/null)"
            fi
        else
            warn "/proc/sys/vm/compact_memory is not writable; skip compaction"
        fi
    else
        for d in "${NODE_DIRS[@]}"; do
            log "  [dry-run] would reset ${d}/nr_hugepages to 0"
        done
        log "  [dry-run] would trigger /proc/sys/vm/compact_memory"
    fi
    refresh_state
    print_state "after cleanup"
    log "reserve attempt 2: try to allocate ${TARGET_PAGES} pages from scratch"
    distribute_pages "${TARGET_PAGES}"
    print_state "after cleanup+reserve"
fi

if [ "${TOTAL_FREE}" -ge "${TARGET_PAGES}" ]; then
    log "OK: free ${HUGEPAGE_KB}kB hugepages (${TOTAL_FREE}) >= target (${TARGET_PAGES}) on $(hostname 2>/dev/null || echo unknown)"
else
    warn "still insufficient free ${HUGEPAGE_KB}kB hugepages on $(hostname 2>/dev/null || echo unknown): need=${TARGET_PAGES}, free=${TOTAL_FREE}, total_nr=${TOTAL_NR}, used=${TOTAL_USED}; continuing without fail-fast (HalMemCreate may fall back to smaller pages and slow startup)"
fi

# Always return success: this script is advisory and must not fail-fast the job.
exit 0
