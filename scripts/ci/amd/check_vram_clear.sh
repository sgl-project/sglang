#!/bin/bash

# Return 0 for clear, 1 for verified busy, and 2 for unavailable telemetry.
check_vram_clear() {
    local vram_threshold_percent=5  # Allow up to 5% VRAM usage
    local memory_usage usage_status=0

    if ! command -v rocm-smi >/dev/null 2>&1; then
        echo "ERROR: rocm-smi is unavailable; cannot verify GPU VRAM usage."
        return 2
    fi

    echo "Checking ROCm GPU VRAM usage..."
    if ! memory_usage=$(rocm-smi --showmemuse --showbus); then
        echo "ERROR: rocm-smi failed; cannot verify GPU VRAM usage."
        return 2
    fi
    printf '%s\n' "$memory_usage"
    awk -v threshold="$vram_threshold_percent" '
        /PCI Bus:|GPU Memory Allocated \(VRAM%\):/ {
            if (!match($0, /^[[:space:]]*GPU\[[0-9]+\]/)) {
                invalid = 1
                next
            }
            gpu = substr($0, RSTART, RLENGTH)
            sub(/^[[:space:]]*/, "", gpu)
            sub(/^[^:]+:[[:space:]]*/, "")
            if (/^PCI Bus:/) {
                if (gpu in devices || $0 !~ /^PCI Bus:[[:space:]]*[[:xdigit:]]+:[[:xdigit:]]+:[[:xdigit:]]+\.[0-7][[:space:]]*$/) {
                    invalid = 1
                }
                devices[gpu] = 1
                device_count++
                next
            }
            count++
            sub(/^GPU Memory Allocated \(VRAM%\):[[:space:]]*/, "")
            if (gpu in readings || $0 !~ /^[0-9]+([.][0-9]+)?[[:space:]]*$/ || $0 + 0 > 100) {
                invalid = 1
            } else if ($0 + 0 > threshold) {
                busy = 1
            }
            readings[gpu] = 1
        }
        END {
            if (!count || invalid || count != device_count) exit 2
            for (gpu in devices) {
                if (!(gpu in readings)) exit 2
            }
            if (busy) exit 1
        }
    ' <<< "$memory_usage" || usage_status=$?

    case "$usage_status" in
        0) echo "✓ VRAM usage is within acceptable limits on all GPUs" ;;
        1) echo "ERROR: VRAM usage exceeds threshold (${vram_threshold_percent}%) on some GPUs." ;;
        *) echo "ERROR: rocm-smi returned incomplete or invalid VRAM readings; cannot verify all GPUs."
           return 2 ;;
    esac
    return "$usage_status"
}

# If this script is run directly (not sourced), run the check
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    set -e
    check_vram_clear
fi
