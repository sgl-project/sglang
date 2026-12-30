#!/usr/bin/env bash
# Resolve a working interpreter before dispatching E0 exactly once.
set -euo pipefail

candidates=(python3 python)
if [[ ${OS:-} == Windows_NT ]]; then candidates=(python python3 py); fi
for candidate in "${candidates[@]}"; do
    command -v "$candidate" >/dev/null || continue
    python=("$candidate")
    if [[ $candidate == py ]]; then python+=(-3); fi
    if "${python[@]}" -I -B -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; then
        exec "${python[@]}" -I -B "$(dirname -- "$0")/e0_bootstrap.py" "$@"
    fi
done
printf 'E0 needs a working Python 3.11+ (python, python3 or py -3). No active venv required.\n' >&2
exit 2
