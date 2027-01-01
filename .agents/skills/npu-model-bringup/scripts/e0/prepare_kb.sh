#!/usr/bin/env bash
# Keep both retrieval repositories on the coordinator, outside target-side staging.
set -euo pipefail
root=$1 action=$2
shift 2
[[ $action == clone || $action == check ]] || exit 2
git_task=$(dirname "$0")/prepare_repos.sh
for name in cannbot-knowledge sglang-kb; do
    path=$root/$name
    created=0
    if [[ ! -e $path ]]; then created=1; fi
    commit=$(bash "$git_task" "$action" "$path" "$1" "$2")
    printf '%s %s %s\n' "$name" "$commit" "$created"
    shift 2
done
