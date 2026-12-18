#!/bin/sh
# Applies this directory's patches to the installed ai-dynamo. Fails unless ai-dynamo and ai-dynamo-runtime are
# exactly the version in the directory name and every hunk applies.
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
site=$(python3 - "${dir##*/ai-dynamo-}" <<'PY'
import importlib.metadata as m
import sys

found = {d: m.version(d) for d in ("ai-dynamo", "ai-dynamo-runtime")}
if set(found.values()) != {sys.argv[1]}:
    sys.exit(f"these patches are for ai-dynamo {sys.argv[1]}, installed: {found}")
print(m.distribution("ai-dynamo").locate_file(""))
PY
)
cd "$site"
git apply --check "$dir"/*.patch
git apply "$dir"/*.patch
echo "ai-dynamo patched in $site: $(cd "$dir" && echo *.patch)"
