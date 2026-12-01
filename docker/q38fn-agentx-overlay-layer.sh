#!/usr/bin/env bash
# Build one OCI layer (tar.gz) that moves the editable SGLang checkout of the a89019e image
# (/sgl-workspace/sglang) to this branch's head, for `crane append` onto that image's arm64 digest:
#   - every file under python/ that the branch adds or changes, with its git mode (no file is deleted
#     or renamed: checked); rust/, docker/ and .github/ are not runtime inputs and are left out;
#   - .git replaced (opaque) by a depth-1 repository at the head commit, no auth header.
# usage: q38fn-agentx-overlay-layer.sh SGLANG_REPO_DIR NEW_COMMIT OUT.tar.gz
set -euo pipefail
REPO=$1 NEW=$2 OUT=$3
BASE=a89019e3c6118be44d820516aaeab3056433e7ea
URL=https://github.com/sgl-project/sglang
DEST=sgl-workspace/sglang
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT

if git -C "$REPO" diff --name-status --no-renames "$BASE" "$NEW" -- python | grep -qv '^[AM]'; then
    echo "unexpected delete/rename under python/ between $BASE and $NEW" >&2; exit 1
fi
mkdir -p "$STAGE/$DEST"
git -C "$REPO" diff --raw --no-renames -z "$BASE" "$NEW" -- python | python3 -c '
import sys, subprocess, os
repo, new, root = sys.argv[1:4]
parts = sys.stdin.buffer.read().split(b"\0")
for meta, path in zip(parts[0::2], parts[1::2]):
    if not meta: continue
    mode = meta.split()[1].decode(); path = path.decode()
    blob = subprocess.check_output(["git", "-C", repo, "show", f"{new}:{path}"])
    dst = os.path.join(root, path); os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "wb").write(blob); os.chmod(dst, 0o755 if mode == "100755" else 0o644)
print(f"staged {sum(1 for m in parts[0::2] if m)} files under {root}", file=sys.stderr)
' "$REPO" "$NEW" "$STAGE/$DEST"

# .git: opaque replacement with a depth-1 repository whose HEAD is the new commit.
g="$STAGE/$DEST/.git"
git init -q --bare "$g.tmp"
git -C "$g.tmp" fetch -q --depth 1 "file://$(cd "$REPO" && pwd)" "$NEW"
git -C "$g.tmp" config core.bare false
git -C "$g.tmp" config remote.origin.url "$URL"
git -C "$g.tmp" config remote.origin.fetch '+refs/heads/*:refs/remotes/origin/*'
echo "$NEW" > "$g.tmp/HEAD"
GIT_DIR="$g.tmp" git read-tree "$NEW"
rm -f "$g.tmp/FETCH_HEAD"
mv "$g.tmp" "$g"; touch "$g/.wh..wh..opq"

tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='2026-12-01 00:00:00Z' -C "$STAGE" -czf "$OUT" sgl-workspace
ls -la "$OUT"
