#!/usr/bin/env bash
# Sync this branch with the head of SGLang PR #47271.
# This branch also contains cherry pick changes introduced by:
# https://github.com/sgl-project/sglang/pull/51024
# https://github.com/sgl-project/sglang/pull/51025
# https://github.com/sgl-project/sglang/pull/53357

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
git fetch upstream pull/47271/head
git merge --no-edit FETCH_HEAD
