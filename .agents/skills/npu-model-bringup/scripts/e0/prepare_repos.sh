#!/usr/bin/env bash
# Run locally for Git fetches or in the container for offline checkout and verification.
set -euo pipefail
export GIT_TERMINAL_PROMPT=0
export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o StrictHostKeyChecking=yes'
if [[ ${OS:-} == Windows_NT ]]; then
    git() { command git -c core.longpaths=true "$@"; }
fi
action=$1 path=$2 url=$3 ref=$4
fail() { printf '%s: %s\n' "$path" "$1" >&2; exit 1; }
[[ ! -L $path ]] || fail 'refusing a symlink'
[[ $ref != -* && -n $ref ]] || fail 'invalid Git ref'
if [[ ${path##*/} == ops-transformer ]]; then
    # PNG diagrams are on LFS; the offline checkout only needs source and docs.
    export GIT_LFS_SKIP_SMUDGE=1
fi

clone() {
    local dest=$1
    shift
    git clone -q --template= --depth=1 --branch "$ref" "$@" -- "$url" "$dest" ||
        git -c http.version=HTTP/1.1 clone -q --template= --depth=1 --branch "$ref" "$@" -- "$url" "$dest"
}

case $action in
    fetch)
        [[ ! -e $path ]] || fail 'staging directory exists'
        clone "$path" --no-checkout
        git -C "$path" rev-parse HEAD
        exit 0 ;;
    import)
        stage=$5 commit=$6
        [[ ${stage%/*} == "${path%/*}" && -d $stage/.git && ! -L $stage && ! -e $path ]] || fail 'invalid staging directory'
        [[ $(git -C "$stage" rev-parse HEAD) == "$commit" ]] || fail 'transferred commit changed'
        git -C "$stage" checkout -q HEAD -- .
        mv -T -- "$stage" "$path" ;;
    clone)
        if [[ ! -e $path ]]; then
            mkdir -p -- "${path%/*}"
            stage=$(mktemp -d "${path%/*}/.clone-XXXXXXXX")
            clone "$stage/repo"
            [[ ! -e $path && ! -L $path ]] || fail 'concurrent checkout'
            mv -T -- "$stage/repo" "$path"
            rmdir "$stage"
        fi ;;
    check) ;;
    *) fail 'expected fetch, import, clone or check' ;;
esac
[[ -d $path/.git && ! -L $path/.git ]] || fail 'not a Git checkout'
cd "$path"
[[ $(git remote get-url origin) == "$url" ]] || fail 'origin mismatch'
commit=$(git rev-parse HEAD)
[[ $commit == "$(git rev-parse --verify --end-of-options "$ref^{commit}")" ]] || fail 'ref mismatch'
dirty=$(git --no-optional-locks status --porcelain --untracked-files=normal)
[[ -z $dirty ]] || fail 'local changes; use a new clean root'
printf '%s\n' "$commit"
