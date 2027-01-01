#!/bin/bash
# Remove the per-job uv venv created by ci_install_dependency.sh.
#
# Meant to run in a post-job workflow step with `if: always()` so the venv is
# destroyed even on job failure/cancel. Runner-level safety net: a cron or
# startup task should also purge stale /tmp/sglang-ci-* directories to catch
# cancelled or crashed jobs that never reached this cleanup.

# Best-effort cleanup: never fail the job.
set +e
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

# Reclaim leaked sglang /dev/shm segments at teardown. SGLang processes are torn
# down with SIGKILL, which skips their unlink paths, so sgl_shm_* /
# multi_tokenizer_args_* segments accumulate and eventually fill /dev/shm — the
# next scheduler then SIGBUSes at init ("Fatal Python error: Bus error",
# scheduler died exit code -7).
#
# Reuse the canonical sweep (stale_shm_cleanup.py, the same one ci_install_
# dependency.sh runs at job startup) rather than a flat age delete: it is
# name-scoped and removes a segment only if its embedded creator pid is dead. So
# a concurrent or long-running job's live segments — and any non-job files the
# CI user owns (the runner agent, daemons, reparented supervisors) — are never
# touched, and there is no age race to re-trigger the very SIGBUS this guards
# against. Runs independent of venv mode (before the USE_VENV early-exit below).
# Best effort: never fails the job.
SHM_CLEANUP="${REPO_ROOT}/python/sglang/srt/utils/stale_shm_cleanup.py"
if [ -f "$SHM_CLEANUP" ]; then
    SGLANG_IS_IN_CI=true python3 "$SHM_CLEANUP" || true
fi

# Bound the persistent uv cache (~/.cache/uv, bind-mounted and shared across all
# runner containers). Nothing else evicts it, so it grows unbounded — on the 5090
# hosts it reached ~500 GB and filled the disk, failing jobs with ENOSPC at
# dependency install. Prune only under real disk pressure so healthy jobs pay
# nothing (just a df check) and no rebuildable wheel is dropped until it matters:
# `uv cache prune --ci` keeps downloaded wheels + sdist archives (no re-download)
# but drops built wheels, so a later install may recompile source-built packages.
# Best effort; runs regardless of venv mode; never fails the job.
#
# Concurrent jobs on other runners may be using the shared cache. uv's cache
# lock makes the prune wait for them (bounded by UV_LOCK_TIMEOUT; on timeout we
# skip). It does not cover the per-runner caches install_sglang keeps next to
# the shared root, so only this runner's own one is touched, below.
if command -v uv >/dev/null 2>&1; then
    cache_dir="$(uv cache dir 2>/dev/null || echo "${HOME:-/root}/.cache/uv")"
    df_dir="$cache_dir"
    [ -d "$df_dir" ] || df_dir=/
    used="$(df --output=pcent "$df_dir" 2>/dev/null | tr -dc '0-9')"
    if [ "${used:-0}" -ge 85 ]; then
        echo "uv cache filesystem at ${used}% — pruning"
        UV_LOCK_TIMEOUT="${UV_LOCK_TIMEOUT:-120}" UV_CACHE_DIR="$cache_dir" \
            uv cache prune --ci >/dev/null 2>&1 \
            || echo "uv cache prune skipped for $cache_dir (busy or failed)"
        prune_runner_cache=1
    fi
    # This runner's own install cache: only this runner uses it and its job is
    # over, so clear it outright. `prune --ci` keeps downloaded wheels, which
    # pile up across dependency bumps. Also clear it when it outgrows
    # SGLANG_CI_UV_RUNNER_CACHE_MAX_GB, so it stays bounded on hosts that never
    # reach disk pressure.
    runner_cache="${cache_dir}-runners/${RUNNER_NAME:-}"
    if [ -n "${RUNNER_NAME:-}" ] && [ -d "$runner_cache" ]; then
        clear_runner_cache="${prune_runner_cache:-0}"
        # du walks the whole cache, so measure it against the cap at most
        # once a day rather than at the end of every job.
        size_stamp="${runner_cache}.size-checked"
        if [ "$clear_runner_cache" -eq 0 ] \
            && [ -z "$(find "$size_stamp" -mmin -1440 2>/dev/null)" ]; then
            touch "$size_stamp"
            runner_cache_gb="$(du -sxBG "$runner_cache" 2>/dev/null | cut -f1 | tr -dc '0-9')"
            if [ "${runner_cache_gb:-0}" -gt "${SGLANG_CI_UV_RUNNER_CACHE_MAX_GB:-30}" ]; then
                clear_runner_cache=1
            fi
        fi
        if [ "$clear_runner_cache" -eq 1 ]; then
            echo "Clearing this runner's uv cache ${runner_cache}"
            UV_CACHE_DIR="$runner_cache" uv cache clean >/dev/null 2>&1 \
                || rm -rf "$runner_cache"
        fi
    fi
fi

# Skip entirely when venv mode is disabled — no /tmp/sglang-ci-* dir exists
# and there's nothing to sweep. Matches the USE_VENV parsing in
# ci_install_dependency.sh (accepts 1/true/yes, case-insensitive).
USE_VENV_RAW="${USE_VENV:-true}"
case "$(printf '%s' "$USE_VENV_RAW" | tr '[:upper:]' '[:lower:]')" in
    1 | true | yes) ;;
    *)
        echo "USE_VENV=${USE_VENV_RAW}: skipping venv cleanup"
        exit 0
        ;;
esac

# Prefer the path propagated via GITHUB_ENV. Fallback: glob for any venv from
# this run+job (covers the case where install crashed before exporting the path).
if [ -n "${SGLANG_CI_VENV_PATH:-}" ] && [ -d "$SGLANG_CI_VENV_PATH" ]; then
    if rm -rf "$SGLANG_CI_VENV_PATH"; then
        echo "Cleaned up venv: $SGLANG_CI_VENV_PATH"
    else
        echo "::warning::Failed to remove $SGLANG_CI_VENV_PATH — runner cron should sweep /tmp/sglang-ci-*"
    fi
else
    matched=0
    for venv in /tmp/sglang-ci-${GITHUB_RUN_ID:-unknownrun}-${GITHUB_JOB:-unknownjob}-*; do
        [ -d "$venv" ] || continue
        matched=1
        if rm -rf "$venv"; then
            echo "Cleaned up venv (via glob): $venv"
        else
            echo "::warning::Failed to remove $venv — runner cron should sweep /tmp/sglang-ci-*"
        fi
    done
    [ "$matched" -eq 0 ] && echo "No venv to clean for run=${GITHUB_RUN_ID:-?} job=${GITHUB_JOB:-?}"
fi

# Sweep stale venvs from cancelled/crashed jobs that never reached cleanup.
# Any /tmp/sglang-ci-* dir older than 4 hours is considered orphaned.
stale_count=0
for venv in /tmp/sglang-ci-*; do
    [ -d "$venv" ] || continue
    if find "$venv" -maxdepth 0 -mmin +240 -print -quit | grep -q .; then
        rm -rf "$venv" && stale_count=$((stale_count + 1))
    fi
done
[ "$stale_count" -gt 0 ] && echo "Swept $stale_count stale venv(s) older than 4h"

exit 0
