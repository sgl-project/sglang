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
    avail_gb="$(df -BG --output=avail "$df_dir" 2>/dev/null | tr -dc '0-9')"
    # Prune only when the disk is both mostly full and short on absolute free
    # space: 85% of a multi-TB disk still leaves hundreds of GB.
    min_free_gb="${SGLANG_CI_UV_PRUNE_MIN_FREE_GB:-300}"
    if [ "${used:-0}" -ge 85 ] && [ "${avail_gb:-0}" -lt "$min_free_gb" ]; then
        echo "uv cache filesystem at ${used}% (${avail_gb} GB free) — pruning"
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
        runner_cache_gb="$(du -sxBG "$runner_cache" 2>/dev/null | cut -f1 | tr -dc '0-9')"
        if [ "${prune_runner_cache:-0}" -eq 1 ] \
            || [ "${runner_cache_gb:-0}" -gt "${SGLANG_CI_UV_RUNNER_CACHE_MAX_GB:-30}" ]; then
            echo "Clearing this runner's uv cache ${runner_cache} (${runner_cache_gb} GB)"
            UV_CACHE_DIR="$runner_cache" uv cache clean >/dev/null 2>&1 \
                || rm -rf "$runner_cache"
        fi
    fi
fi

# Remove diffusion overlay models materialized under the legacy per-container
# path. Since the diffusion cache moved to the shared mount
# (SGLANG_DIFFUSION_CACHE_ROOT), only jobs from branches that predate the move
# still write here, and nothing reuses or evicts these copies (tens of GB each).
# Skip copies touched in the last 2 hours or held open by a process.
legacy_overlay_dir="${HOME:-/root}/.cache/sgl_diffusion/materialized_models"
if [ -d "$legacy_overlay_dir" ] \
    && [ "${SGLANG_DIFFUSION_CACHE_ROOT:-}" != "${HOME:-/root}/.cache/sgl_diffusion" ]; then
    swept=0
    for model_dir in "$legacy_overlay_dir"/*; do
        [ -d "$model_dir" ] || continue
        find "$model_dir" -maxdepth 0 -mmin -120 -print -quit | grep -q . && continue
        find /proc/[0-9]*/fd -lname "$model_dir/*" -print -quit 2>/dev/null | grep -q . && continue
        rm -rf "$model_dir" && swept=$((swept + 1))
    done
    [ "$swept" -gt 0 ] && echo "Swept $swept stale diffusion overlay model(s) from $legacy_overlay_dir"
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
