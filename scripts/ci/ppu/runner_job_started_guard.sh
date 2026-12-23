#!/bin/bash
set -uo pipefail

# Install a root-owned copy from trusted main on each PPU runner host, outside
# the runner work directory. Never install or run the hook from a PR checkout.
# Use /usr/local/sbin/ppu-runner-job-started-guard (root:root, mode 0755).
# Set this in the runner's .env, then restart the runner:
#   ACTIONS_RUNNER_HOOK_JOB_STARTED=/usr/local/sbin/ppu-runner-job-started-guard
# A nonzero exit stops the job before its steps. The PR workflow's commit gate
# still decides whether approved PR code can run under pull_request_target.

refuse() {
  echo "::error title=PPU runner guard::Refusing this job: $1" >&2
  exit 1
}

repo=sgl-project/sglang
base=refs/heads/main
prefix="$repo/.github/workflows"
[[ "${GITHUB_REPOSITORY:-}" == "$repo" ]] || refuse 'unexpected repository'
[[ "${GITHUB_REF:-}" == "$base" ]] || refuse 'expected main as the triggering ref'

# Reusable workflows see the top-level caller's event and workflow ref. A
# release dispatch uses main here; its release branch is only a source input.
case "${GITHUB_EVENT_NAME:-}:${GITHUB_WORKFLOW_REF:-}:${GITHUB_BASE_REF:-}" in
  "pull_request_target:$prefix/pr-test-ppu.yml@$base:main" | \
  "schedule:$prefix/nightly-test-ppu.yml@$base:" | \
  "workflow_dispatch:$prefix/nightly-test-ppu.yml@$base:" | \
  "workflow_dispatch:$prefix/pr-test-ppu.yml@$base:" | \
  "workflow_dispatch:$prefix/release-branch-cut.yml@$base:") exit 0 ;;
  *) refuse 'unexpected event, workflow or base ref' ;;
esac
