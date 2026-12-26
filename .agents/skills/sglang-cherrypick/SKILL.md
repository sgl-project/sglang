---
name: sglang-cherrypick
description: Trigger and monitor bot-cherry-pick workflows for merged PRs onto a release branch.
disable-model-invocation: true
---

# SGLang Cherry-Pick

Trigger `.github/workflows/bot-cherry-pick.yml` on `sgl-project/sglang` for one
or more merged PRs onto a release branch, after running a side-effect-free local
pre-flight check, then monitor each run and report per-PR outcomes.

## Invocation & Arguments

`/sglang-cherrypick <target_branch> <pr1> [pr2 pr3 ...]` (comma-separated PRs
are also accepted, e.g. `/sglang-cherrypick release/v0.5.7 25956,25958,25987`).

- **`target_branch`** (required): release branch matching `release/vX.Y` or
  `release/vX.Y.Z` that already exists on `sgl-project/sglang`.
- **`pr_numbers`** (required): positive integers of **MERGED** PRs with a
  recorded merge commit.

Prerequisite: `gh auth status` passes with `actions:write` on
`sgl-project/sglang`, and a git remote points to `sgl-project/sglang` (the
workflow has `if: github.repository == 'sgl-project/sglang'`, so forks are a
no-op).

## Workflow

Use [scripts/cherrypick.sh](scripts/cherrypick.sh) in two gated phases:

### 1. Validate & Pre-Flight (side-effect-free)

```bash
.agents/skills/sglang-cherrypick/scripts/cherrypick.sh \
  preflight <target_branch> <pr1> [pr2 ...]
```

This validates `target_branch` and every PR's `MERGED` state, fetches the target
branch and merge SHAs from the upstream remote, cross-references existing
`cherry-pick` PRs on `<target_branch>` by title suffix `(#<PR>)`, and runs
`git merge-tree --write-tree --merge-base="${SHA}^" "$TARGET_REF" "$SHA"`
without touching the working tree or local refs.

Gate before dispatching:
- **Validation error** (branch missing, PR not `MERGED`): report and **stop**;
  do not trigger partial batches.
- **`CONFLICT`** from `git merge-tree`: remove that PR from the batch and let
  the user resolve manually.
- **Prior `MERGED` cherry-pick PR**: skip (already landed).
- **Prior `OPEN` cherry-pick PR** (no merged): warn with the open PR URL and
  default to **skip** unless the user explicitly asks to re-dispatch.
- **Clean merge with `0` files changed** (and no prior cherry-pick PR): commit
  is already on the branch (e.g. direct merge); surface and skip.
- Only **clean**, non-empty PRs with no merged/open prior cherry-pick proceed to
  Step 2 (only `CLOSED` prior attempts are safe to re-dispatch).

### 2. Dispatch, Watch & Summarize

```bash
.agents/skills/sglang-cherrypick/scripts/cherrypick.sh \
  dispatch <target_branch> <clean_pr1> [clean_pr2 ...]
```

This dispatches `bot-cherry-pick.yml` per PR, captures each run ID (from
`gh workflow run` stdout URL, falling back to polling `gh run list`), watches
runs sequentially via `gh run watch --interval 15`, and prints the markdown
summary table (`PR | Status | Cherry-pick PR | Run | Notes`) with totals.

For any failure, surface the manual fallback:
`git checkout <target_branch> && git cherry-pick <SHA>`, resolve conflicts,
push a branch, and open the PR manually.

## Common Failure Modes & Notes

| Symptom | Cause / Action |
| --- | --- |
| `PR #X is not MERGED` | Wait for merge; `--commit-sha` is not supported here |
| `Target branch '...' not found` | Typo or branch not cut yet on `sgl-project/sglang` |
| `No git remote points to sgl-project/sglang` | Add upstream remote: `git remote add upstream https://github.com/sgl-project/sglang.git` |
| `git merge-tree` unknown option | Requires git >= 2.38 |
| `403` on `gh workflow run` | Token lacks `actions:write` on `sgl-project/sglang` |
| `unknown` run after dispatch | Poll manually: `gh run list --workflow=bot-cherry-pick.yml --event workflow_dispatch -L 20` |

- Never modify `.github/workflows/bot-cherry-pick.yml`; only dispatch it.
- Concurrency is serialized per `target_branch` (`cancel-in-progress: false`):
  20 PRs onto one release branch take ~20x one run's duration (batches across
  different target branches run concurrently).
