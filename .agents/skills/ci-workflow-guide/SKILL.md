---
name: ci-workflow-guide
description: SGLang CI orchestration (tiers, gating, partitioning, runners); use to edit or debug CI.
---

# SGLang CI Workflow Orchestration Guide

This skill covers the CI infrastructure: how tests are dispatched, gated, and aborted on failure across stages. For writing and registering a test, and which tier it belongs to, see [write-sglang-test](../write-sglang-test/SKILL.md); to run the tests a change touches on a PR, see [rerun-test](../rerun-test/SKILL.md).

The workflow files settle any disagreement with this guide. Counts that change with the test tree (shard counts, job counts, suite lists) are left out on purpose; read them from the files named below.

## When to use which section

- **Adding a runner to a tier, or moving a test's last registration off one**: [How To: Add a Runner to a Tier](#how-to-add-a-runner-to-a-tier).
- **A red or stuck CI run**: [How To: Debug CI Failures](#how-to-debug-ci-failures), then the layer it points to.
- **Editing a workflow file**: [Testing workflow changes](#testing-workflow-changes) first; a PR's own CI does not run its workflow edits.
- **Adding hardware or an opt-in label**: [Opt-in CI tiers](#opt-in-ci-tiers).

---

## Naming Conventions

- **Suite**: generated from a registration as `{stage}-test-{runner_config}` (`register_cuda_ci(stage="base-b", runner_config="1-gpu-small")` -> `base-b-test-1-gpu-small`), the name `run_suite.py --suite` takes. Every hardware follows one shape, `<tier>[-<stage>]-[<kind>-]test-<runner>[-<hardware>][-<variant>]`:
  - **Tier**: `base` or `extra` per commit, then `nightly`, `weekly`, or NPU's `full`. NVIDIA and AMD have both `base` and `extra`; NPU runs key-path tests with `run-ci` and adds longer tests with `run-ci-npu-extra`. The remaining hardware has only `extra`, which runs on a PR with its `run-ci-<hardware>-extra` label.
  - **Stage letter**: only where jobs run in stage order (NVIDIA, AMD, NPU); a suite one job runs as a single pool has none (`extra-test-cpu-intel`).
  - **Kind**: optional, what the suite holds (`kernel-unit`, `diffusion`, `diffusion-unit`, `disaggregation`). It comes before `test`, never after; on CUDA it is part of `stage` (`stage="base-b-diffusion"` -> `base-b-diffusion-test-1-gpu-large`).
  - **Hardware**: omitted for NVIDIA, otherwise a suffix after the runner (`base-b-test-1-gpu-small-amd-mi35x`, `extra-b-test-2-npu-a3`).
- **runner_config**: a runner-pool key (`1-gpu-small`, `4-gpu-h100`, `2-gpu-gb300`); `scripts/ci/runner_configs.yml` maps it to the physical runner label and install. Runner configs are independent of tiers: any tier can run any runner config. A stage's kind (`diffusion` in `base-b-diffusion`) can replace the install through `kind_installs`; `scripts/ci/runner_configs.py` resolves the pair.
- **Test group**: a directory under `test/registered/` (`hicache` -> `test/registered/hicache/`) or a named file set in `scripts/ci/rerun_test_groups.json`, as `/rerun-group` resolves it. A named group's entry ending in `/` takes every `test_*.py` below that directory; `scripts/ci/rerun_groups.py` resolves it.

---

## Tiers

| Tier (stages) | Workflow | When it runs |
|---------------|----------|--------------|
| base (`base-a`, `base-b`, `base-c`) | `pr-test.yml` | Every PR with `run-ci` whose head commit carries a run-ci approval (not needed if its author can approve); on main twice daily (cron) |
| extra (`extra-a`, `extra-b`) | `pr-test-extra.yml` | Scheduled on main via `pr-test.yml` (`call-pr-test-extra`) and available by manual dispatch. On PRs use `/rerun-test`. |
| nightly (`nightly`) | `nightly-test-nvidia.yml` | Every two days, 14:00 UTC |
| weekly (`weekly`) | `weekly-test-nvidia.yml`, `weekly-test-cpu.yml` | Sunday 00:00 UTC |

`pr-test-finish` (base) and `lint` are the required checks for merging. Which tier a test belongs to is in [write-sglang-test, Choosing a Tier](../write-sglang-test/SKILL.md#choosing-a-tier).

---

## Key Files

| File | Role |
|------|------|
| `.github/workflows/pr-test.yml` | Base tiers: stage jobs, wait jobs, `pr-test-finish` |
| `.github/workflows/pr-test-extra.yml` | NVIDIA Extra tier and its PR deprecation message |
| `.github/workflows/nightly-test-nvidia.yml`, `weekly-test-nvidia.yml` | Scheduled tiers: one matrix row per runner config |
| `.github/workflows/_pr-test-stage.yml`, `_pr-test-stage-cpu.yml` | Reusable stage: checkout, health check, install, `run_suite.py` per shard |
| `.github/workflows/_diffusion-pr-test-stage.yml` | Reusable diffusion lane, called by `pr-test-multimodal-gen.yml`: the same steps for one `base-b-diffusion*` stage and runner_config, one job per case partition |
| `.github/workflows/_pr-test-detect-changes.yml`, `_pr-test-check-changes.yml` | Path filters; partitions and the continue-on-error flag |
| `scripts/ci/utils/compute_partitions.py` | Shard count and `max_parallel` per suite |
| `scripts/ci/runner_configs.yml` | `runner_config` -> runner label; stage kind -> install |
| `test/run_suite.py` | Suite lists (`PER_COMMIT_SUITES`, `NIGHTLY_SUITES`, `OTHER_SUITES`); collects, filters, partitions, executes tests |
| `python/sglang/test/ci/ci_register.py` | Test registration (AST-parsed markers), LPT `auto_partition()` |
| `python/sglang/test/ci/ci_utils.py` | `run_unittest_files()`: execution, retry, continue-on-error |
| `.github/workflows/pr-gate.yml` | PR gating: draft check, `run-ci` label (with `approval-mode: commit`, also a run-ci approval of the head commit), per-user rate limiting |
| `.github/actions/check-pr-test-health/action.yml` | Cross-job fail-fast: queries the API for any failed job |
| `.github/actions/wait-for-jobs/action.yml` | Stage gating: polls the API until stage jobs complete |
| `.github/scripts/ci-labels.cjs` | Resolves the CI control labels into dispatch axes |
| `scripts/ci/opt_in_ci_tiers.json` | Opt-in CI selections: name -> workflow files and an optional label |
| `scripts/ci/utils/slash_command_handler.py` | Handles slash commands from PR comments |

---

## Architecture Overview

`pr-test.yml` on a PR:

1. **`detect-changes`** finds which packages changed ([Change detection](#change-detection)). **`call-gate`** runs `pr-gate.yml`, or is skipped when nothing relevant changed, which passes `pr-test-finish`. Only after the gate passes does **`check-changes`** check out the PR head and compute the partitions; kernel and rust-ext builds start after it.
2. **Base A** (pre-flight): `base-a-test` (`1-gpu-small`, one shard) and `base-a-test-cpu`.
3. **`wait-for-base-a`**, then **Base B**: the `base-b-test` matrix, one row per runner config.
4. **`wait-for-base-b`**, then **Base C**: the `base-c-test` matrix and `base-c-test-aarch64` (GB300 rows).
5. Kernel, JIT kernel, and multimodal-gen tests run as called workflows beside the stages.
6. **`pr-test-finish`** aggregates every job and fails on any failure or cancellation.

Each stage job is a matrix over `{ runner_config, run_timeout, timeout_per_file }` rows calling `_pr-test-stage.yml`, which runs `run_suite.py --suite {stage}-test-{runner_config}` once per shard. Extra, nightly, and weekly reuse the same reusable stage.

---

## Fail-Fast Layers

From fine to coarse:

| Layer | Mechanism | Effect | Off on scheduled runs? |
|-------|-----------|--------|------------------------|
| **1. Method -> file** | `-f` (failfast) on every test file `run_unittest_files()` runs | One test method fails -> the rest of the file stops | No |
| **2. File -> suite** | `run_suite.py` without `--continue-on-error` | One file fails -> the rest of the suite stops | Yes |
| **3. Job -> job** | `check-pr-test-health` action | Test/build step failure (or `Lint` failure) -> jobs that have not started fail fast before prefetch/install | Yes |
| **4. Stage -> stage** | `wait-for-base-*` + `needs` | Ordering barrier: Base A fails -> Base B/C skip entirely (never get a runner) | Yes (wait jobs skipped) |
| **5. Run -> cancel** | `cancel-watchdog` (`cancel-pr-test-watchdog.cjs`) + `cancel-pr-test-on-lint-fail.yml` | Test/build step failure (or `Lint` failure via `workflow_run`) -> cancels the PR run to evict queued GPU jobs; setup/infra failures do not abort sibling shards | Yes |

- **Layer 2**: `check-changes` sets `continue_on_error` (true for scheduled runs, `run_all_tests`, and `force_continue_on_error`), and `_pr-test-stage.yml` passes it as `--continue-on-error`.
- **Layer 3**: skipped when `SKIP_PR_TEST_HEALTH_CHECK` is set (scheduled, `run_all_tests`, `test_parallel_dispatch`). Shares `findRootCauseFailures()` with Layer 5: only steps named `Run test` / `Run test: <desc>` or `Build: <desc>` count as root-cause failures, so setup/infra timeouts and disconnected runners do not kill healthy sibling shards.
- **Layer 4**: `wait-for-base-*` jobs run only on `pull_request_target` events without `test_parallel_dispatch`. They only enforce stage ordering (`actions: read`) and ignore non-blocking jobs via `isNonBlockingJob()` from `.github/scripts/check-pr-test-health.cjs`.
- **Layer 5**: `cancel-watchdog` is a single trusted base-branch job (`actions: write`, omitted from `pr-test-finish.needs`) that polls the current run with ETag 304 and cancels on test/build root causes; cross-workflow `Lint` cancellation is owned by `.github/workflows/cancel-pr-test-on-lint-fail.yml`.

The control labels `bypass-fail-fast`, `parallel-stages`, `max-concurrency`, and `highest-priority` (all three) relax these limits for one PR; `.github/scripts/ci-labels.cjs` resolves them, and the [contribution guide](https://docs.sglang.io/docs/developer_guide/contribution_guide#ci-control-labels) describes each.

### Stage gating (`wait-for-jobs` action)

`wait-for-base-a` and `wait-for-base-b` are `ubuntu-latest` jobs that poll `listJobsForWorkflowRun`:

1. They match jobs by name prefix (matrix shards are named like `base-b-test-1-gpu-small (3)`), so the stage jobs' `name:` is load-bearing.
2. Any matched job with `conclusion === 'failure'` fails the wait immediately.
3. All matched jobs completed and the count equal to `expected_count` -> success.
4. Otherwise they sleep and retry, up to `max-wait-minutes` (240 for base-a, 350 for base-b). Keep budgets under the 6h cap on GitHub-hosted runners: a wait killed by the cap ends `cancelled`, not `timeout`. The base-b wait sets `fail-on-timeout: 'false'`, so a timeout lets base-c start; `pr-test-finish` still fails the run on any base-b failure.

Each spec entry reads its `expected_count` from `check-changes.outputs.partitions['<suite>'].size`, so shard counts never need a hand edit, but each base-a or base-b runner row needs its own `{"prefix": ..., "expected_count": ...}` entry.

### Cross-job fail-fast (`check-pr-test-health` action)

A composite action run after checkout in the reusable stage workflows and in the kernel and multimodal-gen workflows. It lists every job in the run (not only the current stage), keeps the root-cause failures (failed jobs whose failing step is not the health check itself), and if any exist calls `core.setFailed()` with their names, so later steps skip:

```
Fail-fast: skipping -- root cause job(s): base-b-test-1-gpu-small (0), base-b-test-1-gpu-small (1)
```

### Retry

- **Test method**: `CustomTestCase` retries a failed method once in CI (`SGLANG_TEST_MAX_RETRY` overrides the count).
- **Test file**: `run_suite.py --enable-retry` (off by default, up to `--max-attempts`, default 2) reruns a failed file unless its output matches `NON_RETRIABLE_PATTERNS` (import, syntax, type errors, OOM, segfault, ...); it retries `RETRIABLE_PATTERNS` (accuracy and performance assertions), `INFRA_RETRIABLE_PATTERNS`, and an unknown `AssertionError`. The lists are in `ci_utils.py`. The NVIDIA stage workflows do not pass the flag, so NVIDIA files are not rerun; the AMD and XPU workflows do (NPU passes it with `--max-attempts 1`, which captures output without rerunning).

---

## Execution Modes

| Aspect | PR (`pull_request_target`) | Scheduled (cron, twice daily) | Manual dispatch (`workflow_dispatch`) |
|--------|---------------------|-------------------------------|--------------------------------------|
| **Stage ordering** | Sequential: A -> B -> C via `wait-for-base-*` | Parallel | Parallel (the wait jobs run only on PRs) |
| **continue-on-error** | No | Yes | With `force_continue_on_error` or `run_all_tests` |
| **Shards at once** | `max_parallel` (about a third of the shards); all with `max-concurrency` | All | All with `run_all_tests`; otherwise as on a PR |
| **PR gate** | Yes (draft, run-ci approval of the head commit, rate limit) | Skipped | Skipped with `test_parallel_dispatch` |
| **Extra tier** | The deprecated opt-in fails at the gate. Use `/rerun-test` | Called from the same run | Called with `run_all_tests` or `test_parallel_dispatch` |

A single test, class, or method on a PR runs through `/rerun-test`, not a stage dispatch.

### Testing workflow changes

`pr-test.yml` and `pr-test-extra.yml` run on `pull_request_target` (any PR, whatever its base), so a PR's CI runs this workflow, and every `_pr-test-*.yml` it calls, from the default branch, never from the PR or its base. A stacked PR, one into another PR's branch, therefore runs the same workflow as a PR into `main`. Scripts, tests, and local composite actions (`.github/actions/*`) come from the PR checkout and are tested as usual; a PR's edits to them change its own runs. To test workflow edits:

- **Branch in `sgl-project/sglang`:** `gh workflow run pr-test.yml --ref <branch>` (add `-f run_all_tests=true` or other inputs as needed). A dispatch runs the branch's workflow files and needs write access. It does not report the PR's required check, so the PR still needs a normal run before merge; link the dispatch run in the PR description.
- **Fork PR:** a maintainer reviews the workflow change, pushes the branch to `sgl-project/sglang`, and dispatches it there.

The run-ci approval is per commit; see `.github/FOLDER_README.md` for who approves and how.

---

## Test Partitioning

`scripts/ci/utils/compute_partitions.py` runs in `check-changes` and emits, per dispatched suite, `{size, arr, max_parallel}`:

- **Per-file time**: the live estimate from the `sglang-ci-stats` model (`model.json`), falling back to the file's `est_time`.
- **Shard count**: enough shards that each fits `0.75 * run_timeout` of its stage row (0.75 is the inverse of LPT's 4/3 worst case). Lowering a row's `run_timeout` buys more shards, not shorter ones. `base-a-test-1-gpu-small` is pinned to one shard.
- **`max_parallel`**: `size // 3` (at least 1) for GPU suites; all shards for CPU suites, scheduled runs, and `max-concurrency`.

Within a suite, `ci_register.py:auto_partition()` assigns files to shards with the LPT heuristic: sort by time descending (filename as tie-breaker), then give each file to the shard with the least total time.

The `Compute partitions` step summary lists every suite's size and `max_parallel` for that run. CUDA diffusion lanes (suites `base-b-diffusion*-test-*`) also run `test/run_suite.py`, but partition the 1-gpu and 2-gpu lanes by case with `scripts/ci/utils/diffusion/compute_diffusion_partitions.py`; AMD diffusion jobs call `python/sglang/multimodal_gen/test/run_suite.py`.

### Change detection

On `pull_request_target`, `_pr-test-detect-changes.yml` runs `dorny/paths-filter` on the PR's file list from the API (no checkout); `schedule` and `run_all_tests` force every output true. `main_package` gates the base stages; `sgl_kernel` builds the PR-local kernel wheel, runs the kernel suites, and switches B200 jobs to the kernel-build runner labels; `jit_kernel` and `multimodal_gen` gate their workflows. The full output list is in `_pr-test-check-changes.yml`.

`vlm` gates the VLM lane. VLM-only code is `srt/multimodal` that `text_path_multimodal` does not list, plus `test/registered/{vlm,unit/multimodal,e2e/multimodal}/`. It sits outside `main_package`, so a PR that touches only that code runs the CPU stage and the `vlm-test` jobs, not the base stages. A lane is a `_pr-test-stage.yml` job with `test_group` and `suites` (`vlm-test-1-gpu-small` draws on `base-b-test-1-gpu-small,extra-a-test-1-gpu-small`). It runs that group's files from those suites, and `compute_partitions.py` drops the `base-*` suites when `main_package` already runs them. `test_vlm_import_boundary.py` fails when a text-path module imports VLM-only code, or when a test in those directories has no lane. To run the whole Extra tier on a VLM-only PR, a maintainer dispatches `PR Test Extra` on the PR's branch with `run_all_tests=true`, which forces `main_package` (dispatch takes only branches in `sgl-project/sglang`). Media code that srt and diffusion share lives in `python/sglang/media_input/` and `python/sglang/kernels/ops/mm/`; `shared_media` lists those plus the srt modules not moved there yet, and the `multimodal_gen` filters include it. The text path imports all of it, so a change there also runs the base stages. `test_shared_media_imports.py` fails when multimodal_gen reaches media code outside `shared_media`, when `shared_media` lists an srt module it no longer reaches, or when `media_input` imports `srt/multimodal` or `multimodal_gen`.

`cookbook_commands` gates the `cli-test-cpu` lane, a `_pr-test-stage-cpu.yml` job. `python/sglang/cli/_commands/` is generated from the Cookbook and read only by the `cli` group's CPU tests, so a PR that changes nothing else runs that group's files of `base-a-test-cpu`, not the whole suite. With `main_package`, `base-a-test-cpu` runs them and the lane has no partition.

### Concurrency

`pr-test.yml` groups runs by `pr-test-{event_name}-{PR number or ref name}-{git_ref or 'all'}`: `event_name` keeps scheduled runs apart from fork PRs whose branch is named `main`, and a PR keys on its number, since `head_ref` has no owner and two forks with one branch name would cancel each other. `cancel-in-progress` is true except for `workflow_call`, so a new push cancels the old PR run.

---

## How To: Add a Runner to a Tier

A test on a runner its tier already runs needs no workflow edit: `stage=` and `runner_config=` on the registration are enough. When the tier lacks that runner, add one row; never move the test to another runner to fit a tier.

1. Add `{ runner_config: <key>, run_timeout: ..., ... }` to the tier's matrix: the stage job in `pr-test.yml` (`base-a-test`, `base-b-test`, `base-c-test`, or `base-c-test-aarch64` for aarch64 runners), the `extra-test` matrix in `pr-test-extra.yml` (with its `stage` and, for GB300, `arch: aarch64`), or the matrix in `nightly-test-nvidia.yml` / `weekly-test-nvidia.yml`.
2. Add the suite name `{stage}-test-{runner_config}` to its list in `test/run_suite.py`: `PER_COMMIT_SUITES` for base and extra, `NIGHTLY_SUITES` for nightly, `OTHER_SUITES` for weekly. `validate_all_suites` rejects a registration whose suite is in none of them.
3. For a base-a or base-b row, add its prefix to the `wait-for-base-*` spec.
4. A new runner config (a new machine type) also needs its entry in `scripts/ci/runner_configs.yml`.

A suite left with no tests makes its stage row fail (the partition lookup returns null): remove the row when moving the last test off a runner.

---

## How To: Debug CI Failures

| Symptom | Likely cause | What to check |
|---------|-------------|---------------|
| Stage B/C jobs red with "Fail-fast: skipping" | An earlier job failed and `check-pr-test-health` triggered | The root-cause job named in the annotation |
| `wait-for-base-b` waits until timeout | A stage job was renamed or a row lacks its spec entry | Job `name:` prefixes against the wait spec |
| `pr-test-finish` fails but all jobs green | A job was `cancelled` (counts as failure in finish) | Concurrency cancellation, or a `wait-for-base-*` job hit the 6h hosted-runner cap |
| Stage row fails before running tests | Its suite has no tests, so the partition is null | Registrations for `{stage}-test-{runner_config}` |
| Tests pass locally but fail in CI | Shard assignment, runner GPU type, or a timeout from the estimate | Which shard the file landed in, the runner label, the file's live estimate |
| A flaky method passed on a second try | `CustomTestCase` method retry | The method's two runs in the job log |
| A file was retried, or was not (non-NVIDIA) | `--enable-retry` classification | `[CI Retry]` lines in the log; `NON_RETRIABLE_PATTERNS` in `ci_utils.py` |

---

## Slash Commands

Handled by `scripts/ci/utils/slash_command_handler.py` via `.github/workflows/slash-command-handler.yml`. The commands, their permissions, and their limits are in the [contribution guide](https://docs.sglang.io/docs/developer_guide/contribution_guide#how-to-trigger-ci-tests). Tests in the extra, nightly, and weekly tiers do not run on a normal PR; to cover what a change touches, run them with `/rerun-test` ([rerun-test](../rerun-test/SKILL.md)).

### Opt-in CI tiers

The `nv-extra` entry stays registered so existing commands still reach the live PR gate. Once a PR meets the usual label and approval requirements, `run-ci-nv-extra` makes the gate fail with `/rerun-test` guidance before checkout. Removing the label and rerunning the workflow restores the normal skip. Scheduled and manual runs still execute Extra.

An opt-in tier is a set of workflows a PR enters by carrying `run-ci-<tier>` on top of `run-ci`. NVIDIA and AMD have a Base selection (`nv`, `amd`, no label) and an Extra tier (`nv-extra` selects `pr-test-extra.yml`, `amd-extra` selects `pr-test-amd-extra.yml`). Every other hardware has only an Extra tier, `<hw>-extra` selecting `pr-test-<hw>.yml` (`xeon`, `npu`, `xpu`, `musa`, `arm64`, `mlx`, `mlu`, `ppu`). Each tier is one entry in `scripts/ci/opt_in_ci_tiers.json`; the slash handler reads it for the hardware arguments of `/run-ci`, `/run-extra-ci`, `/run-full-ci` and `/tag-and-rerun-ci`, so adding a tier needs no handler change. A tier's workflows follow one convention, enforced by `scripts/lint/check_opt_in_ci_tiers.py` (pre-commit):

1. **Gate through `pr-gate.yml` with `require-label: run-ci-<tier>`, and skip every job that needs the gate, finish jobs included, when `needs.<gate>.outputs.opted-in == 'false'`.** The gate live-fetches labels: a missing opt-in passes it with `opted-in=false`, so the run is green with its tests skipped, and a rerun after labeling runs them (`/run-extra-ci <hw>` reruns green runs). Keep this decision out of event-payload expressions, which do not refresh on rerun. A draft PR, a missing `run-ci`, or (with `approval-mode: commit`) an unapproved head commit skips the same way, so a skipped run shows no passing check; only `pr-test-finish`, the required check, runs and fails then.
2. **No `labeled` trigger.** GitHub's rerun API reuses the original event payload, so a run started by an unrelated label event and skipped by an `if` on that payload stays skipped on rerun, and a label event joins the run's concurrency group and cancels the run in progress. Adding a label after a push takes a rerun instead (`/run-extra-ci <hw>`); for `run-ci` on `pr-test.yml` and `pr-test-extra.yml`, the approving slash command does that rerun.
3. **Every directly selectable workflow that accepts the label is listed in the tier**, so `/run-extra-ci <hw>` reruns all of them. Reusable jobs chained from a listed workflow stay part of that run.

The tier name `extra` is reserved: a tier name is also a slash-command hardware argument, and the bare `extra` argument is rejected as the retired shared tier.
