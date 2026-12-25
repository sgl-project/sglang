---
title: "Contribution Guide"
mode: wide
metatags:
    description: "SGLang contribution guide: source install, pre-commit, unit tests, CI triggers, code style, sgl-kernel updates."
---
Welcome to **SGLang**! We appreciate your interest in contributing. This guide provides a concise overview of how to set up your environment, run tests, build documentation, and open a Pull Request (PR). Whether you’re fixing a small bug or developing a major feature, we encourage following these steps for a smooth contribution process.

## Install SGLang from Source

### Fork and clone the repository

**Note**: New contributors do **not** have the write permission to push to the official SGLang repo. Please fork the repository under your GitHub account, then clone your fork locally.

```bash
git clone https://github.com/<your_user_name>/sglang.git
```

### Build from source

Refer to [Install SGLang from Source](../get-started/install#method-2-from-source).

## Format code with pre-commit

We use [pre-commit](https://pre-commit.com/) to maintain consistent code style checks. Before pushing your changes, please run:

```bash
pip3 install pre-commit
pre-commit install
pre-commit run --all-files
```

- **`pre-commit run --all-files`** manually runs all configured checks, applying fixes if possible. If it fails the first time, re-run it to ensure lint errors are fully resolved. Make sure your code passes all checks **before** creating a Pull Request.
- **Do not commit** directly to the `main` branch. Always create a new branch (e.g., `feature/my-new-feature`), push your changes, and open a PR from that branch.
- Documentation links and anchors are checked with Mintlify in CI. To run the same version locally, install it with `npm install -g mint@4.2.559`, then run `cd docs && mint broken-links --check-anchors --check-redirects`.
- The manual `lychee` pre-commit hook checks links in the repository-level `README.md`: `pre-commit run --hook-stage manual lychee --all-files`.

## Run and add unit tests

If you add a feature or fix a bug, add focused regression coverage when the test protects a concrete behavior, invariant, or bookkeeping contract.

### Unit tests (no server required)

Unit tests live under [`test/registered/unit/`](https://github.com/sgl-project/sglang/tree/main/test/registered/unit), organized to mirror the `python/sglang/srt/` source tree. These tests validate component logic **without** launching a server or loading real model weights.
SGLang supports both Python's built-in [unittest](https://docs.python.org/3/library/unittest.html) framework and [pytest](https://docs.pytest.org/). Registered CI tests must use `CustomTestCase` instead of raw `unittest.TestCase`, register themselves with `register_*_ci(...)`, and include a standard `__main__` entry point. CI discovers registrations with `test/run_suite.py` and executes each selected test file directly with fail-fast enabled.

**When to add a unit test:** If you modify a file under `python/sglang/srt/`, check whether a corresponding test exists in `test/registered/unit/` and add coverage for your changes. For example:

```text
srt/mem_cache/radix_cache.py   →  unit/mem_cache/test_radix_cache_unit.py
srt/sampling/sampling_params.py →  unit/sampling/test_sampling_params.py
```

**Run tests locally:**

```bash
# Closest to how CI executes an individual registered test file
python3 test/registered/unit/mem_cache/test_radix_cache_unit.py

# Run a registered CI suite
python3 test/run_suite.py --hw cpu --suite base-a-test-cpu

# Pytest remains useful for local directory-level discovery
pytest test/registered/unit/mem_cache/ -v
```

**Run with coverage:**

```bash Command
pytest test/registered/unit/ --cov --cov-config=.coveragerc -v
```

For conventions on CI registration, test structure, and examples, see [`test/registered/unit/README.md`](https://github.com/sgl-project/sglang/tree/main/test/registered/unit/README.md).

### E2E tests (server required)

For tests that require launching a server, refer to [`test/registered/README.md`](https://github.com/sgl-project/sglang/tree/main/test/registered/README.md) for guidance on where to place your test.

For detailed instructions on running tests and integrating them into CI, refer to [test/README.md](https://github.com/sgl-project/sglang/tree/main/test/README.md).

## Write documentation

Documentation is a good way for new contributors to learn the SGLang codebase. See [docs/README.md](https://github.com/sgl-project/sglang/tree/main/docs/README.md) for the current Mintlify setup and validation commands.

## Test the accuracy
If your code changes model output, run an accuracy evaluation appropriate for the affected model and feature. For example, after launching a server, run the unified GSM8K evaluator:

```bash
# Launch a server
sglang serve --model-path Qwen/Qwen3-8B

# Evaluate
sgl-eval run gsm8k \
  --base-url http://127.0.0.1:30000/v1 \
  --num-examples 200
```

Please note that the above script is primarily a sanity check, not a rigorous accuracy or speed test.
This test can have significant variance (1%–5%) in accuracy due to batching and the non-deterministic nature of the inference engine.
Also, do not rely on the "Latency/Output throughput" from this script, as it is not a proper speed test.

GSM8K is too easy for many state-of-the-art models, so use a more challenging or feature-specific evaluation when appropriate. See [Evaluating New Models with SGLang](/docs/developer_guide/evaluating_new_models) for current MMLU, GSM8K, HellaSwag, GPQA, HumanEval, and MMMU commands. Additional examples are available in [test/manual/eval](https://github.com/sgl-project/sglang/tree/main/test/manual/eval).

## Benchmark the speed
Refer to [Benchmark and Profiling](./benchmark_and_profiling).

## Pull request titles

Use the repository-wide format checked by CI:

```text
[Type] scope: title
[Type] [Hardware] scope: title
```

- **Type**: `Feat`, `Fix`, `Refactor`, `Perf`, `Doc`, `Test`, `CI`, `Chore`, or `Misc`.
- **Scope**: A required module or model name. Use `/` for submodules, such as `diffusion/scheduler`; there is no fixed scope list or letter-case requirement.
- **Hardware**: Optional, for hardware-specific changes only. Use a single uppercase tag, such as `AMD` or `NVIDIA`, except for the canonical spellings `Intel`, `Apple`, `Huawei`, and `Ascend`.
- **Title**: A short, clear description in the imperative mood. Use one space between fields and after the colon, with no leading or trailing whitespace.
- **Reverts**: Keep GitHub's default title, `Revert "original title"`.

For example:

```text
[Fix] attention: Fix KV cache indexing
[Perf] diffusion/scheduler: Reduce scheduling overhead
[Perf] [AMD] diffusion/attention: Optimize decode performance
```

For reverts, keep GitHub's default `Revert "original title"` format. The PR-title check validates PR titles, not individual development commit messages.

## Requesting a review for merge
You can follow the pull request merge process described in [MAINTAINER.md](https://github.com/sgl-project/sglang/blob/main/.github/MAINTAINER.md).
You will need to work with the Merge Oncall, Codeowner, and other reviewers to get their approvals.
Then your PR can be merged.

## How to Trigger CI Tests

### CI Infrastructure Usage Guidelines

You are responsible for any code or content you upload. You confirm that you have the right to share any code or content you submit and that it does not include confidential, sensitive, personal, or illegal information. Your code will run automatically without review in environments that are not fully secure. This service does not guarantee that your code is safe or error-free. If you discover a security issue, you must report it promptly.

### Triggering tests

We have a lot of open PRs but limited CI machines, so only top and trusted contributors have permission to trigger CI tests.
Users with write access to the repository have every CI permission. Other users with permission are listed in the [CI_PERMISSIONS.json](https://github.com/sgl-project/sglang/blob/main/.github/CI_PERMISSIONS.json); maintainers prune entries whose user has had no commit on `main` for 90 days.

**PR authors** can use `/rerun-failed-ci` on their own PRs even if they are not listed in `CI_PERMISSIONS.json`. Selective reruns have additional rules because they execute PR code on self-hosted runners; see the permission table below.

For CI to run on a pull request, it must have the "run-ci" label and not be a draft. Otherwise every CI workflow skips its tests, and only `pr-test-finish` fails, so the PR cannot merge.

The `run-ci-nv-extra` label is deprecated. Once a PR meets the usual CI requirements, requesting NVIDIA Extra fails the gate immediately, before any builds or tests start. Comment `/rerun-test <test-file>` to run specific tests or `/rerun-test --changed` to run the test files you added or modified. These results appear separately. To clear the Extra failure, remove `run-ci-nv-extra` and rerun the workflow. Scheduled and manual Extra runs are unchanged.

PR Test Base, Extra, sgl-router, MLU, XPU, and Xeon (`pr-test.yml`, `pr-test-extra.yml`, `pr-test-sgl-router.yml`, `pr-test-mlu.yml`, `pr-test-xpu.yml`, `pr-test-xeon.yml`) need more unless the PR's author can approve: an approval of the PR's head commit, with "run-ci" still on the PR. Only `/approve-ci` or a command that adds "run-ci" approves (`/tag-and-rerun-ci`, `/run-ci`, `/run-extra-ci`, or `/run-full-ci`); it approves the commit the PR has at that moment, and only that commit, then reruns those workflows on it. Adding "run-ci" in the UI approves nothing. Every push needs a new approval: `/approve-ci` approves the new commit of a PR that already has "run-ci". A command approves only a commit pushed before the comment was posted, so if the PR changed after the comment, post the command again; an edited comment approves nothing. A PR that changes nothing these workflows test (a README edit, for example) passes `pr-test-finish` without an approval.

Approvers are users with write access to the repository, and users with `can_tag_run_ci_label` in `CI_PERMISSIONS.json`. If you are not a maintainer, ask a Merge Oncall to approve.

Authorized users can add the label or rerun failed tests by commenting on the PR with one of these commands:

- `/tag-and-rerun-ci [<hardware> ...]`: Adds the "run-ci" label, plus the opt-in label of each named hardware (see the hardware arguments below), and approves the current commit, then does what `/rerun-failed-ci` does, which includes rerunning the runs whose tests were skipped for a label or an approval it just added. For example, `/tag-and-rerun-ci xeon npu` adds "run-ci", "run-ci-xeon-extra", and "run-ci-npu-extra".
- `/approve-ci`: Approves the current commit, adds no label, and reruns the runs of the workflows above whose tests were skipped before the approval. Use it after a push to a PR that already has "run-ci"; on a PR without it, it approves nothing and points to `/tag-and-rerun-ci`. It records nothing on a PR whose author can approve. Arguments are ignored.
- `/rerun-failed-ci`: Reruns workflows from the latest commit with conclusion **failed, skipped, cancelled, or timed out**. Runs whose tests were skipped because the PR was a draft or lacked a label are rerun in full once the PR is ready and has the label. It never approves a commit, so a PR Test Base or Extra run skipped for an unapproved commit stays skipped.
- `/run-ci [<hardware> ...]`: With no argument, an alias of `/tag-and-rerun-ci`. With hardware arguments, adds the labels, approves the current commit, and reruns each named hardware's Base workflows for NVIDIA and AMD, or the only opt-in workflow for any other hardware, including runs that already succeeded. For example, `/run-ci nv xeon`.
- `/run-extra-ci <hardware> [...]`: Adds the labels and reruns each named hardware's opt-in workflow, including successful runs. For example, `/run-extra-ci amd xeon`. Requesting `nv` triggers the NVIDIA Extra deprecation error.
- `/run-full-ci <hardware> [...]`: Requests Base and Extra together for each named hardware. For NVIDIA, use `/run-ci nv` for Base and `/rerun-test` for individual Extra tests. For hardware without a Base tier, this works like `/run-extra-ci`.
- `/rerun-test <test-spec> [<test-spec> ...]`: Reruns one or more specific tests directly. A spec may select a file, class, or method using `<file>::<TestClass>[.<test_method>]`. Multiple specs and file globs are supported. `--changed` (short form `-c`) adds every test file the PR itself adds or modifies (under `test/registered/` or the multimodal test directory), so a PR that touches several tests can rerun them all without listing them. Examples: `/rerun-test test_srt_endpoint.py`, `/rerun-test registered/core/test_srt_endpoint.py::TestSRTEndpoint.test_simple_decode`, `/rerun-test test_a.py test_b.py`, `/rerun-test test_*backend*.py`, `/rerun-test --changed`, or `/rerun-test -c`. NPU tests run as whole files on their registered suite's Ascend runner; only a3 suites run through the NPU PR stage workflow are supported. A file registered in a nightly and a non-nightly suite on the same runner runs once, in the non-nightly one. AMD tests run on the runner of their suite's job in the AMD PR workflows; AMD nightly suites and the disaggregation suite are not supported. Without `--hw`, a file runs on the first of CUDA/CPU, NPU, and AMD that it registers. `--hw` picks the backends: `cuda`, `npu`, `amd`, a list such as `--hw cuda,npu` (a listed backend the file does not register is noted as skipped), or `all` (every backend the file registers), for example `/rerun-test --hw npu test_foo.py`.
- `/rerun-group <group> [<group> ...]`: Expands one or more registered test groups (for example, `/rerun-group rust-server`) and dispatches their tests through the same selective-rerun workflow. It takes `--hw` as `/rerun-test` does, for example `/rerun-group --hw npu <group>`. Groups are defined in [`scripts/ci/rerun_test_groups.json`](https://github.com/sgl-project/sglang/blob/main/scripts/ci/rerun_test_groups.json).
- `/run-cpu-ci`: Runs only the CPU unit suite (`base-a-test-cpu`) against the PR head, partitioned the same way as in PR CI, without the `run-ci` label or any GPU stage. Its reply comment updates to a pass (<span className="sg-st sg-st-ok" role="img" aria-label="Pass" title="Pass" />) or fail (<span className="sg-st sg-st-no" role="img" aria-label="Fail" title="Fail" />) status when the run finishes, matching `/rerun-test`. For a small PR, `/run-cpu-ci` plus `/rerun-group <module>` covers the unit tests and the affected module's tests.

Hardware arguments are `nv`, `amd`, `xeon`, `npu`, `xpu`, `musa`, `arm64`, `mlx`, `mlu`, and `ppu`; a registered tier name such as `amd-extra` is accepted as well. Every command takes several of them. NVIDIA and AMD have a Base tier, which runs on every PR with "run-ci" (for NVIDIA, and an approved head commit), and AMD Extra also needs "run-ci-amd-extra". Every other hardware has only an Extra tier: its workflow runs on a PR only with "run-ci" and `run-ci-<hardware>-extra`, and needs no label on `main` pushes or schedules (MLU runs only on PRs and manual dispatch). Tiers are listed in [`scripts/ci/opt_in_ci_tiers.json`](https://github.com/sgl-project/sglang/blob/main/scripts/ci/opt_in_ci_tiers.json).

An opt-in workflow on a PR without its label passes with its tests skipped, so it shows green rather than failed. Adding a label in the UI does not start a run. Marking a draft ready starts PR Test Base and Extra. Otherwise push a commit, use `/rerun-failed-ci` or `/tag-and-rerun-ci` (both rerun the runs whose tests were skipped and can now run), rerun with `/run-ci <hardware>`, or use the "Re-run all jobs" button. "Re-run failed jobs" does not rerun skipped tests.

Unknown hardware arguments are rejected before any label is added or workflow rerun, and `/run-extra-ci` and `/run-full-ci` need at least one. The shared `extra` tier and "run-ci-extra" label are retired, and the bare `extra` argument is rejected with migration guidance.

The "amd" label classifies PRs touching paths containing `amd` or `rocm`. It does not opt into AMD Extra or disable NVIDIA CI; "run-ci-amd-extra" is the separate execution opt-in. Commands preserve existing labels and do not cancel queued or running workflows.

Reruns keep the original workflow revision, so a run created before a workflow change keeps its old gate; push to create fresh runs (PR Test Base and Extra then need a new approval). PR Test Base and Extra run on `pull_request_target`, for PRs into any base, a stacked PR's branch included: their workflow files always come from the default branch, so a PR's edits to them do not affect its own runs. To test a workflow change, a maintainer dispatches it from a branch of `sgl-project/sglang` (`gh workflow run pr-test.yml --ref <branch>`); see the [CI workflow guide](https://github.com/sgl-project/sglang/blob/main/.agents/skills/ci-workflow-guide/SKILL.md).

The rerun commands have the following permission rules:

| Command | PR author | Other users | Additional rule for fork PRs |
| --- | --- | --- | --- |
| `/rerun-failed-ci` | Always allowed on their own PR | Must have `can_rerun_failed_ci` in `CI_PERMISSIONS.json` | None |
| `/tag-and-rerun-ci`, no-argument `/run-ci` | May retry their own PR; adding labels and approving still require an approver (see above) | Labeling and approving require an approver; retrying requires `can_rerun_failed_ci` | None |
| `/approve-ci` | No special allowance; must be an approver (see above) | Must be an approver (see above) | None |
| `/run-ci <hardware...>`, `/run-extra-ci <hardware...>`, `/run-full-ci <hardware...>` | Not auto-allowed -- these apply labels, which the PR-author allowance does not cover | Must have `can_rerun_failed_ci` in `CI_PERMISSIONS.json`, and be an approver (see above) | None |
| `/rerun-test`, `/rerun-group`, `/run-cpu-ci` | No special allowance; judged as any other commenter | Must have `cooldown_interval_minutes: 0` in `CI_PERMISSIONS.json`, or `write`/`admin` repository permission | None -- the same rule applies wherever the PR comes from |

<Warning>
Selective reruns do not build or install a PR-local `sglang-kernel` wheel. If a PR changes `python/sglang/kernels/aot/` or code that depends on that AOT change, use the normal/full PR CI workflow. A `/rerun-test` or `/rerun-group` result may use the pinned released kernel and does not validate the combined change.
</Warning>

If you have permission, the [Slash Command Handler](https://github.com/sgl-project/sglang/actions/workflows/slash-command-handler.yml) will run your command and react with a 👍 to your comment. It may take up to a few minutes for the reaction to appear. Here’s a usage [example](https://github.com/sgl-project/sglang/pull/14253#issuecomment-3599509302).

If a command isn't recognized, the handler reacts 😕 instead, and replies with the closest matching command when there is one. A comment with no reaction at all means the handler never saw it — check the command is spelled as listed above.

To avoid spamming a PR with too many `/rerun-failed-ci` comments, you can also trigger the command by editing an existing comment and adding any suffix (e.g., `/rerun-failed-ci try again`).

If you don’t have permission and you’re not the PR author, please ask maintainers to trigger CI for you.

### CI control labels

Four labels change how a PR's CI runs. Label before you trigger:
`max-concurrency` fixes the shard fan-out when the run is created.

| Label | Effect |
| --- | --- |
| `bypass-fail-fast` | A job failing no longer aborts its siblings; the run continues instead of stopping at the first root-cause failure. A failing `lint` still stops everything. |
| `parallel-stages` | Stages stop waiting on each other. `base-a`, `base-b` and `base-c` dispatch together, the way a scheduled run does. |
| `max-concurrency` | A suite fans out to all of its shards at once rather than a third of them. |
| `highest-priority` | All three of the above, and the PR is also skipped by the batch-cancel workflow, sorted first in the active-runs report, and never closed as stale. |

Each spends extra runner capacity, so they unblock a specific PR rather than
serve as a default.

### CI rate limits

Due to CI scheduling and limited resources, higher-priority PRs may preempt running jobs. In such cases, you may need to rerun the tests.
We apply CI rate limits to prevent abuse and ensure fair usage of our CI resources.

Each CI workflow has a default limit defined in its workflow configuration file. For example, in [pr-gate.yml](https://github.com/sgl-project/sglang/blob/main/.github/workflows/pr-gate.yml), the default cooldown period is 120 minutes, and each workflow can override it via the `cool-down-minutes` input parameter:

```yaml Config
cool-down-minutes:
  description: "Cooldown period in minutes for low-permission users; 0 disables rate limiting"
  type: number
  default: 120
```

Users listed in [CI_PERMISSIONS.json](https://github.com/sgl-project/sglang/blob/main/.github/CI_PERMISSIONS.json) may have a per-user cooldown interval. In practice, we use the minimum of the workflow’s default window and the user-specific interval.

## Code style guidance
- Avoid code duplication. If the same code snippet (more than five lines) appears multiple times, extract it into a shared function.
- Minimize device synchronization. Reduce expensive CPU-GPU synchronization operations, such as `tensor.item()` or `tensor.cpu()`, whenever possible. Use vectorized code.
- Prioritize extreme efficiency. SGLang is a runtime, and most of your code runs on the critical path for every request. Optimize all minor overheads as much as possible, especially in the model forward code.
  - A common pattern is some runtime checks in the model forward pass (e.g., [this](https://github.com/sgl-project/sglang/blob/f1b0eda55c2c4838e8ab90a0fac7fb1e3d7064ab/python/sglang/srt/models/deepseek_v2.py#L486-L491)). These are very likely the same for every layer. Please cache the result as a single boolean value in `__init__` whenever possible.
- Make functions as pure as possible. Avoid in-place modification of arguments.
- Prefer immutable data and compute configuration-derived values once during initialization when their inputs cannot change.
- Keep functions under roughly 100 lines and make orchestration functions read like high-level pseudocode by extracting details into focused helpers.
- Keep files concise. If a file exceeds 2,000 lines of code, split it into cohesive smaller modules.
- Avoid adding mixins; prefer composition or plain functions. Use `msgspec.Struct` for new data containers instead of `dataclasses.dataclass` or `attrs`.
- Prefer keyword arguments for calls with two or more arguments, and pass callees the specific values they need instead of a large state-holding object.
- In a file, put core data structures at the top of the file. Put utility functions at the bottom of the file.
- Keep tests run fast.
  - If a single test file runs longer than 500 seconds, split it into multiple smaller files (e.g., `test_eagle_infer_a.py`, `test_eagle_infer_b.py`).
  - If a single job in a GitHub Actions workflow runs longer than 30 minutes, split it into smaller jobs or steps.
  - Reuse server launches across test methods in E2E test files.
- Never use `pickle.loads()`, `pickle.load()`, or `recv_pyobj()` to deserialize untrusted or network-received data. Python's [pickle module is not secure](https://docs.python.org/3/library/pickle.html) — it can execute arbitrary code during deserialization. Use safe serialization formats such as [msgpack](https://github.com/jcrist/msgspec) or JSON instead.
- When supporting new hardware or features, follow these guidelines:
  - Do not drastically change existing code.
  - Always prefer new files to introduce specific components for your new hardware (e.g., `allocator_ascend.py`).
  - If you write multiple if/else blocks for new features, ensure the common path (e.g., NVIDIA hardware or the existing code path) is the first branch.

## How to update kernels in SGLang

Choose the implementation and release path based on the kernel's dependencies. For a lightweight kernel that does not depend on CUTLASS or another large C++ project, prefer the in-tree JIT kernel path. Use the AOT `sglang-kernel` path for heavyweight kernels, large C++ dependencies, or operations that need wheel packaging and Torch operator registration. FlashInfer-based kernels are an exception and may still use the JIT path. SGLang also consumes separately released custom builds of DeepGEMM and DeepEP; update those in their source repositories as described below.

### Update sglang-kernel

The `sglang-kernel` distribution (formerly `sgl-kernel`) is a separate Python package, but its source now lives in this repository under `python/sglang/kernels/aot/`. Normal PR CI builds and installs a PR-local `sglang-kernel` wheel, so it can test an AOT kernel and its caller together. This does not establish compatibility after merge: installed SGLang and scheduled CI use the released version pinned in `python/pyproject.toml`. If a caller unconditionally requires a new operator or a changed kernel contract, first merge and release the kernel, update the pinned `sglang-kernel` version, and then land the caller. A combined PR is acceptable only when every supported path remains correct with the pinned wheel—for example, when the caller checks operator availability and retains a semantically equivalent fallback until the released wheel includes the change. Selective `/rerun-test` and `/rerun-group` workflows do not install PR-local wheels and cannot validate the combined AOT path.

For an AOT kernel change:

1. Implement the kernel under `python/sglang/kernels/aot/csrc/` and update its declaration, Torch registration, and CMake source list.
2. Expose the Python API under `python/sglang/kernels/aot/python/sgl_kernel/`.
3. Add correctness tests under `python/sglang/kernels/aot/tests/` and a benchmark under `python/sglang/kernels/aot/benchmark/` when applicable.
4. Build and test from `python/sglang/kernels/aot/` following its [README](https://github.com/sgl-project/sglang/tree/main/python/sglang/kernels/aot/README.md). Do not bump the pinned `sglang-kernel` version in `python/pyproject.toml` merely to test a PR-local kernel change.

### Update sgl-deep-gemm

Develop SGLang's customized DeepGEMM package on the [`dev` branch of `sgl-project/DeepGEMM`](https://github.com/sgl-project/DeepGEMM/tree/dev). Rebase incoming changes onto `dev`, place new or modified package tests under `sgl_deep_gemm/tests/`, and follow the [`sgl-deep-gemm` README](https://github.com/sgl-project/DeepGEMM/blob/dev/sgl_deep_gemm/README.md) to build and install a local wheel. After the implementation is merged, ask the SGLang team to run the [sgl-deep-gemm release workflow](https://github.com/sgl-project/sglang/actions/workflows/release-whl-deepgemm.yml) with the new version, CUDA target, and DeepGEMM branch. Once all required wheels are published and verified, update the `sgl-deep-gemm` pin in `python/pyproject.toml` before landing SGLang code that requires the new or changed behavior.

### Update sgl-fa3

The FlashAttention-3 kernels SGLang serves with are developed on the [`sgl-kernel` branch of `sgl-project/sgl-flash-attn`](https://github.com/sgl-project/sgl-flash-attn/tree/sgl-kernel): kernel sources under `hopper/`, and the `sgl-fa3` package (torch op registration, Python wrapper, tests and `build.sh`) under `sgl_fa3/`. The build image (`docker/sgl-fa3.Dockerfile`) and the release scripts (`scripts/rename_sgl_fa3_whl.sh`, `scripts/update_fa3_whl_index.py`) live in this repository. Follow the [`sgl-fa3` README](https://github.com/sgl-project/sgl-flash-attn/blob/sgl-kernel/sgl_fa3/README.md) to build and install a local wheel, and put new or modified tests under `sgl_fa3/tests/`. After the change is merged, ask the SGLang team to run the [sgl-fa3 release workflow](https://github.com/sgl-project/sglang/actions/workflows/release-whl-fa3.yml) with the new version and branch. Once the wheel is published and verified, update the `sgl-fa3` pin in `python/pyproject.toml` before landing SGLang code that requires the new or changed behavior.

### Update sgl-deep-ep

Develop `sgl-deep-ep` in [`sgl-project/DeepEP`](https://github.com/sgl-project/DeepEP). Use `sgl-deepep` for both implementation and packaging changes for CUDA 13 on x86_64 or aarch64. The [`sgl-deep-ep` README](https://github.com/sgl-project/DeepEP/blob/sgl-deepep/sgl_deep_ep/README.md) describes the platform prerequisites and release matrix.

To validate locally, check out `sgl-deepep` (or your development branch containing both the implementation and `sgl_deep_ep`) as `DeepEP-source`. Install the required build dependencies first. The following example builds a wheel for the host architecture, installs that exact wheel, and verifies that its guarded package import succeeds:

```bash
DEEPEP_OUTPUT_DIR="$(mktemp -d)"
bash DeepEP-source/sgl_deep_ep/build_sgl_deep_ep.sh \
  "${DEEPEP_OUTPUT_DIR}" \
  13.0 \
  "$(uname -m)"
python3 -m pip install --force-reinstall --no-deps \
  "${DEEPEP_OUTPUT_DIR}"/sgl_deep_ep-*.whl
python3 -c "import deep_ep; print(deep_ep.__file__)"
```

The import check validates packaging and binary loading, but not communication correctness. On a configured multi-GPU host, also run:

```bash
python3 DeepEP-source/tests/elastic/test_ep.py --num-processes 8
```

Adjust `--num-processes` to the available GPUs and run the internode or low-latency tests when those transports changed. After local validation, ask the SGLang team to run the [sgl-deep-ep release workflow](https://github.com/sgl-project/sglang/actions/workflows/release-whl-deepep.yml) with the new version and DeepEP ref. The workflow builds the implementation and packaging from that single ref (default: `sgl-deepep`). After verifying the published wheels for the supported Python versions and architectures, update the `sgl-deep-ep` pin in `python/pyproject.toml` before landing dependent SGLang changes.

## Tips for newcomers

If you want to contribute but don’t have a specific idea in mind, pick issues labeled [“good first issue” or “help wanted”](https://github.com/sgl-project/sglang/issues?q=is%3Aissue+label%3A%22good+first+issue%22%2C%22help+wanted%22). These tasks typically have lower complexity and provide an excellent introduction to the codebase.

Also check out the following materials as startup guide:
- [Mini-SGLang](https://github.com/sgl-project/mini-sglang) for a quick overview on the structure of sglang.
- [Code Walk-through](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/tree/main/sglang/code-walk-through) for a deeper look into SGLang’s workflow.
- [GTC-2026 Training Lab](https://drive.google.com/file/d/1mwOZEtipNLJzrflCTodj34KhuOZEoEw5/view?usp=drive_link) for hands-on practices of how to do optimization, benchmarking, or profiling on a launched SGLang instance.

If you have any questions or want to start a discussion, please feel free to ask in our [Slack channel](https://slack.sglang.io).

Thank you for your interest in SGLang. Happy coding!
