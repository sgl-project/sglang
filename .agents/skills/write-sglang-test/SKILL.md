---
name: write-sglang-test
description: Guide for writing SGLang CI/UT tests. Covers CustomTestCase, CI registration, which tier (base, extra, nightly, weekly) and runner a test belongs to, server fixtures, model selection, mock testing, and test placement. Always read test/README.md for the full CI layout, how to run tests, and extra tips. Use when creating new tests, adding CI test cases, writing unit tests, moving a test between tiers, or when the user asks to add tests for SGLang features.
---

# Writing SGLang CI / UT Tests

This skill covers how to write and register a test. Related pages, each the home of its topic:

- [test/README.md](../../../test/README.md): folder layout, running tests locally, the basic registration call, Hugging Face model prefetch, the suite table, and tips.
- [unit-test-admission](../../../.claude/rules/unit-test-admission.md): whether a case is worth adding at all. Read it before writing the case.
- [test/registered/unit/README.md](../../../test/registered/unit/README.md): the unit test template and stubbing GPU-only imports.
- [kernel-organization](../kernel-organization/SKILL.md): where kernel tests and benchmarks go; [add-jit-kernel](../add-jit-kernel/SKILL.md) for JIT kernel code.
- [ci-workflow-guide](../ci-workflow-guide/SKILL.md): suite naming, stages, gating, partitioning, and CI failures.

## Steps

1. Decide whether the case is admissible ([unit-test-admission](../../../.claude/rules/unit-test-admission.md)); default to no new unit test when the change is straightforward or already covered by integration or E2E tests. Prefer adding cases to an existing file or launch.
2. Place the file ([Test Placement](#test-placement)).
3. Pick the model ([Model Selection](#model-selection)), the tier ([Choosing a Tier](#choosing-a-tier)), and the runner ([Choosing a Runner](#choosing-a-runner)).
4. Write it from a template ([Templates](#templates)), following the [Core Rules](#core-rules).
5. Register it ([CI Registration](#ci-registration)).
6. Run the [Checklist](#checklist) commands and paste their output.

---

## Core Rules

1. **For unittest, use `CustomTestCase` directly or through a fixture base.** It runs `tearDownClass` even when `setUpClass` fails, and retries a failed test method once in CI.
2. **`tearDownClass` shuts the server down gracefully**: `terminate_and_kill_process_tree(cls.process)`, never a bare `kill_process_tree`. SIGKILL alone skips the server's userspace cleanup and leaves its GPU memory charged to the dead process; the next class then OOMs while loading weights. Guard with `hasattr`/null checks for resources `setUpClass` may not have allocated.
3. **Reuse server fixtures**: inherit from `DefaultServerBase`, or write `setUpClass`/`tearDownClass` around `popen_launch_server`.
4. **Mock boundaries, not SGLang behavior**: mock a slow or external dependency only when the assertion still checks an observable result, state transition, or error. A test whose only evidence is `assert_called*`, `call_args*`, `call_count`, `called`, `mock_calls`, or echoing a mock's own return value mirrors its mock and is rejected (see [Counterexamples](../../../.claude/rules/unit-test-admission.md#counterexamples)). Launch a real server only when inference results or lifecycle behavior are the contract under test.
5. **Register only on the backends the test needs.** A common E2E test needs any GPU: `register_cuda_ci` only. Add `register_amd_ci` / `register_npu_ci` only when the test exercises that backend's code paths.

> **Existing files are not the reference.** Most E2E files still call the bare
> `kill_process_tree(cls.process.pid)`; they predate rule 2 and are being migrated, so
> grepping the repo for a teardown finds the wrong one. Likewise `register_cuda_ci(suite=...)`
> survives only in `test/registered/stress/`.

```python
# Bad:  kill_process_tree(cls.process.pid)           # SIGKILL only; GPU memory lingers
# Good: terminate_and_kill_process_tree(cls.process)

# Bad:  register_cuda_ci(est_time=80, suite="base-b-test-1-gpu-small")
# Good: register_cuda_ci(est_time=80, stage="base-b", runner_config="1-gpu-small")
```

---

## Model Selection

| Scenario | Model | Registration |
|----------|-------|--------------|
| Unit test (hardware-agnostic CPU contract; meets [unit-test-admission](../../../.claude/rules/unit-test-admission.md)) | None | `register_cpu_ci(..., suite="base-a-test-cpu")` |
| Backend-independent or model-agnostic (middleware, abort, routing, config, sampling, sessions, OpenAI API) | `DEFAULT_SMALL_MODEL_NAME_FOR_TEST` (1B) | `register_cuda_ci`, `runner_config="1-gpu-small"` |
| General single-node performance (no spec, DP, or parallelism) | `DEFAULT_MODEL_NAME_FOR_TEST` (8B) | `register_cuda_ci`, `runner_config="1-gpu-large"` |
| Bigger features (spec, DP, TP, disaggregation) | Case by case | See [Choosing a Tier](#choosing-a-tier) and [Choosing a Runner](#choosing-a-runner) |

Model constants in `python/sglang/test/test_utils.py`:

| Constant | Model | When to use |
|----------|-------|-------------|
| `DEFAULT_SMALL_MODEL_NAME_FOR_TEST` | Llama-3.2-1B-Instruct | Common features, model-agnostic tests |
| `DEFAULT_SMALL_MODEL_NAME_FOR_TEST_BASE` | Llama-3.2-1B | Base (non-instruct) model tests |
| `DEFAULT_MODEL_NAME_FOR_TEST` | Llama-3.1-8B-Instruct | General performance (single node) |
| `DEFAULT_MOE_MODEL_NAME_FOR_TEST` | Mixtral-8x7B-Instruct | MoE-specific tests |
| `DEFAULT_SMALL_EMBEDDING_MODEL_NAME_FOR_TEST` | gte-Qwen2-1.5B-instruct | Embedding tests |
| `DEFAULT_SMALL_VLM_MODEL_NAME_FOR_TEST` | Qwen2.5-VL-3B-Instruct | Vision-language tests |

---

## Choosing a Tier

The stage sets how often a test runs; when each tier runs is in [ci-workflow-guide, Tiers](../ci-workflow-guide/SKILL.md#tiers). Tests outside base do not run on a normal PR, but `/rerun-test` runs a test of any tier on a PR ([rerun-test](../rerun-test/SKILL.md)). As a rough guide:

- **base**: core paths that most users hit with default settings, cheap unit tests, and a representative e2e for each major feature. Every PR pays for it, so keep it small.
- **extra**: features with real users that are off the default path, the current flagship models, and important accuracy gates.
- **nightly**: niche configurations, and accuracy or performance gates for less-used models.
- **weekly**: older or rarely used models, kept covered at low cost.

When unsure, follow where similar tests are registered and raise the choice in the PR. Across tiers:

- **Change the stage, not the runner.** When the target tier lacks the test's runner, add that runner to the tier ([ci-workflow-guide](../ci-workflow-guide/SKILL.md#how-to-add-a-runner-to-a-tier)).
- **`base-a-test-cpu` is strictly for hardware-agnostic CPU contracts.** A CPU test that is redundant or never runs is deleted, not demoted. Do not put AMD/ROCm/HIP/AITER/Gluon/Quark, NPU, XPU, MLU, MUSA, SAIL, or MPS tests in `base-a-test-cpu` even if they can be mocked on CPU; register them on their own hardware suite. `weekly-test-cpu` holds only debug tooling whose breakage can wait a week.

## Choosing a Runner

Use the lightest runner that meets the test's needs; the suite for each need is in [test/README.md, Choosing a Suite](../../../test/README.md#choosing-a-suite). Beyond that table:

- **JIT kernel correctness**: `stage="base-b-kernel-unit", runner_config="1-gpu-small"` (SM120). Add `1-gpu-large` (H100) only when the kernel under test has an SM90-specific path (wgmma, warp-specialized TMA, FA3, DeepGEMM or FlashMLA SM90 kernels, a Hopper-only branch) or needs more than 32 GB, and `4-gpu-b200` for SM100 paths.
- **Multi-GPU** only when the test needs several GPUs.

## All CI Suites

Do not work from a list copied into a doc; read the current one:

```bash
grep -n "_SUITES = {" test/run_suite.py   # PER_COMMIT_SUITES, NIGHTLY_SUITES, OTHER_SUITES
cat scripts/ci/runner_configs.yml         # runner_config -> physical runner label
```

`run_suite.py` rejects a registration whose suite is in none of the three lists. CUDA nightly suites are in `NIGHTLY_SUITES`, CUDA weekly suites and `stress` in `OTHER_SUITES`. CUDA nightly and weekly have one suite per machine type (`nightly-test-1-gpu-large`), holding everything that runs on it; there is no per-purpose split. How suite names are built is in [ci-workflow-guide, Naming Conventions](../ci-workflow-guide/SKILL.md#naming-conventions).

---

## Templates

**Unit test** (no server or engine): use the template in [test/registered/unit/README.md](../../../test/registered/unit/README.md), which also covers stubbing GPU-only imports. Before adding a case, check it against [unit-test-admission](../../../.claude/rules/unit-test-admission.md) (including its Counterexamples and falsification check): default to **no new unit test** when the change is straightforward or already covered by integration or E2E tests. Name the concrete production change that turns the test red in the docstring (no boilerplate `"""Unit tests for foo.py."""`); skip cases that only assert mock calls/return echoes or check Python itself (`nn.Identity()`, `hasattr`, `NotImplementedError`, dataclass fields). Consolidate repetitive cases into parameterized ones. No production code changes in test PRs.

**E2E test** (server needed):

```python
import unittest

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")


class TestMyFeature(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=["--arg1", "value1"],  # feature-specific args
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process)

    def test_basic_functionality(self):
        response = requests.post(
            self.base_url + "/generate",
            json={"text": "Hello", "sampling_params": {"max_new_tokens": 32}},
        )
        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=3)
```

Copy the `tearDownClass` above verbatim. For an 8B performance test, use `DEFAULT_MODEL_NAME_FOR_TEST` and `runner_config="1-gpu-large"`; `run_bench_server_traffic` in `test_utils.py` launches a server and benchmarks it.

### Server fixtures

When extracting a shared fixture, follow the
[coverage checks](../ci-test-audit/SKILL.md#preserve-coverage-during-refactoring).
Keep each file's CI registration, entry point, test IDs and per-model overrides.
Check launch arguments and teardown after both success and failed setup.

For a standard server, inherit a fixture from `python/sglang/test/server_fixtures/` and override class attributes:

```python
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

class TestMyFeature(DefaultServerBase):
    model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
    other_args = ["--enable-my-feature"]

    def test_something(self):
        ...
```

Common fixtures: `DefaultServerBase` (single server), `EagleServerBase` (EAGLE speculative decoding), `PDDisaggregationServerBase` (prefill/decode disaggregation), `MMMUServerBase` (multimodal VLM). The directory holds more.

To share a launch between test files (a nightly file next to a per-PR one), put it in a mixin that is not a `TestCase` and import it with `from test_x import MyLaunchMixin`:

- unittest collects every `TestCase` in a module's namespace, so importing a `Test*` class runs its tests again in the importing file;
- `scripts/ci/hf_repo_scan.py` follows only `from ... import` to find the models a file needs, so `import test_x as x` leaves them out of the CI prefetch.

### Eval accuracy mixins

A test that only needs "does this feature break output quality?" declares a threshold as a class attribute and inherits the `test_*` method from a mixin in `python/sglang/test/kits/eval_accuracy_kit.py` (`MMLUMixin`, `GSM8KMixin`, `HumanEvalMixin`, and others; read the source for attributes and defaults). Override the method when you need extra assertions (e.g. EAGLE accept length).

```python
class TestMyFeature(CustomTestCase, MMLUMixin):
    mmlu_score_threshold = 0.65
    mmlu_num_examples = 64
    mmlu_num_threads = 32
    # test_mmlu is inherited
```

`MMLUMixin` scores through sgl-eval. `GSM8KMixin` still defaults to the deprecated `run_eval` backend for existing tests, so a new test sets `gsm8k_backend = "sgl_eval"`, except for a base or completion-only model, since sgl-eval only sends chat requests ([prefer-sgl-eval](../../../.claude/rules/prefer-sgl-eval.md)).

---

## CI Registration

The basic call, its parameters, the literal-value rule, and `declare_models` are in [test/README.md, CI Registration](../../../test/README.md#ci-registration). The suite name is generated as `{stage}-test-{runner_config}`; never write `-test-` into `stage`.

```python
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_npu_ci,
)

# Per-commit: 1-gpu-small runs on a 5090, 1-gpu-large on an H100
register_cuda_ci(est_time=80, stage="base-b", runner_config="1-gpu-small")

# Nightly or weekly: same shape, the stage carries the cadence
register_cuda_ci(est_time=200, stage="nightly", runner_config="1-gpu-large")

# Other backends, only for backend-specific code paths (rule 5)
register_amd_ci(est_time=80, stage="base-b", runner_config="1-gpu-small-amd")
register_npu_ci(est_time=400, suite="nightly-test-8-npu-a3", nightly=True)

# Temporarily disabled
register_cuda_ci(
    est_time=80, stage="base-b", runner_config="1-gpu-small", disabled="flaky - see #12345 until YYYY-MM-DD"
)

# Kernel correctness (test/registered/kernels/ops/<group>/) and benchmarks;
# 1-gpu-large only for SM90-specific paths (see Choosing a Runner)
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=6, stage="base-b-kernel-benchmark", runner_config="1-gpu-large")

# Diffusion: the kind is part of the stage
register_cuda_ci(est_time=60, stage="base-b-diffusion-unit", runner_config="1-gpu-large")
```

- **`est_time`**: seconds. The partitioner uses it only until the file has live timing stats ([ci-workflow-guide, Test Partitioning](../ci-workflow-guide/SKILL.md#test-partitioning)), so measure it once locally.
- **`suite=`**: the legacy single-string form, kept for `stress` and some AMD, CPU, and NPU pools. `register_cpu_ci(..., suite="base-a-test-cpu")` is correct and is not being migrated. Pass either `suite` or the `stage` + `runner_config` pair, never both.
- **`nightly=True`**: legacy cadence flag for non-CUDA nightly suites only. CUDA nightly uses `stage="nightly"` and leaves it unset: CUDA runs `run_suite.py` without `--nightly`, so a CUDA test with the flag silently never runs.

---

## Test Placement

- **Unit tests** (CPU only; no server, weights, or accelerator): `test/registered/unit/`, mirroring `python/sglang/srt/`.
- **Kernel correctness and benchmarks**: `test/registered/kernels/{ops,benchmark}/<group>/` ([kernel-organization](../kernel-organization/SKILL.md#place-and-preserve-tests)). Shared test helpers and oracles live in `sglang.test.kernels`. JIT benchmark infrastructure such as `marker` lives under `sglang.kernels.jit.benchmark`.
- **Everything else**: a topic directory under `test/registered/`; follow where similar tests live. Hardware is a registration, never a new top-level directory.
- **Local debugging, not CI**: `test/manual/`.

`run_suite.py` discovers only `test/registered/**/*.py`. A `register_*_ci(...)` call under `python/sglang/` is rejected by the `check-no-registered-tests-in-package` pre-commit hook.

---

## Checklist

- [ ] Every case meets [unit-test-admission](../../../.claude/rules/unit-test-admission.md) (including its Counterexamples and falsification check): name the concrete production change that turns the test red, and default to no new unit test when the change is straightforward or already covered by integration or E2E tests
- [ ] No `__new__` constructor bypasses, echoed constants/defaults, mock-call/wiring assertions (`assert_called*`, `call_args*`, `call_count`, or echoed mock return values), AST/source-string code-shape scans (including `.read_text()` on `.py` / `__file__`), or single-model / niche-hardware cases in `base-a-test-cpu`
- [ ] Unittest classes inherit `CustomTestCase`. Enabled files invoke `unittest.main()` or propagate the exit status of `pytest.main([__file__])` under the main guard.
- [ ] `register_*_ci(...)` at module level, on only the backends the test needs, with the smallest model that covers it
- [ ] Placed as in [Test Placement](#test-placement); hardware-specific tests are registered on their own backend suite, never `base-a-test-cpu`
- [ ] Server fixtures handle partial setup and use `terminate_and_kill_process_tree`
- [ ] `est_time` measured locally

From the repo root, set `f` to the test path. Validate the literal registrations
and run the enabled file on its intended runner. Check the reported cases and
skips even when the process exits successfully.

```bash
python3 scripts/lint/check_test_anti_patterns.py "$f"
python3 - "$f" <<'PYTHON'
import sys
from sglang.test.ci.ci_register import collect_tests

print(collect_tests(sys.argv[1:]))
PYTHON
python3 "$f" -f
```
