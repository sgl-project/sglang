# SGLang Agent Guidelines

Read this file before planning changes or writing tests in `sgl-project/sglang`.
Detailed rules live in `.claude/rules/` (loaded automatically by Claude Code;
other agents should read the matching files below before editing).

## Core Defaults

- **Unit tests**: Default to **no new committed unit test**. Verify changes with
  existing tests, E2E suites (`/rerun-test`), or a throwaway script outside the
  repo. Do not create a new test file per PR by default, never put hardware- or
  accelerator-specific logic (AMD/ROCm, NPU, XPU, MLU, MUSA, SAIL, MPS) or fake
  `sys.modules` package stubs in `base-a-test-cpu`, and avoid `__new__`
  bypasses, mock-only assertions, source/AST scans, or `mp.spawn` in CPU CI
  ([unit-test-admission.md](.claude/rules/unit-test-admission.md)).
- **Python code**: Use `msgspec.Struct` instead of `@dataclass`, avoid defensive
  `getattr`/`hasattr`, keep `ForwardBatch.init_new` read-only on `ScheduleBatch`,
  and mutate `ScheduleBatch` direct fields out of place.
- **Models and evals**: Read the model's `docs/cookbook/` page before serving or
  benchmarking it, and use `sgl-eval` for accuracy evaluations.
- **Before opening a PR**: Run a self-simplification pass on your own diff
  (`git diff origin/main...HEAD`) using
  [`simplify-pr`](.agents/skills/simplify-pr/SKILL.md) to strip hot-path
  over-defense, unnecessary env vars/aliases, coarse arch gates, silent
  swallows, dead code, and bloated tests.
- **Pre-commit**: Run `pre-commit run --files <changed files>` before pushing.

## Repo Rules (`.claude/rules/`)

Read every rule matching the files or task you touch:

- **Always**: [modify-component-must-read.md](.claude/rules/modify-component-must-read.md) (mandatory skills before editing specific components), [cookbook-first.md](.claude/rules/cookbook-first.md) (serving/benchmarking models), [prefer-sgl-eval.md](.claude/rules/prefer-sgl-eval.md) (accuracy evals).
- **Tests (`test/**/*.py`, `python/sglang/multimodal_gen/test/**/*.py`)**: [unit-test-admission.md](.claude/rules/unit-test-admission.md) (admission rubric, counterexamples, and good examples).
- **Scripted runtime (`python/sglang/test/scripted_runtime/**`, `python/sglang/test/scripted_runtime*.py`, `test/**/*scripted*.py`, `test/**/scripted_runtime/**/*.py`)**: [scripted-runtime.md](.claude/rules/scripted-runtime.md).
- **Python (`**/*.py`)**: [general-code-style.md](.claude/rules/general-code-style.md), [no-dataclasses.md](.claude/rules/no-dataclasses.md), [no-getattr-defensive.md](.claude/rules/no-getattr-defensive.md).
- **Batch / model-executor (`python/sglang/srt/{managers,model_executor,speculative,batch_overlap,disaggregation,beam_search,dllm}/**/*.py` and listed MLX/KV/OCR files)**: [forward-batch-init-new-purity.md](.claude/rules/forward-batch-init-new-purity.md), [schedule-batch-out-of-place-mutation.md](.claude/rules/schedule-batch-out-of-place-mutation.md).
- **Comments (`*.py`, `*.cu`, `*.cuh`, `*.cpp`, `*.h`, `*.rs`)**: [comment-style.md](.claude/rules/comment-style.md).
- **Kernel benchmarks (`**/bench_*.py`, `benchmark/kernels/**`)**: [kernel-benchmark.md](.claude/rules/kernel-benchmark.md).

## Skills (`.agents/skills/`, symlinked at `.claude/skills/`)

Task-specific guides include [`simplify-pr`](.agents/skills/simplify-pr/SKILL.md), [`write-sglang-test`](.agents/skills/write-sglang-test/SKILL.md), [`rerun-test`](.agents/skills/rerun-test/SKILL.md), [`kernel-organization`](.agents/skills/kernel-organization/SKILL.md), [`sglang-runtime-context`](.agents/skills/sglang-runtime-context/SKILL.md), and [`ci-workflow-guide`](.agents/skills/ci-workflow-guide/SKILL.md).
