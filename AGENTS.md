# SGLang Agent Guidelines

Read this file before planning changes or writing tests in `sgl-project/sglang`.

## Unit Test Policy

- **Default to no new committed unit test.** Verify changes with existing tests, E2E suites (`/rerun-test`), or a throwaway script outside the repo. "More coverage" is not a reason to add a unit test.
- **Admit a new unit test only** when it meets one of the four criteria in [`.claude/rules/unit-test-admission.md`](.claude/rules/unit-test-admission.md):
  1. Bug regression with a concrete failure mechanism (verified red on pre-fix code).
  2. Non-trivial invariant or consistency check (round-trips, parity, alignment math, protocol semantics).
  3. Security or trust boundary.
  4. Repo-wide structural rule with a single enforcement point.
- **Do not create a new test file per PR by default.** When a new case is justified, add it to an existing test file in the same subsystem. Every new file pays a separate interpreter-import cost in per-commit CPU CI.
- **Keep `base-a-test-cpu` strictly hardware-agnostic.** Never put AMD/ROCm/HIP/AITER/Gluon/Quark, Ascend NPU, Intel XPU, MLU, MUSA, SAIL, or MPS tests in `base-a-test-cpu` (even if they can be mocked on CPU), and never dual-register a file on both `base-a-test-cpu` and a hardware suite. Register hardware-specific tests on their own backend suite.
- **No fake-runtime or anti-pattern tests.** Do not bypass constructors (`__new__`), write mock-only wiring assertions (`assert_called*`, `call_args*`, echoed mock returns), scan source text/ASTs, inject fake GPU/vendor packages into `sys.modules`, or use `mp.spawn` in CPU CI tests.

## Repo Rules and Skills

- Core rules (`.claude/rules/`):
  - [Unit test admission](.claude/rules/unit-test-admission.md)
  - [General code style](.claude/rules/general-code-style.md) and [Comment style](.claude/rules/comment-style.md)
  - [Component must-reads](.claude/rules/modify-component-must-read.md) and [Cookbook first](.claude/rules/cookbook-first.md)
- Skills (`.agents/skills/`, symlinked at `.claude/skills/`):
  - Writing/registering tests: [`.agents/skills/write-sglang-test/SKILL.md`](.agents/skills/write-sglang-test/SKILL.md)
  - Running targeted CI tests on a PR: [`.agents/skills/rerun-test/SKILL.md`](.agents/skills/rerun-test/SKILL.md)
  - Kernel organization and runtime context: [`.agents/skills/kernel-organization/SKILL.md`](.agents/skills/kernel-organization/SKILL.md), [`.agents/skills/sglang-runtime-context/SKILL.md`](.agents/skills/sglang-runtime-context/SKILL.md)

## Pre-Commit

Run `pre-commit run --files <changed files>` before pushing. It enforces formatting, registered-test sanity checks, and `scripts/lint/check_test_anti_patterns.py`.
