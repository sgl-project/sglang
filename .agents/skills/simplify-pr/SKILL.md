---
name: simplify-pr
description: Simplify and de-slop a PR diff before opening or updating it (over-defense, env vars, arch gates, dead code, bloated tests).
---

# Simplify PR Before Opening

Run this pass on **your own branch diff** (`git diff origin/main...HEAD`) before
pushing or opening a PR (feature, fix, perf, or refactor). Keep changes strictly
scoped to lines your PR adds or modifies — never refactor unrelated pre-existing
code on `main`.

Related repo references (consult on demand rather than duplicating here):
- Dedicated repo-wide cleanup campaigns and full pattern catalog:
  [`code-cleanup`](../code-cleanup/SKILL.md) and
  [`patterns.md`](../code-cleanup/patterns.md)
- Unit test admission rubric:
  [`unit-test-admission.md`](../../../.claude/rules/unit-test-admission.md)
- Python style, defensive access, and comments:
  [`general-code-style.md`](../../../.claude/rules/general-code-style.md),
  [`no-getattr-defensive.md`](../../../.claude/rules/no-getattr-defensive.md),
  [`comment-style.md`](../../../.claude/rules/comment-style.md)
- Env vars, kernels, and benchmarks:
  [`env-var-conventions`](../env-var-conventions/SKILL.md),
  [`kernel-organization`](../kernel-organization/SKILL.md),
  [`kernel-benchmark.md`](../../../.claude/rules/kernel-benchmark.md)

## 1. Check Diff Scope and Boundaries

Start with `git diff --stat origin/main...HEAD` and read the full patch:
- Revert stray hunks, unrelated reformatting, backup files (`*.orig`, `*.rej`),
  debug scaffolding, and comments that only narrate the diff or address
  reviewers.
- Keep code in the right directory boundary: kernels under
  `python/sglang/kernels/ops/<group>` (grouped by computation, never by model),
  with minimal intrusion into generic runtime files (`scheduler.py`,
  `model_runner.py`, `tokenizer_manager.py`).
- Keep functions short and readable; avoid single-implementation abstract base
  classes, unnecessary mixins, or forwarding shims left behind by internal
  renames/moves.

## 2. Strip Hot-Path Over-Defense

- Delete redundant `is_cuda`, `is_contiguous`, `dtype`, `device`, `shape`, or
  `data_ptr` checks and duplicate `can_use_*` / `try_*` wrappers that re-check
  contracts already enforced by the C++/Triton launcher.
- Keep `can_use_*` gates limited to applicability checks that return `False`;
  let operand contract violations fail loudly in the launcher (`TORCH_CHECK`,
  `CHECK_HOST`, `ValueError`, `RuntimeError`) instead of adding silent fallback
  paths.
- Do not add guards or special cases for inputs no realistic SGLang caller can
  reach when existing code already raises a clear error.
- Avoid defensive `getattr(obj, "field", default)` / `hasattr` on known fields
  ([`no-getattr-defensive.md`](../../../.claude/rules/no-getattr-defensive.md)).
- Do not re-validate or re-derive frozen config/metadata inside per-step loops;
  compute init-static values once at construction
  ([`general-code-style.md`](../../../.claude/rules/general-code-style.md)).

## 3. Trim Env Vars, Flags, and Day-0 Aliases

- Do not add `SGLANG_DISABLE_*` kill-switches, debug toggles, or SKU-specific
  env vars (`_SM90_`, `_SM103_`, `_ON_H20`) when hardware capability, tensor
  layout, or runtime metadata can decide automatically.
- Never ship unreleased/day-0 "compatibility aliases" or deprecated names inside
  the same PR that introduces a new option or symbol.
- If an env var is genuinely necessary, register it per
  [`env-var-conventions`](../env-var-conventions/SKILL.md) (in `srt/environ.py`
  or `multimodal_gen/envs.py`, `SGLANG_` prefix, no raw
  `os.getenv("SGLANG_...")`, no `SGL_*` legacy alias; pass `str | None` — not
  `bool` — as the default to `_register_bool` in `multimodal_gen/envs.py`).

## 4. Tighten Architecture and Platform Gates

- Use exact capability allowlists (`is_sm(10)`, `min_sm`/`max_sm`,
  `gcn_arch == "gfx950"`), never broad `major >= N`, `is_blackwell()` guarding
  SM100-only kernels, `"gfx95"` substrings, or `torch.cuda.is_available()`
  without excluding HIP/ROCm.
- Leave other platforms' device kernels (`.cuh`, ROCm, NPU, XPU, MUSA)
  untouched unless you can verify them on that hardware.

## 5. Remove Silent Swallows, Dead Code, and Duplicates

- Remove broad `except Exception: pass` / `except Exception: return None`
  blocks that hide real JIT or runtime failures; never catch `BaseException`
  before distributed collectives.
- Delete unread env entries, unused imports/locals, uncalled helpers, dead
  branches, and private kwargs that always take one constant.
- Reuse existing repo utilities instead of duplicating helpers. When renaming
  or moving internal symbols, update every call site (check string/dynamic
  lookups with `git grep`) in the same PR with no forwarding shim.

## 6. Slim Tests to Match Admission Rules

Follow [`unit-test-admission.md`](../../../.claude/rules/unit-test-admission.md):
- Default to **no new committed unit test** when existing tests, `/rerun-test`,
  or a throwaway probe already verifies the change.
- Delete tautological ("1+1=2") checks, echoed-default-constant assertions,
  mock-only call-choreography tests (`assert_called*`, `call_args*`, `called`),
  `__new__` constructor bypasses, source/AST scans, fake `sys.modules` vendor
  stubs in `base-a-test-cpu`, and repetitive unparametrized test matrices.
- Keep only tests that reach the real modified path and would fail if the
  production fix or invariant were reverted.

## 7. Re-Verify on the Final HEAD SHA

After simplifying, prove zero behavior or performance regression:
1. Run static checks on changed files:
   ```bash
   git diff --check origin/main...HEAD
   pre-commit run --files <changed files>
   ruff check --select F401,F821,F823,F841,F811,B018,E722,UP037 <changed python files>
   ```
2. If you touched `python/sglang/kernels/`, verify registry integrity per
   [`kernel-organization`](../kernel-organization/SKILL.md) and run
   `test/registered/unit/kernels/test_kernels_namespace.py`.
3. If you simplified a hot path or deduplicated kernels, verify output parity
   (byte-exact `torch.equal` on uint8 byte views when claiming bit-exactness)
   and CUDA-Graph / interleaved ABBA timing per
   [`kernel-benchmark.md`](../../../.claude/rules/kernel-benchmark.md). Never
   keep a simplification that regresses measurable latency or breaks Triton
   autotune keys / `torch.compile` custom-op schemas.
4. Re-run affected tests on the final commit and cite the exact base and head
   SHAs in the PR description.
