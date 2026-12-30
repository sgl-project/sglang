---
paths:
  - "**/*.py"
  - "**/*.cu"
  - "**/*.cuh"
  - "**/*.cpp"
  - "**/*.h"
  - "**/*.rs"
---

# Comment Style

Applies to `#`/`//`, Python docstrings, and C/C++ Doxygen (`///`, `/** ... */`) in Python, CUDA/C++, and Rust. Burden of proof is on keeping a comment, not removing it.

## Writing vs. Editing

- **Writing:** Apply all rules below.
- **Editing (comment-only diffs):** Never touch one-line comments unless wrong, stale, or commented-out code (never just because the next line restates it). May remove multi-line restatements, non-API Python `Args:`/`Returns:`, multi-line history/rationale, and commented-out code (any length); condense if one non-recoverable fact remains.

## What to Comment

Only non-local facts:

- **Cross-boundary:** Layout, field order, or call order shared with CUDA kernels, Rust router, IPC, or other processes.
- **Units/layout:** Tokens/reqs/pages/bytes/slots or tensor shape/dtype/layout (`# [T, H, D], fp8 e4m3, page-major`). Encode in the name first; comment only when an interface fixes it.
- **Magic numbers:** Origin (hardware constraint, measurement, or arbitrary) -- not meaning.
- **Workarounds:** Issue/ref + retirement condition (`# Workaround for pytorch/pytorch#12345; drop at torch >= 2.9.`, or HW perf constraints).
- **Contracts:** Sentinel meaning (`None` = excluded vs. failed), deliberate omissions, or non-obvious ordering.
- **Structure:** Section banners only in long flat modules (`srt/environ.py`), not over 2 functions.
- **Never write:** Restatements, `# Step 1:` numbering (extract helpers), caller lists, or hedging (state fact or `TODO(<owner>)`).

## Form, Tags, and Homes

- **Length/charset:** 1-2 lines (rare exception for intricate invariants; doc blocks below). ASCII and English only.
- **Wrap/placement:** Wrap at `,`/`;` clause boundaries (never mid-phrase; shorten instead). Attach to the constrained line, not a preamble. Update/delete comments when editing their line.
- **Tags:** Only `# NOTE:` (usually drop the prefix and state the fact) and `# TODO(<gh-handle>):` (owner/issue required; bare `TODO:` rejected; topic tags like `TODO(perf)` ok). No new `FIXME`/`XXX`/`HACK` (fold existing when touched).
- **Other homes:** History/abandoned ideas -> `git log` (state past failures only as live constraints: `# Must run after graph capture; capturing deadlocks.`). Why changed/benchmarks/"Now we also..." -> PR body. Rationale -> `docs/` or module docstring. CLI -> `ServerArgs` help. Test intent -> test. Old code -> `git show`.
- **Banned:** Review attribution and own-PR changelog numbers (upstream issue URLs for workarounds are required).

## Documentation Blocks

May exceed 2 lines where warranted; all other rules apply.

- **Yes:** `Engine`/entrypoint public methods, `ServerArgs` help, third-party base classes (attention backends, quant methods, model extension points), `sgl-kernel` op signatures (shape/dtype contract).
- **Yes:** Exported C++/CUDA Doxygen (`\brief`/`\param`/`\tparam`/`\return`; clangd `CommentFormat: Doxygen`).
- **Yes:** Bug-regression tests -- 1-2 lines on black-box behavior that must not recur (live constraint, not incident; root cause/repro in issue/PR; see `.claude/rules/unit-test-admission.md`).
- **No:** Internal helpers, overrides, private methods, or Python `Args:`/`Returns:` (signatures + type hints suffice).
- **Orchestration exception:** Frozen classes (`Scheduler`, `TokenizerManager`, `ModelRunner`; [large-class-style](../../.agents/skills/large-class-style/SKILL.md)) keep 1-line catalog docstrings on `init_*`/`handle_*`/event-loop override points, not private helpers (`_validate_*`, `_normalize_*`).
