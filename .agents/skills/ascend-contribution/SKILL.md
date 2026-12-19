---
name: ascend-contribution
description: Plan, implement, or review Ascend NPU changes to SGLang with explicit code boundaries, dependency contracts, and validation evidence. Use for NPU contributions and cross-backend integration; use the model and performance skills for bring-up or profiling workflows.
---

# Contribute Ascend changes

Produce a narrowly scoped change whose placement, behavior, and validation a
SGLang reviewer can assess. This skill adds an NPU decision workflow; it does
not replace repository policy or grant permission to publish or run shared CI.

## Establish the checkout and scope

1. Record the repository, branch, commit, working-tree changes, task, and target
   hardware/software tuple. Distinguish upstream from downstream experiments.
2. Read the current [contribution guide](../../../docs/docs/developer_guide/contribution_guide.mdx),
   [component rules](../../../.claude/rules/modify-component-must-read.md),
   and applicable repository instructions. Read only the component skills needed.
3. Find the dispatch point, callers, implementation, dependency version, and
   closest tests. Classify the proposed files with [change boundaries](references/change-boundaries.md).
   Explain shared-path changes; the category is a review aid, not an access rule.
4. Resolve documentation drift against the target checkout and applicable policy.
   Report conflicting examples; an old example is not authority to bypass a rule.

## Implement at the appropriate boundary

- Prefer NPU components and existing extension points for NPU-specific logic.
  Keep imports and dispatch valid when Ascend dependencies are unavailable.
- Preserve shared API, tensor layout/dtype, ownership, and scheduling contracts.
  If a contract must change, identify all consumers and review the change as such.
- Apply [large-class-style](../large-class-style/SKILL.md) to its named classes;
  a frozen ModelRunner is an orchestrator, not a place for NPU algorithms.
- Apply [env-var-conventions](../env-var-conventions/SKILL.md) for configuration
  and [kernel-organization](../kernel-organization/SKILL.md) for in-tree kernels.
  Do not translate CUDA build guidance into an Ascend kernel recipe.
- For a new external NPU operator, follow the [NPU contribution guide](../../../docs/docs/hardware-platforms/ascend-npus/development/contribution_guide.mdx)
  and verify the released kernel/caller dependency contract before relying on it.
- Keep unrelated cleanup, default changes, and broad refactors out of the diff.
  State intentional behavior changes instead of disguising them as adaptation.

## Select validation from the affected behavior

- Use [write-sglang-test](../write-sglang-test/SKILL.md) and the current
  [test guide](../../../test/README.md) for placement and registration. Add a
  regression case for an observable failure, not an implementation-shaped mock.
- Check CPU/import/dispatch behavior for shared changes. Run relevant NPU kernel
  and model correctness tests; compare eager and graph paths when affected.
- Test affected non-NPU paths when shared behavior changes. If hardware is
  unavailable, report the missing checks and a concrete CI or hardware test plan.
- For performance claims, use [ascend-performance-debug](../ascend-performance-debug/SKILL.md).
  For model bring-up, use [ascend-model-bringup](../ascend-model-bringup/SKILL.md).
- For backend features and their interactions, use
  [ascend-feature-development](../ascend-feature-development/SKILL.md).
- Follow the current pre-commit and [CI workflow guide](../ci-workflow-guide/SKILL.md).
  A green workflow with skipped tests is not evidence that a path ran.

## Deliver a reviewable contribution

Use [the evidence template](assets/evidence-template.md) to capture only relevant
facts and explicitly unrun checks. Follow the [PR template](../../../.github/pull_request_template.md)
and identify reviewers from current [CODEOWNERS](../../../.github/CODEOWNERS).
Keep support/performance claims scoped to tested tuples; do not claim 910/950
family-wide coverage from one device. Leave publication and CI actions within
the user's authorized scope.

For external Ascend expertise, consult the curated [source registry](references/sources.md)
and verify its version and applicability before adopting a recipe.
