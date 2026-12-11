---
name: ascend-model-bringup
description: Bring up or diagnose an autoregressive SGLang model on Ascend NPUs, including weight loading, first-token failures, and numerical mismatches. Use for 910-family or 950-series model adaptation; use ascend-performance-debug for a correct but slow model.
---

# Bring up a model on Ascend

Read [ascend-contribution](../ascend-contribution/SKILL.md) before changing code.
This workflow targets the PyTorch/torch_npu runtime; MindSpore and diffusion
integration require their own runtime-specific instructions.

## Establish the environment and support claim

Record the [environment tuple](references/environment-and-support.md). Check the
current checkout's [supported models](../../../docs/docs/hardware-platforms/ascend-npus/reference/support_models.mdx),
[installation guide](../../../docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx),
and [model adaptation guide](../../../docs/docs/hardware-platforms/ascend-npus/development/support_new_models.mdx).
Resolve flags against the current parser and the installed packages; a recipe for
one checkpoint, chip variant, or software stack is not a guarantee for another.

## Localize the first failing contract

1. Reproduce with the smallest model configuration and parallel topology that
   still exercises the failure. Save the launch command, checkpoint revision,
   tokenizer/chat template, seed, prompt/token IDs, and the first failing rank's log.
2. Classify the failure: dependency/import, config/architecture registration,
   weight naming/sharding, operator dispatch, attention/cache metadata, numerical
   mismatch, or distributed/graph execution. Inspect the relevant implementation
   and its callers before adding a fallback.
3. Establish a supported reference path, initially without optional optimization
   features where the model permits it. Compare eager with graph, prefill with
   decode, and a supported lower-precision path with an appropriate higher-precision
   reference. Change one condition per experiment; record unsupported comparisons.
4. For precision failures, localize the first divergent tensor or token before
   changing tolerances. Check dtype, shape, stride, padding, scale layout, rotary
   positions, attention masks, weight partitioning, and KV indices. Consult the
   current [accuracy workflow](../../../docs/docs/hardware-platforms/ascend-npus/evaluation/accuracy_evaluation.mdx)
   for installed debug-tool integration; old issue examples are not API contracts.
5. Implement the narrow adaptation at the owning boundary. If a kernel API is
   missing, follow the separate kernel repository and release dependency described
   by [ascend-contribution](../ascend-contribution/SKILL.md).
6. Verify the smallest reproducible case, then the affected combinations: prefill
   and decode, cached and uncached requests, representative sequence lengths,
   batching, graph mode, and the TP/EP configuration actually changed. Select
   numerical and task-level acceptance criteria before evaluating the candidate.

Follow [write-sglang-test](../write-sglang-test/SKILL.md) for test placement and
registration. A CPU mock verifies host logic, not NPU operator correctness.
Do not label a missing accelerator run as passing.

For graph-only numerical failures, continue with the
[graph walkthrough](../ascend-feature-development/references/graph-workflow.md).

## Deliverable

Return the failure classification, minimal reproduction, code ownership and
changed contract, baseline/candidate outputs, tests actually executed, and remaining
unverified tuples using the [evidence template](../ascend-contribution/assets/evidence-template.md).
Once correctness is established, use
[ascend-performance-debug](../ascend-performance-debug/SKILL.md) for optimization.
