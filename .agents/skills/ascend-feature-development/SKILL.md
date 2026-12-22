---
name: ascend-feature-development
description: Implement or debug SGLang backend features on Ascend NPU. Use for graph replay, attention and KV cache, quantization, MoE and HCCL, disaggregation, speculation, context parallelism, LoRA or interactions between these features.
---

# Develop Ascend inference features

Trace the integration path and document the behavioral contract, execution
coverage and fallback for the affected feature.

## Establish the feature contract

1. Read [ascend-develop-guides](../ascend-develop-guides/SKILL.md) and the component
   rules it links. Identify the current checkout and existing implementation.
2. State the requested behavior, observable failure, or optimization target.
   Record the model, SoC/architecture, software versions, parallel layout,
   dtype, backend, graph mode, and interacting features.
3. Find the relevant row in [the feature map](references/feature-map.md).
   Follow its source entry points into current callers and tests; paths can move.
   For graph failures, use the [graph walkthrough](references/graph-workflow.md).
4. Check the current [feature reference](../../../docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx)
   against code and [support evidence](../ascend-model-develop/references/environment-and-support.md).
   Record a missing test as a validation gap. Cite an explicit restriction
   before ruling out a configuration.

## Follow the implementation end to end

Trace configuration resolution -> capability/dispatch -> metadata and memory
ownership -> operator/communication -> result consumption -> cleanup. Record
where the feature is enabled, disabled, or rejected and why.

- Reuse shared contracts and place Ascend-specific mechanisms at their existing
  backend boundary. Check compatibility of required external operators.
- Define shapes, layouts, dtypes, padding, empty-batch behavior, and state
  transitions before changing an implementation or adding a fused operation.
- For asynchronous execution, identify the producer/consumer streams, events,
  buffer lifetimes, and rank ordering. If synchronization hides a race,
  isolate the missing dependency before proposing a fix.
- For configuration or graph changes, inspect eager, capture, and replay paths.
  Existing CUDA-named abstractions may be shared. Inspect dispatch before edits.

## Develop and isolate interactions

Start with the smallest supported configuration that exposes the contract.
Change one feature or interaction at a time. Use the feature map's discriminating
checks, then add the combinations the implementation actually affects.

If the baseline fails, start with [model debugging](../ascend-model-develop/references/model-debug.md).
Use [operator development](../ascend-kernel-develop/SKILL.md) for an isolated NPU
operator and [model performance](../ascend-model-develop/references/model-performance.md)
to check whether a change reduces serving latency or increases throughput.

## Validate and document

Apply [write-sglang-test](../write-sglang-test/SKILL.md) to meaningful regressions
and confirm that the target path executed. Validate numerical behavior before
performance. Include affected shared-path checks and relevant eager/graph,
single/multi-rank, and feature-on/off comparisons. Justify omitted dimensions.

Write the feature guide using [this template](assets/feature-guide-template.md).
Include a reproducible tuple, source/test links, failure discrimination,
limitations, and rollback/fallback behavior. Mark unrun checks explicitly.
Refresh evidence when a component version, hardware target, or contract changes.
Limit conclusions to the tested device and configuration.
