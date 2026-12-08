---
name: ascend-feature-development
description: Develop, adapt, or debug a SGLang inference feature on Ascend NPU, including graph execution, attention/cache, quantization, MoE communication, disaggregation, speculation, context parallelism, and LoRA. Use for feature integration and interactions after basic model bring-up.
---

# Develop Ascend inference features

Produce a feature change with a traced integration path, tested behavioral
contract, and explicit coverage. This framework supplies development workflows;
it is not a claim that every listed feature works on every Ascend device.

## Establish the feature contract

1. Read [ascend-contribution](../ascend-contribution/SKILL.md) and the component
   rules it links. Identify the current checkout and existing implementation.
2. State the requested behavior, observable failure, or optimization target.
   Record the model, SoC/architecture, software versions, parallel layout,
   dtype, backend, graph mode, and interacting features.
3. Find the relevant row in [the feature map](references/feature-map.md).
   Follow its source entry points into current callers and tests; paths can move.
   For graph failures, use the [graph walkthrough](references/graph-workflow.md).
4. Check the current [feature reference](../../../docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx)
   against code and available evidence. Classify the exact tuple as verified,
   unsupported with a cited reason, or unknown. Absence of a test means unknown.

## Follow the implementation end to end

Trace configuration resolution -> capability/dispatch -> metadata and memory
ownership -> operator/communication -> result consumption -> cleanup. Record
where the feature is enabled, disabled, or rejected and why.

- Reuse shared contracts and place Ascend-specific mechanisms at their existing
  backend boundary. Check compatibility of required external operators.
- Define shapes, layouts, dtypes, padding, empty-batch behavior, and state
  transitions before changing an implementation or adding a fused operation.
- For asynchronous execution, identify the producer/consumer streams, events,
  buffer lifetimes, and rank ordering. A synchronization that hides a race is
  diagnostic evidence, not automatically the final fix.
- For configuration or graph changes, inspect eager, capture, and replay paths.
  Existing CUDA-named abstractions may be shared; inspect dispatch before edits.

## Develop and isolate interactions

Start with the smallest supported configuration that exposes the contract.
Change one feature or interaction at a time. Use the feature map's discriminating
checks, then add the combinations the implementation actually affects.

Use [ascend-model-bringup](../ascend-model-bringup/SKILL.md) if the baseline model
cannot run correctly. Use [ascend-performance-debug](../ascend-performance-debug/SKILL.md)
to test a bottleneck hypothesis; do not infer a gain from fewer launches alone.

## Validate and document

Apply [write-sglang-test](../write-sglang-test/SKILL.md) to meaningful regressions
and confirm that the target path executed. Validate numerical behavior before
performance. Include affected shared-path checks and relevant eager/graph,
single/multi-rank, and feature-on/off comparisons; justify omitted dimensions.

Write the feature guide using [this template](assets/feature-guide-template.md).
Include a reproducible tuple, source/test links, failure discrimination,
limitations, and rollback/fallback behavior. Mark unrun checks explicitly.
Refresh evidence when a component version, hardware target, or contract changes;
do not generalize a single result into family-wide 910 or 950 support.
