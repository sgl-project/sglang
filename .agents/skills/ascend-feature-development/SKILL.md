---
name: ascend-feature-development
description: Implement or debug SGLang runtime features on Ascend NPUs. Use for graph replay, prefix reuse, attention, quantization, MoE and HCCL, prefill/decode disaggregation, speculative decoding, context parallelism or LoRA, especially failures triggered by a feature switch.
---

# Develop an Ascend runtime feature

Start at the first behavior that changes. Pick one path.

| Observation or task | First action |
| --- | --- |
| Eager works but replay fails, or a graph flag seems ineffective | [Compare resolved settings and trace one served forward](references/graph-workflow.md). |
| Repeated prompts miss the cache, or outputs drift after a hit | [Check page alignment, routing and namespace isolation](references/prefix-reuse.md). |
| Implement a feature or diagnose another interaction | [Find the owning code and the check that separates likely causes](references/feature-map.md). |
| A model fails even with the feature off | [Localize the baseline failure](../ascend-model-develop/references/model-debug.md) before attributing it to the feature. |

## Trace and change the owning path

- For a running service, the optional [probe](../ascend-develop-guides/scripts/probe.py)
  reads selected configuration fields. Run from the repository root with the
  service origin, e.g. `python3 .agents/skills/ascend-develop-guides/scripts/probe.py --server "${BASE:?set BASE}"`.
  Compare the resolved values with the actual decision on the affected rank.
- Without a device, trace the launch option through resolution, its eligibility
  guard, the selected implementation and fallback. Find an existing test for
  each changed branch. Compare [documented support](../../../docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx)
  with [available evidence](../ascend-model-develop/references/environment-and-support.md).
  Missing coverage leaves the configuration unknown.
- Before editing, follow [development boundaries](../ascend-develop-guides/SKILL.md).
  Keep shared tensor and scheduling contracts intact. Check who owns the
  metadata, writes and reads the buffers and releases them on cancellation.
  If synchronization masks a failure, trace the producer and consumer streams
  and events. For a failing isolated operator use [kernel development](../ascend-kernel-develop/SKILL.md).

## Prove the change

Reproduce with a fixed input and one feature toggle. For two interacting
features, compare each alone and both together against the same control where
supported. Check the eligible path and a boundary that forces fallback or
rejection. Add a [regression test](../write-sglang-test/SKILL.md) for the observed failure.

Return the first differing branch, observed versus expected behavior, test
commands and results, and any unrun device check. For a performance claim,
[measure serving impact](../ascend-model-develop/references/model-performance.md)
after checking correctness. Use the [feature template](assets/feature-guide-template.md)
when writing a reusable guide.
