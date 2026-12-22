---
name: ascend-model-develop
description: Bring up an autoregressive SGLang model on Ascend NPUs (Day 0), debug loading, execution or accuracy failures, and profile latency, memory or throughput on 910 and 950 devices. Use for PyTorch and torch_npu model work.
---

# Develop a model on Ascend

Read the [model cookbook first](../../../.claude/rules/cookbook-first.md)
and identify the [target environment and support evidence](references/environment-and-support.md).
Keep the deployment recipe and any reduced reproducer separate.

| Task | Guide and result |
| --- | --- |
| New checkpoint, new chip or first launch | [Model bring-up](references/model-bringup.md) establishes the selected implementation, a first request and an accuracy baseline. |
| Load error, crash, hang, OOM or wrong tokens | [Model debugging](references/model-debug.md) isolates the first failing rank, operation or token. |
| Correct model with a performance question | [Model performance](references/model-performance.md) tests a bottleneck hypothesis under controlled load. |

If speed and accuracy both regress, isolate the correctness failure before
accepting a faster path. For changes spanning multiple models, consult
[feature development](../ascend-feature-development/SKILL.md). Before editing
code, check [development boundaries](../ascend-develop-guides/SKILL.md).

Report commands, observed execution paths, baseline and candidate artifacts,
and untested configurations using the [evidence template](../ascend-develop-guides/assets/evidence-template.md).
Without device access, give the smallest runnable test and its acceptance
criteria. Label host-only checks separately.
