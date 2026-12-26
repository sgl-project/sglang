---
name: ascend-model-develop
description: Bring up or troubleshoot an autoregressive SGLang model on Ascend NPUs (910/950). Use for Day 0 porting, checkpoint loading, hangs, OOM, wrong tokens, accuracy drift, serving performance and AgentX replay.
---

# Develop a model on Ascend

Start at the first unmet goal. Reuse an existing server, trace or failing
request when available. Read the matching [cookbook](../../../.claude/rules/cookbook-first.md)
before deploying or benchmarking a model. Keep reduced reproductions separate
from the recommended deployment.

| User's problem | Open only the matching guide first |
| --- | --- |
| Is this model supported on my board and software stack? | [Environment and support](references/environment-and-support.md) distinguishes documented, reachable and tested paths. |
| New model or first request on a new device | [Day 0](references/model-bringup.md) traces the loader and gives a runnable Qwen3 example. |
| Failed launch, crash, hang, OOM or incorrect tokens | [Debug](references/model-debug.md) isolates the first failing rank, operation or token. Resolve accuracy regressions before accepting speedups. |
| Slow serving, memory pressure or a profiling request | [Performance](references/model-performance.md) compares one change under controlled traffic. |
| AgentX multi-turn throughput or cache reuse | [AgentX](references/agentx.md) checks the live endpoint, trace limits and session routing before replay. |

For a failure specific to a backend interaction, follow
[feature development](../ascend-feature-development/SKILL.md). For an isolated
operator, follow [kernel development](../ascend-kernel-develop/SKILL.md).
Check [development boundaries](../ascend-develop-guides/SKILL.md) before editing code.

Report the command, observed path and result, and the next discriminating
check for any unresolved issue. Use the [evidence template](../ascend-develop-guides/assets/evidence-template.md)
for a contribution. Without NPU access, trace the checkout, identify the closest
test and provide a runnable device check with its pass criteria. Keep hardware
claims limited to the exact configurations exercised.
