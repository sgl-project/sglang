---
name: ascend-develop-guides
description: Route an ambiguous SGLang Ascend NPU task or plan and review a change. Use for ownership, configuration, dependencies, shared backend contracts, test selection and PR evidence.
---

# Plan or review a SGLang Ascend change

Start from the user's symptom or diff. Use the checkout and artifacts already
available. When a specialist is clear, go straight to its relevant section.
[Usage examples](references/usage.md) include explicit prompts and offline checks.

| First observable problem | Follow this path | Decision to make |
| --- | --- | --- |
| New checkpoint or chip, launch failure, OOM, wrong answer, slow serving or AgentX | [Model](../ascend-model-develop/SKILL.md) | Which stage first fails or limits throughput? |
| A known switch or interaction, such as graph replay with prefix reuse | [Feature](../ascend-feature-development/SKILL.md) | Which dispatch or state transition differs? |
| Named operator, missing wheel symbol, bad output or expensive kernel in a trace | [Kernel](../ascend-kernel-develop/SKILL.md) | Does the caller, package or implementation own the fix? |
| Placement, shared code, configuration or review | [Change boundaries](references/change-boundaries.md) | Which consumers and tests can break? |

Keep the current question in scope. For a slow model, switch to kernel work
only when a trace implicates a specific operation. Carry over the original
request, exact device, resolved settings, observation and comparison target.

## Gather only missing evidence

From the SGLang root, the optional [probe](scripts/probe.py) prints local Git and
Python metadata without importing SGLang or PyTorch. Supply only available inputs.

```bash
python3 .agents/skills/ascend-develop-guides/scripts/probe.py
```

Add `--model-dir "${MODEL:?set MODEL}"` for local checkpoint metadata or `--server "${BASE:?set BASE}"`
for selected fields from an existing server. Keep client and server environments
separate. A resolved setting still needs a trace or assertion to prove dispatch.
For support questions use the [evidence levels](../ascend-model-develop/references/environment-and-support.md).

## Change and verify

- Before editing, follow the applicable [component rules](../../../.claude/rules/modify-component-must-read.md).
  Find the shared caller, NPU guard, implementation and fallback. Check the
  [boundary map](references/change-boundaries.md) for test selection and
  the [source registry](references/sources.md) when adopting an external recipe.
- Reproduce the failing input. Check the intended path and its nearest
  counterexample, such as an ineligible shape. Include affected non-NPU
  imports or behavior for shared changes. Establish correctness before timing.
- Return the finding, decisive file or artifact, check actually run and result.
  Without the target hardware, finish source and host checks and give the next
  runnable command with its pass condition. For a PR, use the relevant parts of
  the [evidence template](assets/evidence-template.md), [PR template](../../../.github/pull_request_template.md)
  and [CODEOWNERS](../../../.github/CODEOWNERS).
