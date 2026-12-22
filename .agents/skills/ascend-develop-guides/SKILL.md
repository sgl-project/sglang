---
name: ascend-develop-guides
description: Plan or review SGLang Ascend NPU changes. Use for code placement, shared runtime contracts, dependency boundaries, test selection and contribution evidence.
---

# Plan and review Ascend changes

Record the target checkout, revision and local changes. Identify the actual NPU
dispatch point, callers, implementation and nearest tests. Read the applicable
[component rules](../../../.claude/rules/modify-component-must-read.md) and
[contribution guide](../../../docs/docs/developer_guide/contribution_guide.mdx).
Use the [boundary map](references/change-boundaries.md) to decide where a fix
belongs and which other backends need regression coverage.

## Choose the workflow for the reported symptom

| Task | Start here |
| --- | --- |
| Day 0 model adaptation, load failure, accuracy, crash, OOM or serving performance | [Model development](../ascend-model-develop/SKILL.md) |
| Implement a backend feature or isolate a feature interaction, including graph replay or cache reuse | [Feature development](../ascend-feature-development/SKILL.md) |
| A specific sgl-kernel-npu operator, wheel compatibility, operator tests or device time | [Operator development](../ascend-kernel-develop/SKILL.md) |
| Prepare or assess an InferRSI optimization experiment on Ascend | [InferRSI](../ascend-inferrsi/SKILL.md) |

Follow the relevant path only. For example, start a TTFT investigation in the
model workflow. Move to the operator workflow if a trace implicates a specific
kernel. Use the [source registry](references/sources.md) when adopting an
external technique.

## Check the change

- Keep NPU mechanisms behind existing backend interfaces. Preserve non-NPU
  imports, feature-off behavior, and shared tensor and scheduling contracts.
  Explain which consumers require any shared change.
- Apply [large-class-style](../large-class-style/SKILL.md) to frozen files.
  ModelRunner can wire and delegate to an NPU component. Implement the device
  algorithm and stream dependencies in the component that owns the state.
- Follow [runtime configuration](../sglang-runtime-context/SKILL.md) for
  resolution and runtime state, [environment conventions](../env-var-conventions/SKILL.md)
  for environment variables and [kernel organization](../kernel-organization/SKILL.md)
  for in-tree kernels. For external operators check the [NPU release workflow](../../../docs/docs/hardware-platforms/ascend-npus/development/contribution_guide.mdx).
- Use [test conventions](../write-sglang-test/SKILL.md) and the [test guide](../../../test/README.md).
  Reproduce the observable failure, exercise the intended dispatch and its
  fallback, and verify correctness before measuring performance. For a shared
  change include affected non-NPU paths and import checks without torch_npu.

## Report evidence

Use the [evidence template](assets/evidence-template.md) for the relevant checks.
Scope each result to its [device, software and execution settings](../ascend-model-develop/references/environment-and-support.md).
Record skipped and unavailable runs separately, with the commands needed to
close gaps. Check the [CI guide](../ci-workflow-guide/SKILL.md), [PR template](../../../.github/pull_request_template.md)
and [CODEOWNERS](../../../.github/CODEOWNERS) when preparing a contribution.
