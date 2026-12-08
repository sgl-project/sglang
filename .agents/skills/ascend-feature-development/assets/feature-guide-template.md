# Ascend feature guide authoring template

Copy this structure for one concrete feature or interaction. Fill it from the
target checkout and observed runs. Omit inapplicable sections with a reason;
label unavailable evidence `not run` and support without evidence `unknown`.

## Goal and applicability

Describe the user-visible behavior, when to select this guide, and symptoms it
can distinguish. Name the implementation/algorithm, not just a marketing term.
Record author/reviewer roles, last verification date, SGLang SHA, and source
permalinks. State whether the guide is a proposed workflow or hardware-verified.

## Coverage and prerequisites

| SoC/architecture and topology | Component versions/container digest | Model/dtype | Parallelism, graph mode, interacting features | Status and evidence |
| --- | --- | --- | --- | --- |

For each row include driver/firmware, CANN, PyTorch, torch_npu, Triton Ascend,
sgl-kernel-npu, and relevant communication dependencies. Explain verified or
unsupported status with commands/artifacts or implementation constraints.
Do not infer the rest of a device family from one row.

## Integration path and contracts

Trace configuration -> capability/dispatch -> metadata/buffers -> kernel or
communication -> result/cleanup. Link current source entry points, callers,
tests, and upstream operator requirements. Define shapes/layouts/dtypes,
state transitions, ownership, stream/event/rank ordering, and fallback behavior.

## Minimal reproduction and development

Provide exact setup/launch/request commands for the verified tuple with secrets
removed, expected observations, feature-off baseline, and one change at a time.
Describe the intended code boundary and shared components requiring review.
Keep routine helpers in existing tooling; add scripts only for repeated work.

## Debugging decision table

| Observable symptom | Competing hypotheses | Discriminating evidence/check | Next action |
| --- | --- | --- | --- |

Include expected failure/unsupported behavior rather than silently falling back.
Separate environment, dispatch, numerical/state, and performance failures.

## Validation and performance

State reference outputs and tolerance rationale; boundary cases; relevant
eager/graph and single/multi-rank comparisons; and affected feature interactions.
Link tests, registration, tested SHA, and actual CI jobs. Report unavailable
hardware and unrun combinations separately. For performance, record baseline,
workload, warmup, repetitions/variance, synchronization and profiler overhead,
memory, relevant service metrics, and the critical-path evidence.

## Limitations, recovery, and maintenance

Give supported fallback/rollback steps, resource cleanup, and known limitations.
Identify which source/contract/version changes invalidate the guide and require
reverification. Link follow-up issues for missing coverage and the reference
sources whose claims were checked; do not replace evidence with a generic URL.
