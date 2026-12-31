# Ascend contribution evidence

Copy the relevant sections into the PR or its linked report. Replace each
instruction with observed facts; use `not run: reason` for unavailable checks
and `not applicable: reason` when a section does not apply.

## Problem and change

- Trigger and observable behavior before/after:
- Repository, base/head SHA, local modifications:
- Changed components and dispatch path:
- Shared-contract changes and why local extension was insufficient:
- Applicable repository rules and current CODEOWNERS:

## Reproduction tuple

- Model/tokenizer revision, weights, dtype/quantization, input shapes:
- SoC/product and architecture identifier; device/Die counts and topology:
- Host architecture/OS; driver and firmware:
- CANN, PyTorch, torch_npu, Triton Ascend:
- sgl-kernel-npu release/SHA; other relevant communication/compiler packages:
- Container tag and digest; SGLang commit:
- Launch command, selected backend, environment overrides with secrets removed:
- TP/DP/EP/PP/CP, graph mode, cache/speculation settings relevant to the change:

## Correctness and regression

| Check | Exact command/configuration | Baseline | Candidate | Result/artifact |
| --- | --- | --- | --- | --- |
| Relevant operator or unit contract | | | | |
| Model/task accuracy | | | | |
| Eager/graph and state reuse, when affected | | | | |
| Shared import/dispatch and affected non-NPU behavior | | | | |

State reference/oracle, sample count, tolerances and rationale. Record evidence
that the intended backend actually ran. List untested combinations separately.

## Performance, when affected

Record workload/input-output distributions, concurrency or request rate, warmup,
repetitions, cache/graph state, device synchronization/timing method, and profiler
overhead. Compare equivalent baselines and report variance, TTFT/TPOT/throughput
as applicable, memory, and a trace locating the changed critical path.

## Dependencies and review

- External operator PR/release and installed symbol/contract verification:
- pre-commit and CI run links, tested SHA, selected jobs, skipped checks:
- Known limitations, unrun checks, owner/next action for additional validation:
- Feature fallback or rollback procedure, if behavior is changed:
