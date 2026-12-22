---
name: ascend-inferrsi
description: Prepare, run, or audit an InferRSI comparison for SGLang on Ascend NPUs. Use for InferRSI task files, external trial commands, frozen acceptance criteria and experiment reports.
---

# Compare SGLang configurations with InferRSI on Ascend

For a standalone profile, use [model performance](../ascend-model-develop/references/model-performance.md).
For an InferRSI comparison, start with a working, correct baseline and one
hypothesis. Check the [model cookbook](../../../docs/cookbook/) before
choosing serving flags. Check the installed version against the
[SGLang descriptor](https://github.com/InferMatrixLab/InferRSI/blob/b1677da6a31ec65bf7baa773ca6f5ec20a56e10b/src/inferrsi/resources/repo_packs/sglang.json)
and [task v1 contract](https://github.com/InferMatrixLab/InferRSI/blob/b1677da6a31ec65bf7baa773ca6f5ec20a56e10b/docs/guides/task-input.md).
The descriptor lists Ascend as unverified. The caller supplies the launcher,
workload and validator.

## Prepare the comparison

1. Record both revisions, model and tokenizer hashes, exact SoC, software stack,
   topology, launch arguments and resolved execution paths. Use the same fixed
   requests, concurrency, cache policy and warmup on both sides. Isolate devices
   and check which checkout each server actually imports. InferRSI changes the
   command's working directory, but does not switch environments or reserve NPUs.
2. Start from `inferrsi task template`. Set `optimization.framework: sglang`,
   `environment.backend: ascend`, and scenario `llm.serving` for HTTP or
   `llm.decode` for isolated decode. Keep distinct workloads in separate tasks.
   Supply the reviewed baseline SHA, metric, unit, direction, improvement target
   and quality criteria. Leave unresolved values null in a draft.
3. Provide `baseline_command` and `candidate_command` as argv lists. Each trial
   verifies the endpoint and model, warms up, measures without profiling and
   writes one JSON object to `{result}` or `INFERRSI_RESULT_PATH`. For example,
   use `metrics.latency_ms` for a positive finite value and require a boolean
   `checks.complete` derived from successful request and token counts.
   Reject partial or truncated loads. Retain raw results and clean up owned jobs.
4. Provide a separate `quality_command` that tests the candidate against a frozen
   reference and exits nonzero on a regression. The runner executes it after
   measurement from the candidate checkout. Confirm baseline quality independently.
   For model accuracy, use the [sgl-eval procedure](../../../.claude/rules/prefer-sgl-eval.md)
   with identical generation settings. Check sample counts, errors and the
   agreed score threshold even when the evaluator process exits successfully.

## Check the gate and report

Run `inferrsi task preview task.yaml --json` and inspect both `valid` and
`complete`. On the prepared host, inspect `inferrsi plan --task task.yaml`.
Check that `acceptance.reference` names a separate local, reviewed gate record,
`frozen_gate.status` is `agrees`, and baseline HEAD matches the pinned revision.
The gate compares acceptance fields only. Match the planned workload ID
to the approved inputs and check the same ID in trial artifacts.

A successful plan can still describe an unavailable backend. Inspect
`environment.device.status` (expect `available`), `selection_verified`,
`environment.repository.available` and `environment.target_python.environment`.
Match requested IDs to [Ascend discovery](https://github.com/InferMatrixLab/InferRSI/blob/b1677da6a31ec65bf7baa773ca6f5ec20a56e10b/src/inferrsi/apps/host/platforms/ascend.py)
and the actual processes. On multi-chip boards, record the mapping from
physical IDs to CANN logical IDs for each server.

For an authorized experiment, run `inferrsi run --task task.yaml --output-dir "$RUNS"`
with a fresh output location outside the compared checkouts. Inspect
`inferrsi report --run-id "$ID" --output-dir "$RUNS"`, source snapshots, raw A/B
measurements, trial checks and validation logs. Preserve the evaluator verdict
and link the evidence. Flag missing quality, mismatched devices, unstable
baselines or skipped trials as gaps. Limit conclusions to the measured workload
and device. See the [external command guide](https://github.com/InferMatrixLab/InferRSI/blob/b1677da6a31ec65bf7baa773ca6f5ec20a56e10b/docs/quickstart.md#benchmark-result-contract)
for result and lifecycle details.
