# Adaptation and service workers

Work only on the assigned gap, files and trial. Do not delegate or change acceptance criteria. Read the model cookbook, record deviations and follow applicable component rules (e.g. `@kernel-organization`, `@env-var-conventions`, `@speculative-naming`). Use the pinned serving revision. Keep raw evidence in the trial; send PM decisions, unresolved items and paths.

## S2 adaptation

Choose the smallest test that answers the question. Under `direct` you can schedule and run real NPU tests yourself, including loading the checkpoint and starting a minimal text service. No separate PM approval or prior CPU pass is needed. Follow [device ownership](#device-ownership). Under `static-only` do not use devices, load the model or launch a service; report the remaining checks.

- Pure config, mapping or math: use CPU tests when sufficient. If a test needs elaborate device stubs, prefer the real backend when authorized.
- Quantization, attention or MoE: exercise the actual installed operator at representative shapes, checking layout, scales, packing, activation and dispatch. Reuse compatible operators before implementing new ones.
- Loader, distributed execution, memory or end-to-end behavior: go directly to the required load, collective or [minimal service](#minimal-service). Do not wait for unrelated CPU suites.

For a demonstrated defect or valid low GPQA score use [precision debugging](precision-debugging.md). Token drift alone is not a defect. Save the reproducer first. Capture the first failing operation, stderr and producer exit (`pipefail` for pipelines). Distinguish harness failures from runtime defects. Check relevant KB and source evidence, make the smallest fix, rebuild as needed and rerun the failing case. Record the patch, SHA256, regression and rollback. Keep unexplained failures open. Verify the integrated text path when authorized; a CPU pass or smoke request alone is not G1–G4 acceptance.

## Device ownership

Under `direct`, choose the smallest authorized set that tests the claim: one logical device for an isolated kernel, a topology-compatible group for a collective. Disjoint probes may run concurrently with separate writable resources and ports. Full-model loads, services and formal measurements default to all authorized devices. Never shrink a required topology because a device is busy or use a subset result as full-model evidence.

In the verified target container, use one shared lock per **original logical device ID**, not a physical package, process-local rank, trial or entire run. Full jobs take the same per-ID locks. Set `ids` to authorized IDs in ascending order and `job` to the command that checks occupancy and runs the foreground test. Use Bash arrays:

```bash
[[ ${RUN:-} == /* && -d $RUN ]] && ((${#ids[@]} && ${#job[@]})) || exit 2
locks=()
for id in "${ids[@]}"; do
    [[ $id =~ ^(0|[1-9][0-9]*)$ ]] || exit 2
    locks+=(flock -n -E 75 "$RUN/npu-$id.lock")
done
"${locks[@]}" "${job[@]}"
```

Reserve exit 75 for lock contention; record job start and its real exit separately. If any lock fails the command unwinds without launching the job or holding a partial set. Never unlink lock files. Retry after release or pick an equivalent free set for a flexible probe. Escalate unresolved conflicts to PM with the pending test and evidence.

Locks cover cooperating workers only. Under lock recheck the container, image, mounts, code, selected devices, memory and ports via strict SSH, Docker by ID, `npu-smi info` and `ss -ltnp`. Restrict visibility to the chosen IDs for the job process only, before runtime initialization (e.g. `ASCEND_RT_VISIBLE_DEVICES` where supported). Verify the effective mapping and record IDs, ranks and PID. If isolation is uncertain, do not launch concurrently. Do not preempt or reset. Keep locks through job exit, not just SSH submission. Reconcile live processes before retry or transfer; hand over a service only with explicit acknowledgement of its container, PID, process group, port, logs and trial.

## Minimal service

Use the [serve example](../assets/README.md#adapt-the-scripts) as syntax, not defaults. Save the actual launch script under the trial, use `bash -n` and verify its hash. Keep required operators but disable optional graphs, speculation, overlap and fusions. Never execute unapproved model code.

Resolve absolute paths before `cd`. Record PID, group, port, argv, startup log and real exit status. Stop polling when the process exits or a scheduler fails; inspect the first failing rank. Verify `/health`, `/server_info` and a text request. Report a live service to PM; retain it for S3 only within scope. At a stop boundary drain and verify cleanup unless the user requested a live handoff.

## S3 acceptance and baseline

Reuse the S2 service if its ownership, running revision, patch, weights, topology and flags match, with no debug hooks. Recheck health and effective configuration. If a restart is necessary, drain only your own service and use the [same launch rules](#device-ownership). Reuse matching evidence, rerun affected checks and fill gaps in [G1–G4](gates.md#g1-loader--config). For accuracy only run [EvalScope GPQA-Diamond](gates.md#g2-gpqa-diamond-accuracy) with the [evaluation example](../assets/eval/eval_gpqa.sh) in the runtime E0 selected. Verify the model-specific thinking switch and final answer before submitting all 198 questions. Return failures to the code owner for [triage and retest](gates.md#failure-triage-matrix).

For performance, match `tools/config.py` to the service. Use official AISBench only. Freeze ordered inputs and hashes, exclude D warmup and report unprofiled formal P/D results separately under the [measurement rules](gates.md#tuning-checks-s3s5). Drain and verify cleanup or complete an explicit handoff.
