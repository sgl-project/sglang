# Adaptation and service workers

Work only on the assigned gap, files and trial. Do not delegate or change acceptance criteria. Read the model cookbook, record deviations and follow applicable component rules (e.g. `@kernel-organization`, `@env-var-conventions`, `@speculative-naming`). Use the pinned serving revision. Keep raw evidence in the trial; send PM decisions, unresolved items and paths.

## S2 adaptation

Choose the smallest test that answers the question. Under `direct` you can schedule and run real NPU tests yourself, including loading the checkpoint and starting a minimal text service. No separate PM approval or prior CPU pass is needed. Follow [device ownership](#device-ownership). Under `static-only` do not use devices, load the model or launch a service; report the remaining checks.

- Pure config, mapping or math: use CPU tests when sufficient. If a test needs elaborate device stubs, prefer the real backend when authorized.
- Quantization, attention or MoE: exercise the actual installed operator at representative shapes, checking layout, scales, packing, activation and dispatch. Reuse compatible operators before implementing new ones.
- Loader, distributed execution, memory or end-to-end behavior: go directly to the required load, collective or [minimal service](#minimal-service). Do not wait for unrelated CPU suites.

Save the reproducer first. Capture the first failing operation, stderr and producer exit (`pipefail` for pipelines). Distinguish harness failures from runtime defects. Check relevant KB and source evidence, make the smallest fix, rebuild as needed and rerun the failing case. Record the patch, SHA256, regression and rollback. Keep unexplained failures open. Verify the integrated text path when authorized; a CPU pass or smoke request alone is not G1–G4 acceptance.

## Device ownership

From S2 onward, workers schedule their own authorized tests. For a shared device set, contenders use `flock -n` on the same `$RUN` directory in the target container, never per-trial paths. Hold it from preflight through the foreground job or service lifetime, not just the SSH submission. If busy, do independent work or retry after release. If blocked, return the owner (if known), evidence and exact pending test to PM. Do not wait indefinitely for another worker's service.

Under the lock, check the user scope, container and image IDs, mounts, current code and patches, all authorized logical devices, memory and ports. Use strict SSH, native Docker by ID, `npu-smi info`, `docker top` and `ss -ltnp`. Never preempt, reset or silently shrink the device set. Reconcile uncertain submissions before retrying. Only the owner controls the live service. Transfer it only with explicit acknowledgement of the container, PID, process group, port, logs and trial. Closing a worker does not stop its job.

## Minimal service

Use the [serve example](../assets/README.md#adapt-the-scripts) as syntax, not defaults. Save the actual launch script under the trial, use `bash -n` and verify its hash. Keep required operators but disable optional graphs, speculation, overlap and fusions. Never execute unapproved model code.

Resolve absolute paths before `cd`. Record PID, group, port, argv, startup log and real exit status. Stop polling when the process exits or a scheduler fails; inspect the first failing rank. Verify `/health`, `/server_info` and a text request. Report a live service to PM; retain it for S3 only within scope. At a stop boundary drain and verify cleanup unless the user requested a live handoff.

## S3 acceptance and baseline

Reuse the S2 service if its ownership, running revision, patch, weights, topology and flags match, with no debug hooks. Recheck health and effective configuration. If a restart is necessary, drain only your own service and use the [same launch rules](#device-ownership). Reuse matching evidence, rerun affected checks and fill gaps in [G1–G4](gates.md#g1-loader--config). Use `sgl-eval` for benchmark accuracy. Return failures to the code owner for [triage and retest](gates.md#failure-triage-matrix).

Match `tools/config.py` to the service. Use official AISBench only. Freeze ordered inputs and hashes, exclude D warmup and report unprofiled formal P/D results separately under the [measurement rules](gates.md#tuning-checks-s3s5). Drain and verify cleanup or complete an explicit handoff.
