# Adaptation and service workers

Work only on the assigned gap, files and trial. Do not delegate or change acceptance criteria. Read the model cookbook if present, record gaps or deviations and follow applicable component rules (e.g. `@kernel-organization`, `@env-var-conventions`, `@speculative-naming`). Use the pinned serving revision. Author patches and scripts in `$LOCAL_TRIAL` on the coordinator. Stage execution files and collect results for each attempt. Send PM decisions, unresolved items and local paths.

## S2 adaptation

The service owner resolves startup issues and runs the [minimal service](#minimal-service) on the full model. Follow [device ownership](#device-ownership) within the assignment. Use CPU checks where sufficient. An authorized NPU test needs no prior CPU pass.

Use verified transfers, `flock`, `npu-smi`, process listings, service logs and `curl` directly. Record commands and exits. Avoid custom supervisors, transfer clients and runtime hooks. Add a small check only for missing evidence.

Start with effective settings, load logs and real requests. Isolate a call only for unresolved failures, contradictory numbers, a patch regression or missing gate evidence on this path. Reuse existing tests. Match the deployed backend, per-rank shape, inputs and reference. For a required missing or incorrect operation, implement the smallest compatible fix, check actual dispatch and retest the integrated model. Stop when the affected path works and the assigned checks pass. An unused backend or a synthetic shape alone does not block this baseline.

## Device ownership

Choose authorized devices to match the test: one logical device for an isolated kernel, a topology-compatible group for a collective. Disjoint probes may run concurrently with separate writable resources and ports. Full-model loads, services and formal measurements default to all authorized devices. Never shrink a required topology because a device is busy or use a subset result as full-model evidence.

In the verified target container, all cooperating workers use the same `$REMOTE_RUN` for locks, one per **original logical device ID**. These locks only coordinate that run. Check for other jobs independently and wait if ownership is unclear. Full jobs take the same per-ID locks. Set `ids` to unique authorized IDs in ascending order and `job` to the command that checks occupancy and runs the foreground test. Use Bash arrays.

```bash
[[ ${REMOTE_RUN:-} == /* && -d $REMOTE_RUN ]] && ((${#ids[@]} && ${#job[@]})) || exit 2
locks=()
for id in "${ids[@]}"; do
    [[ $id =~ ^(0|[1-9][0-9]*)$ ]] || exit 2
    locks+=(flock -n -E 75 "$REMOTE_RUN/npu-$id.lock")
done
"${locks[@]}" "${job[@]}"
```

Reserve exit 75 for lock contention; record job start and its real exit separately. If any lock fails the command unwinds without launching the job or holding a partial set. Never unlink lock files. Retry after release or pick an equivalent free set for a flexible probe. Escalate unresolved conflicts to PM with the pending test and evidence.

Under lock, recheck identity, mounts, code, selected devices and memory using strict SSH, native Docker by ID and `npu-smi info`. Check the listener in the service network namespace with `ss -ltnp` or `/proc/net/tcp{,6}`. The host view applies only to host networking. Do not treat a missing `ss` as a failed service, a free port or a reason to rebind one. Restrict visibility to the chosen IDs for the job process only, before runtime initialization (e.g. `ASCEND_RT_VISIBLE_DEVICES` where supported). Verify the effective mapping and record IDs, ranks and PID. If isolation is uncertain, do not launch concurrently. Do not preempt or reset. Keep locks through job exit, not just SSH submission. Reconcile live processes before retry or transfer; hand over a service only with explicit acknowledgement of its container, PID, process group, port, logs and trial.

## Minimal service

For an authorized S2 launch, the service owner can copy `$SKILL/assets/serve/serve.sh` into `$LOCAL_TRIAL/scripts/<full-model-name>/serve/mix/` during S1 and edit the trial copy. Use E0 paths and the applicable cookbook. Run `bash -n`. Wait for PM's S2 handoff before deploying. Check the final flags and synced digest before launching with Bash and no arguments. Keep variants separate.

- Adapt the tuned A3 example for smoke testing. Disable decode graphs, speculation and overlap. Remove the decode batch list and optional fused MoE configuration. Use the simplest compatible backend. Omit MoE-only flags and EP on dense models. Remove `--trust-remote-code` unless reviewed and authorized.
- Verify model precision, KV and index cache storage, and Attention compute dtype separately. Preserve required quantization and operators. Check context, page size, memory, head and expert partitioning. The example uses 16 logical devices on 8 physical packages with equal TP, EP and Attention DP. Do not also set `--dp-size` to that count.
- Source the installed CANN setup before enabling Bash nounset. Put mounted drivers ahead of development stubs. Prepend the checkout to `PYTHONPATH` while preserving vendor paths. New A5 containers set `ASCEND_USE_FIA=1`. Loopback assumes one host. Assess CPU affinity, AIV, HCCL buffers, streams and allocator settings during tuning.

Resolve absolute paths before `cd`. Record PID, group, port, argv, startup log and real exit status. During loading and graph capture, prepare the local checks and AISBench copies in scope. On a transient health failure check compilation progress. Stop polling on process exit or scheduler failure and inspect the first failing rank.

Verify `/health`, `/server_info` and one real answer. Report live ownership and evidence immediately. If a client or check fails, fix and retry just that step on the healthy service. For a server failure, preserve the first error and exit, verify cleanup, apply the smallest fix and retry without waiting for a narrative report. At a stop boundary drain and verify cleanup unless a live handoff was requested.

If S3.5 is in scope, prepare native profiling before the first reusable launch. Verify the server mode, admin access, writable trace space and the client's access to `/server_info` without exposing keys. Keep capture and diagnostic logging off during formal measurements.

## S3 acceptance and baseline

Use the verified launch for each phase. P and D may have different topologies, backends, cache policies and features. Reuse the live service when owner, revision, patch, weights, topology and flags match and the phase's cache conditions hold. Client-only changes need no restart. When switching launches on the same devices, drain and stop only the owned service, verify release under [device ownership](#device-ownership), then recheck the new service and affected gates before traffic.

Reuse matching G1, G3 and G4 evidence. Fill missing checks before timing. Run the AISBench cases separately and send each result for window verification immediately. For a continuing service, retain its owner, port, process group and lock records.
