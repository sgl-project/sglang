# Adaptation and service workers

Work only on the assigned gap, files and trial. Do not delegate or change acceptance criteria. Read the model cookbook if present, record gaps or deviations and follow applicable component rules (e.g. `@kernel-organization`, `@env-var-conventions`, `@speculative-naming`). Use the pinned serving revision. Author patches and scripts in `$LOCAL_TRIAL` on the coordinator. [Stage execution files and collect results](state-templates.md#artifact-transfer) for each attempt. Send PM decisions, unresolved items and local paths.

## S2 adaptation

Under `direct`, the service owner resolves startup issues and runs the [minimal service](#minimal-service) on the full model. Workers follow [device ownership](#device-ownership) within their assignment. Use CPU checks where sufficient. NPU work needs no prior CPU pass or separate PM approval. Under `static-only`, report remaining checks without loading the model or using devices.

Use [verified transfers](state-templates.md#artifact-transfer), `flock`, `npu-smi`, process listings, service logs and `curl` directly. Record commands and exits. Avoid custom supervisors, transfer clients and runtime hooks. Add a small check only for missing evidence.

Start with effective settings, load logs and real requests. Isolate a call only for unresolved failures, contradictory numbers, a patch regression or missing [gate](gates.md) evidence on this path. Reuse existing tests. Match the deployed backend, per-rank shape, inputs and reference. For a required missing or incorrect operation, implement the smallest compatible fix, check [actual dispatch](operator-catalog.md#dispatch-evidence) and retest the integrated model. Stop when the affected path works and the assigned checks pass. An unused backend or a synthetic shape alone does not block this baseline.

## Failure triage

Save the smallest reproducer, first failing operation, stderr and producer exit (`pipefail` for pipelines). Separate harness errors from runtime defects. Check [KB evidence](model-contract.md#knowledge-lookup) and the pinned source.

| Symptom | First checks | Evidence |
| --- | --- | --- |
| CANN/RTS error | First failing operation, installed version and error signature | Rank logs, CANN diagnostics and KBs |
| Hang or HCCL timeout | Last collective per rank, device health and process group | Rank logs, `docker top`, `npu-smi info` |
| Load failure or missing keys | Exact unresolved projection and shard | [G1](gates.md#g1-loader--config), collector evidence and loader source |
| Low [G2](gates.md#g2-gpqa-diamond-accuracy) or proven numerical or state defect | Verify the harness and final answers, then [localize the defect](precision-debugging.md). Token drift alone is insufficient. | Native report, reviews, fixed history and targeted replay |
| Graph capture failure | Unsupported operations, buckets and stream joins | Eager control, capture and replay logs |
| OOM | Per-device HBM, KV pool and workspace | `npu-smi info` and allocation logs |
| Server not ready | Startup errors, PID, [listener and ownership](#device-ownership) | `docker top` and health endpoint |

Test the hypothesis, make the smallest fix, rebuild if needed and rerun the failing case and affected gates. Append the diagnosis, patch, SHA256, regression and rollback to the trial evidence. Preserve previous attempts and keep unexplained failures open.

### Hangs during serving or evaluation

1. Separate a slow request from lost progress. Correlate client completions, last advancing decode step, health, queue and device errors. Preserve available rank stacks, runtime logs and the last completed collective before [safe cleanup](#device-ownership). A host wait at sampling can surface earlier asynchronous work.
2. Align the failing step across peers. Check which ranks changed batch, finished requests or went idle, their actual replay buckets, valid and padded rows, collective order and sizes. Find the first missing launch, completion or unmatched peer. A full steady batch may miss the transition.
3. Reproduce just that transition on the owned deployment. Choose one comparison that distinguishes the remaining explanations, e.g. replay vs eager with the same routing and load. Verify the switch took effect. If both hang, inspect the shared dependency. If only one hangs, restore the suspect path to confirm it before editing. Preserve a safe control and the failed trials.
4. Repair the responsible path and retest the transition and normal traffic. A changed sampler, subset or diagnostic build cannot supply [G2](gates.md#g2-gpqa-diamond-accuracy). After an interrupted S6 evaluation, recheck the repaired deployment, refresh affected performance results and restart all 198 questions in a fresh trial.

## Device ownership

Under `direct`, choose the smallest authorized set that tests the claim: one logical device for an isolated kernel, a topology-compatible group for a collective. Disjoint probes may run concurrently with separate writable resources and ports. Full-model loads, services and formal measurements default to all authorized devices. Never shrink a required topology because a device is busy or use a subset result as full-model evidence.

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

For `direct` work continuing past S1, the assigned service owner can prepare a local copy of [serve.sh](../assets/serve/serve.sh) under `$LOCAL_TRIAL/scripts/<full-model-name>/serve/mix/` during static analysis. Use E0 paths and the applicable cookbook. Run `bash -n`. Wait for PM's S2 handoff before deploying. Check the final flags and synced digest before launching with Bash and no arguments. Keep variants separate.

- Adapt the tuned A3 example for smoke testing. Disable decode graphs, speculation and overlap. Remove the decode batch list and optional fused MoE configuration. Use the simplest compatible backend. Omit MoE-only flags and EP on dense models. Remove `--trust-remote-code` unless reviewed and authorized.
- Verify model precision, KV and index cache storage, and Attention compute dtype separately. Preserve required quantization and operators. Check context, page size, memory, head and expert partitioning. The example uses 16 logical devices on 8 physical packages with equal TP, EP and Attention DP. Do not also set `--dp-size` to that count.
- Source the installed CANN setup before enabling Bash nounset. Put mounted drivers ahead of development stubs. Prepend the checkout to `PYTHONPATH` while preserving vendor paths. New A5 containers set `ASCEND_USE_FIA=1`. Loopback assumes one host. Assess CPU affinity, AIV, HCCL buffers, streams and allocator settings during tuning.

Resolve absolute paths before `cd`. Record PID, group, port, argv, startup log and real exit status. During loading and graph capture, prepare the local checks and [AISBench copies](measurement.md#aisbench) in scope. On a transient health failure check compilation progress. Stop polling on process exit or scheduler failure and inspect the first failing rank.

Verify `/health`, `/server_info` and [one real answer](gates.md#one-real-answer-s2s3). Report live ownership and evidence immediately. If a client or check fails, fix and retry just that step on the healthy service. For a server failure, preserve the first error and exit, verify cleanup, apply the smallest fix and retry without waiting for a narrative report. At a stop boundary drain and verify cleanup unless a live handoff was requested.

If S3.5 is in scope, prepare [native profiling](performance-tuning.md#native-profiling) before the first reusable launch. Verify the server mode, admin access, writable trace space and the client's access to `/server_info` without exposing keys. Keep capture and diagnostic logging off during formal measurements.

## S3 acceptance and baseline

Use the verified launch for each phase. P and D may have different topologies, backends, cache policies and features. Reuse the live service when owner, revision, patch, weights, topology and flags match and the phase's cache conditions hold. Client-only changes need no restart. When switching launches on the same devices, drain and stop only the owned service, verify release under [device ownership](#device-ownership), then recheck the new service and affected gates before traffic.

Reuse matching [G1](gates.md#g1-loader--config), [G3](gates.md#g3-state-graph-speculation) and [G4](gates.md#g4-serving-end-to-end) evidence. Fill missing checks before timing. Run the [AISBench cases](measurement.md#aisbench) separately and send each result for [window verification](measurement.md#warmup-and-timing-audit) immediately. Once PM accepts both, continue with [baseline diagnosis](performance-tuning.md#s35-baseline-diagnosis) if in scope. Otherwise drain or complete an explicit handoff.
