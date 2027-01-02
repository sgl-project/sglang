# Runtime debugging

Start with two questions: **What should have happened? Where did observation first depart from that expectation?** Preserve the scene, then follow the relevant branch. Do not cycle through switches. If the evidence already identifies a missing dependency or conflicting setting, verify the actual environment, fix it and retest directly.

## Failure triage

| Earliest confirmed symptom | Start here | Avoid starting with |
| --- | --- | --- |
| Import failure, interrupted load or no listener | [Startup and loading](#startup-and-loading) | Reinstalling the stack or changing images |
| Allocation failure or one process disappears first | [Memory and process exits](#memory-and-process-exits) | Treating exit 137 as proof of device OOM |
| CANN, AI Core, AI Vector or AICPU error | [First device error](#first-device-error) | Patching the synchronization call that reported it |
| Client timeout or no progress without a clear error | [Locate the stall](#locate-the-stall) | Restarting immediately or starting a long profile |
| Multiple ranks waiting or a collective timeout | [Communication and scheduling](#communication-and-scheduling) | Raising timeouts or blaming the link |
| Stuck during capture or failing only on replay | [Graph capture and replay](#graph-capture-and-replay) | Applying capture diagnostics to replay |
| Failure depends on input, time in service or a batch transition | [Test competing explanations](#test-competing-explanations) | Inferring a threshold from the last printed value |

If requests still complete slowly, check for a stalled request or replica first. Route a pure performance miss back to performance diagnosis. For completed runs with numerical or state defects, preserve the same request history for precision debugging. Token differences or a missed target alone do not establish a runtime hang.

### Preserve evidence before restart

1. **Save what will disappear.** Mark the log interval around the first symptom, time and time zone. Verify the container, service PID and process group, listener, in-flight requests, locks, rank liveness, last progress and available stacks. Do not delay necessary safety action for optional evidence. Act only on owned jobs. Reconcile the old job before retrying.
2. **Separate outcomes.** Capture stderr and actual producer exits for the client, server, failing ranks and launcher. Use `pipefail` for pipelines. An SSH disconnect, successful wrapper, client timeout or teardown signal alone cannot establish the inference outcome. Record live work as such and missing exits as unknown.
3. **Freeze the trigger.** Link the revisions, patches, launcher, actual imports, device mapping, topology, precision, request settings and prior cache state. Index only this trial's evidence in `$LOCAL_TRIAL`. Keep private requests, dumps and full logs in approved storage, not in the handoff. Use fresh trials for diagnostics.
4. **Reconstruct execution order.** Map requests and scheduled batches to ranks, PIDs and logical devices. Estimate clock offsets or align on shared events without changing host clocks. Order the last confirmed completions, first anomaly and later alarms by dependency. The earliest printed error is a lead, not necessarily the cause.

[Look up the failure](#where-to-look) using the first error and execution phase. If there is no error, identify the first unmet dependency and search for that instead.

## Startup and loading

Start with the first failing process. Distinguish loading in progress, process exit and a healthy service reached through the wrong endpoint. The parent's final traceback may be secondary.

| Last successful boundary | Next check |
| --- | --- |
| Only the wrapper started | Check working directory, interpreter, actual command execution, redirection and locks. A lock conflict can prevent launch entirely. |
| Python started but imports failed | Match the service container, interpreter, user and launch environment. Distinguish a missing package, a shadowed copy and an incompatible binary interface. Compare resolved paths and versions before adding a missing dependency. |
| Imports succeeded but the process group is not ready | Find the first rank that failed to join. Check visibility, device mapping, group membership, rendezvous and earlier exceptions. If initialization rejects a split, read the guard and downstream layout requirements before changing anything. Do not just delete the assertion. |
| Model constructed but weights failed to load | Trace the first unresolved key to its shard, target layer, merged projection, partition dimension and quantization scales. Compare global shape with the slice expected on this rank. Distinguish permitted exclusions from required weights. |
| Weights loaded but service not ready | Separate first forward, compilation, warmup, capture and listening. Check the actual listener and network namespace. If the service works, repair only the failing client or check. |

**Example:** A layer rejects a parallel configuration. Map which ranks own the input rows, which rows the next layer needs and which exchange should deliver them. If the exchange is missing, another topology provides a new control, not support for the rejected combination. After implementation, verify row order, counts and results with uneven batches and idle participants.

## Memory and process exits

- **Who failed first?** Separate host allocation, container limits, device HBM, on-chip storage and disk space. Record the first allocation error, requested and available amounts, units, PID and phase. Where authorized, compare memory event deltas for the same container. External termination or cleanup can also produce exit 137.
- **Which allocation?** Check temporary weight copies and sharding during load, KV and communication reserves during warmup, buckets and shared pools during capture, and actual concurrency, workspace and longest batch during execution. Compare peaks on the failing rank and equivalent healthy peers. Free memory after teardown is not the failure-time budget.
- **Capacity or accumulation?** Compare the first run on a fresh service with repeated identical shapes after drain. Separate live allocations from allocator reserves and reusable caches. Identify what still owns an unused object before calling it a leak. Do not clear shared caches to manufacture a pass.
- **How to verify?** If the error quantifies a shortfall, vary only that budget or chunking, predict which peak should fall and repeat the same batch. For a compile-time on-chip buffer overflow, check per-core tiling and temporaries rather than shrinking the global KV pool. Lowering the business load is diagnostic only.

## First device error

### Trace a plog entry to the actual call

1. Find CANN process logs for the failing rank's PID. A common location is `$HOME/ascend/log/debug/plog/`. Check actual service logging, `ASCEND_PROCESS_LOG_PATH`, stderr and rotated files. Match host and container PIDs, time range and device mapping. Do not attribute the first error in a shared home directory to this job.
2. Look for failed tasks, allocations or device exceptions before correlating later synchronization errors, HCCL timeouts and watchdogs. Retain device, PID, stream ID, task ID, kernel, extended error and program or rollover identifiers where present. IDs can recur across devices, processes, streams or iterations. Never join on task ID alone.
3. Match actual dispatch, input shape, dtype, layout, tiling and source call in the same interval. One call can issue several tasks and one kernel can fuse several operations. If the mapping is missing, report only the verified device task and unresolved interval.

Run this read-only example on the target with `PLOG` set to one verified, owned log. It prints only line numbers and matching markers. Inspect neighboring lines in the private original. No match means check coverage, not a clean bill of health.

```bash
(
  set -eu
  : "${PLOG:?}"
  [[ $PLOG = /* && -f $PLOG && ! -L $PLOG && -r $PLOG ]] || exit 2
  LC_ALL=C grep -inEo 'Task run failed|fault kernel_name|aicore error|aivec error|aicpu error|extend info|ErrCode=[0-9]+|EL0004|EI000[26]|HCCL_E_TIMEOUT|watchdog timeout' -- "$PLOG" || {
    rc=$?
    if (( rc != 1 )); then exit "$rc"; fi
    printf '%s\n' 'No matching marker; check PID, log coverage and rotation.'
  }
)
```

**Example:** For the same process, device, stream and task, `Task run failed` precedes `fault kernel_name` and finally an `rtStreamSynchronize` error. Inspect that task's inputs and upstream writes before changing the synchronization API. If only the sync error is available, do not guess the kernel. `EZ9999` can be a wrapper, and a base `error code = 0` does not clear the extended error fields.

### When to gather more evidence

Prefer existing logs, watchdog output and authorized official tools. Explain the question, scope, overhead and cleanup and obtain approval before adding tools, dumps or instrumentation. Do not start collection without job isolation, disk headroom and a verified stop condition.

| Question | Method | Evidence and limits |
| --- | --- | --- |
| Which thread is waiting for what? | Compare available per-rank stacks. On supported Ascend EP systems check the installed help and process scope for `asys collect -r=stacktrace`. | Repeated stacks identify a stable wait site, not the faulty kernel. Do not export the same process concurrently or collect the entire host by default. |
| Which task raised a device exception? | Match `dfx/log/host/cann`, `dfx/data-dump` and the operator's `.o` and `.json` from this failure. Where supported, point `asys analyze -r=aicore_error` at the existing input or use `msaicerr`. | Keep fresh output separate from input. Check the task, instruction location and corrected details in `info.txt`. Check `debug_info.txt` for missing inputs or unsupported analysis. Never substitute another build's artifacts. |
| Which dependency stopped advancing? | Establish expected events from a healthy official timeline. If the trigger is predictable, take a short diagnostic capture around the transition. Verify ranks, streams, complete steps and export coverage. | A hang may prevent stop and export. The last visible kernel in a truncated trace is not necessarily at fault. Do not build a replacement collector. |

## Locate the stall

Preserve the scene first. Compare successive observations spanning a normal work cycle, reusing existing records. Compare the affected request with others to distinguish a single request, a replica, a communication group or the whole service. Account for slow compilation, loading and generation. There is no universal hang duration.

### Follow a request to the wait

| Ask in order | Evidence and next action |
| --- | --- |
| Did the request arrive? | Match client send, server receipt and actual route. If absent check endpoint, authentication and connection. If the server returned a result, check stream termination, parsing, timeouts or the scorer. |
| Which batch admitted it? | Align queueing, admission, chunks, preemption and cancellation. If other requests advance while this one queues, check capacity and scheduling before investigating kernels. |
| Which ranks should be active? | Match phase, group, valid and padded rows, idle participation and fallback. Identify logging ranks first. A silent non-logging rank is not evidence of nonparticipation. |
| Did the host submit work? Did the device finish? | Compare scheduling, model entry, submission, device completion and result consumption. Before submission check locks, queues or preparation. After submission follow the event, producer or peer being awaited. A host sync stack alone leaves both explanations open. |
| Device done but no reply? | Check completion events, output copy, sampling, result processing, detokenization and delivery. With overlap, the submitted batch and the batch awaiting results can differ. |

**Read the metric producer.** In some SGLang revisions `Decode batch` prints periodically on selected ranks and `#token` reports pool usage, not one request's length. `forward_ct` can advance on batch entry, before device completion. `/health` may return directly and a generation check may pass on traffic from other requests. Never count exact replays from log lines, streaming chunks or health status. Diagnostic requests can change the batch and must stay outside formal timing.

### Communication and scheduling

Align **operation sequence within one group**. Different DP replicas need not serve the same requests. Do not align independent logs by line number. Find the last common success and compare the next step. Use the existing trial notes; only disputed steps need a per-rank comparison.

| Example: exchange k in one group | Local state | Last evidence | Next check |
| --- | --- | --- | --- |
| Rank A | Requests remain | Submitted exchange, completion unknown | Did B issue the matching operation? |
| Rank B | Last request just finished | Entered idle branch, no exchange record | Check coverage, then whether this branch must participate. |

- **One peer exited first.** Check preceding OOM, illegal access, exception or external termination. Communication timeouts on surviving ranks can be secondary. A longer timeout cannot restore a missing peer.
- **Participation diverged.** Trace the first different branch: early return on an empty batch, missing placeholder forward or local eager fallback. Compare a steady full batch with staggered completions and refill. Verify group membership and operation semantics before requiring idle participation.
- **All participated.** Compare operation, dtype, required sizes and send/receive pairs. Check compatible counts for AllReduce. For variable All-to-All compare each sender's split with the receiver's matching split, not total rows across ranks. Trace late arrivals upstream. If matching peers arrive but do not complete, inspect stream dependencies, communication buffers and the actual transport.
- **Link suspected.** Separate group setup timeouts from waits for execution notifications. Check the release-specific meanings and peers for `EI0006` and `EI0002`. Establish the real device mapping and HCCS or RoCE path before seeking authorized link evidence. One healthy snapshot is inconclusive, and NIC health does not clear an on-node interconnect.

### Graph capture and replay

Distinguish compilation, warmup, capture, first replay, subsequent replay and output consumption. A **bucket** is a graph captured for a particular shape. A live batch may be padded to a larger bucket or fall back. Verify actual backend and dispatch rather than relying on launch flags.

| Failing interval | Comparison and interpretation |
| --- | --- |
| Before capture | Verify warmup and preceding synchronization across ranks. For a pre-capture barrier wait, find the missing participant. |
| During capture | Use available boundaries to narrow the host call that did not return. Check implicit host synchronization, unsupported operations and switches to uncaptured streams. Do not insert a device sync inside capture. |
| First replay | Compare capture inputs with the first live batch: graph key, layout, refreshed inputs, valid lengths, outputs and workspace. Check for capture-time placeholders. |
| Later replay | Compare adjacent good and bad steps, especially bucket changes, completions, page reuse and row reassignment. Did the previous read finish? Is the new write visible? Do the update and event wait refer to the same iteration? |
| Mixed replay and eager | Align actual segments, per-rank fallback conditions and data passed between segments. A graph dump omits eager work. |

**Check ordering in source.** In the serving revision follow `ModelRunner._forward_raw` → `can_run_graph` → the selected runner's `execute` → `NPUCudaGraphBackend.replay`. If it calls `replay_with_input_update`, distinguish the previous `_rebind_fence`, host `graph.update`, `graph.replay()` and recording the next event. Some versions wait for the first update before replay and allow overlap later. A fence wait at entry can therefore concern **previous** device work. Paths that refresh buffers in place on device may not need a host update.

**Follow one dependency.** Pick a changing input such as sequence lengths or page tables. Identify writer, storage, visibility point, consumer and earliest safe reuse. Distinguish stale content at a stable address, correct data in new storage while the graph still references old storage, insufficient capacity and overwriting before the last read. For cross-stream events, match recorder, waiter and batch. Start with the producer of a missing event, not the waiting consumer.

**If the graph is opaque:** A Python `print` can locate host capture progress but not execution within each replay. Start with existing official device evidence. If two intervals remain indistinguishable, only with approval consider markers supported by this backend that execute inside the replayed graph. Verify ordered start, midpoint and end markers on a good control before bisecting the same dependency chain. Pair parallel streams separately. Check output buffering, truncation and capture inclusion before interpreting a missing marker. A probe that changes the path is inconclusive. Another framework's print primitive is not a built-in SGLang API.

## Test competing explanations

Write one or two sentences in the trial notes: alternatives, one condition to change and the observation that would distinguish them. Prefer existing evidence or a cheap, narrow test. Freeze other conditions and verify actual dispatch changed as intended.

### Pick a discriminating experiment

| Competing explanations | First comparison | Interpretation |
| --- | --- | --- |
| Length boundary or cumulative replays | Hold bucket, routing and initial cache state fixed. Vary prompt length so the same boundary falls at different steps. Also try short decode starting beyond it. | If failure tracks actual length, check pages, indices, chunking and dispatch transitions. If it tracks replay count on the same graph instance, check lifetime and accumulated state. A first-step failure cannot be explained by accumulation alone. |
| Load or batch transition | Compare steady full batches with staggered completion and refill at equal peak concurrency. Verify actual rows, group participation and bucket changes. | If only the transition fails, replay the before/after pair. More steady traffic is not a substitute. |
| Replay-specific or shared path | Compare eager and confirmed replay with matched inputs, routing and precision. Check actual kernels, padding and scheduling. | If both fail, follow shared dependencies. If only one fails, trace the first difference rather than blaming the graph engine. |
| Kernel or integration | Compare full-model and isolated inputs, optional arguments, layout, aliasing, streams and surrounding dependencies. Restore differences one at a time. | An isolated pass covers only those conditions. More iterations cannot compensate for different arguments. |
| Revision regression or deployment change | Establish reproducibly good and bad revisions in the same environment. Bisect only in an isolated writable copy. | Mark unrelated build failures or different failures untestable. Report a candidate range if the boundary is ambiguous. Never modify pinned reference trees. |

### Example: test a suspected length boundary

Suppose the implementation changes its indexing path at logical length `L`. Check the actual predicate (`>` or `>=`) and whether length includes the current token. Use the length passed to the operator for this request's row, not global pool occupancy. These are experimental choices, not a fixed workload or mandatory matrix.

| Case | Deliberate change | What it distinguishes |
| --- | --- | --- |
| A: start well below `L` and decode through it | Keep the original failing request and required history | Record the last good and first bad steps and which branches actually ran around the transition. |
| B: start just below `L` and cross after a few steps | Move the same transition earlier | If failure moves with it, inspect the new branch and transition updates. If it crosses cleanly, check whether the failure still follows replay count. |
| C: start above `L` and decode briefly | Avoid crossing during decode | If the first decode also fails, the new branch may suffice. If only crossing fails, inspect the handoff from old to new state. |

To probe accumulation, compare repeated short requests on the same service and graph instance with matched short requests on a fresh instance. Track actual replays, cache hits, completions and row reuse. If routing, graph keys or warmup changed, report the confounders rather than attributing the result to replay count. Track different first failures separately.

### Minimize the failing case

1. **Define the failure predicate.** Keep the original failure and a good control. Name the required phase or transition, first error or wait relationship and boundary a successful run must cross. Use anonymous request IDs and relative timing; keep questions, user inputs and credentials out of public records.
2. **Reduce traffic first.** For ordered requests, test removing one group and then its complement. Preserve arrival order, required history and refill. If neither half alone fails, retain their interaction and try smaller partitions. Changing concurrency alone may remove the trigger.
3. **Reduce the path next.** Choose a midpoint along the localized dependency chain. Prefer existing boundary evidence. Replace or bypass a segment only in isolated diagnostics, preserving shape, dtype, layout, state writes and communication contracts where possible. Restore upstream producers and downstream consumers, not just the removed kernel.
4. **Classify each cut.** Keep a reduction only if the same signature recurs (`FAIL`). If the trigger ran and execution crossed the boundary (`PASS`), restore necessary conditions. A missed boundary, unintended fallback, different failure or missing evidence is `UNRESOLVED`: fix the experiment first. Minimality depends on the chosen units. A global minimum is not required before repair.

**Example:** Bypassing attention and its output projection removes a hang. Keep attention and real cache updates, isolate the projection alone and verify the graph and row layout. If the same hang remains, the projection is not necessary for this reproduction. If it passes, check projection inputs, buffer reuse and cross-stream dependencies rather than blaming the matmul. Early completion or eager fallback invalidates this comparison.

### When to switch methods

- Repeated toggles produce the same timeout without narrowing the interval: stop enumerating flags. Compare the last good and first abnormal steps using evidence of submission, completion or data dependencies.
- Logging or forced synchronization masks the issue: check implicit syncs such as `.item()`, `.cpu()` and `.tolist()`. Prefer existing host metadata. Where supported and authorized, `ASCEND_LAUNCH_BLOCKING=1` can localize asynchronous errors in a separate eager run, but changes timing. It is neither a fix nor replay evidence.
- Intermittent or conflicting results: record failures and attempts under matched conditions. Separate cold start, steady state and distinct triggers. If the case stops reproducing, report coverage and missing conditions. Request only the missing permission, input or tool. Do not resubmit an unknown job.

## Repair and regression

1. **Prove the mechanism.** Connect trigger, violated contract and downstream symptom. Example: a batch still reads a length buffer → the next batch overwrites it → replay consumes another batch's lengths. A pass with graphs disabled does not prove this chain.
2. **Make the smallest repair.** Fix the code or configuration that owns the contract and rebuild if needed. Verify the live revision, patch and execution path. Keep the trigger and confirm the predicted failure event disappeared. Where safe, revert the repair in isolation to confirm the original failure returns, then restore it.
3. **Restore the original case.** Remove diagnostic branches, extra synchronization and instrumentation. Retest the reduced case and nearby boundaries, then the full model with the original request mix and normal traffic. Recheck affected loading, state, real answers and performance. If formal evaluation was interrupted or the final inference path changed, repeat all 198 questions in a fresh final acceptance trial. Subsets, changed sampling or skipped computation cannot supply a formal result.

In the existing `$LOCAL_TRIAL` notes hand off the trigger and reproduction rate, last success and first divergence, comparison and limits, mechanism or next check, repair, regression and rollback. Include evidence paths, SHA256 and producer exits or live status. Describe progress by evidence, not as new stages or gates:

- `reproduced`: the original failure signature recurred.
- `localized`: evidence bounds the failing interval but does not explain why it fails.
- `mechanism_verified`: evidence and a targeted comparison explain how the trigger causes the failure.
- `fixed`: the mechanism is repaired and the original case and affected regressions pass.

Report workarounds, costs and unverified conditions separately. Lower load, longer timeouts and successful restarts do not constitute a root-cause repair.

## Where to look

Start with one question. Prefer the actual imported revision, pinned source and KBs, then matching vendor documentation and public fixes. Read only the relevant sections. External material suggests tests, not local proof or permission to run scripts or broaden collection.

### Local lookup sequence

1. **Find the signal producer.** In the serving revision's `python/sglang/srt/`, search for the symbols below or the literal log message and follow callers. Paths move. Record executed file, line and revision rather than substituting current main.
2. **Find similar failures.** Reuse the run's knowledge log first. Search coordinator copies of `cannbot-knowledge` and `sglang-kb` for the error signature, operation or keywords below. Use the verified MindIE-Agent CLI for `kb query --navigation-only`, then `kb explain` on one pinned ref at a time. Check inner status, `minimum_tokens` and spill files. Record insufficient budget separately from missing knowledge.
3. **Inspect fixes, not titles.** Search available full Git history by symbol, commit or PR. Read the change and nearby tests, then look for follow-up fixes or reverts. A shallow miss proves nothing. External queries, when allowed, use generic public terms only. Never send private model names, requests, addresses, logs or credentials.
4. **Turn the reference into a test.** Record source and revision, prerequisites, local matches and conflicts, a falsifiable prediction and measured outcome. If the KB summary conflicts with the original, check the original and deployed code. Record unavailable references as gaps rather than guessing.

| Question | Serving code or local reference | Search terms |
| --- | --- | --- |
| Does a health response imply the target request finished? | `health_generate` in `entrypoints/http_server.py`; `managers/scheduler_components/metrics_reporter.py` and `pool_stats_observer.py` | `last_receive_tstamp`, `decode_log_interval`, `get_decode_usage_msg_parts` |
| What does the watchdog observe? | `utils/watchdog.py`, `managers/scheduler_components/invariant_checker.py`, `Scheduler._on_step_launch` | `get_counter`, `forward_ct`, `watchdog_heartbeats` |
| Which path replayed? | `model_executor/model_runner.py`, `model_executor/runner/`, `hardware_backend/npu/graph_runner/` | `can_run_graph`, `prepare_replay`, `replay_with_input_update`, `_rebind_fence` |
| How can a request be preserved and replayed? | Evidence and replay sections of sibling skill `sglang-prod-incident-triage`. Check applicability of `observability/request_dump.py` and repo-root `scripts/playground/replay_request_dump.py`. | `request dump`, `crash dump`, `replay` |
| Where did ranks diverge? | Per-rank comparison and backward bisection in sibling skill `debug-distributed-hang`; inspect the actual group and scheduling branch. | `collective participation`, `idle DP`, `notify wait` |
| How does the device error map to an operator? | `Error plog` example in repo-root `docs/docs/hardware-platforms/ascend-npus/faq.mdx`; installed tool help | `Task run failed`, `fault kernel_name`, `plog asys msaicerr` |

Borrow methods from sibling skills, not CUDA, NCCL or other framework commands. Replay only trusted material from this run on an authorized isolated service. Check input format, request API, authentication, order, concurrency and individual outcomes. Never bypass safe deserialization or infer all requests succeeded from a zero wrapper exit.

**Example: is a known fence present in this build?** Set `REPO` to the verified SGLang checkout and `REV` to the full serving commit. Search committed code and local history without switching branches. Check the actual deployed diff separately.

```bash
(
  set -eu
  : "${REPO:?}" "${REV:?}"
  [[ $REPO = /* && $REV =~ ^[0-9a-f]{40}$ ]] || exit 2
  git -C "$REPO" rev-parse --is-shallow-repository
  git -C "$REPO" grep -nF -e '_rebind_fence' -e 'replay_with_input_update' "$REV" -- python/sglang/srt/ || {
    rc=$?
    if (( rc != 1 )); then exit "$rc"; fi
    printf '%s\n' 'No symbol match; trace the active backend and equivalent ordering.'
  }
  git -C "$REPO" log -n 5 --oneline -S'_rebind_fence' "$REV" -- python/sglang/srt/
)
```

If the fence exists, check that the failing branch reaches it and that the recorded event covers the last reader. If the name is absent, check for a different synchronization mechanism. Neither grep result proves a race.

### External references and historical fixes

| Question | Source and limits |
| --- | --- |
| Does this code or tool apply? | [Ascend CANN documentation](https://www.hiascend.com/cann/document): select the actual release before checking error codes, Runtime, HCCL and tool restrictions. Compare installed help. |
| Which artifacts are needed? | [asys guide](https://gitcode.com/cann/cannbot-skills/blob/1fa2cbbc9fdddb4377ca26734e9b94d91c42b975/tools/asys-toolkit/SKILL.md) separates collection and offline analysis. [msaicerr inputs and results](https://gitcode.com/cann/cannbot-skills/blob/1fa2cbbc9fdddb4377ca26734e9b94d91c42b975/tools/msaicerr-toolkit/SKILL.md) covers dumps, operator artifacts and support limits. |
| Cause or secondary timeout? | [Secondary HCCL timeout](https://gitcode.com/cann/cannbot-knowledge/blob/7ea0efbeb79f2559f121fa8514a9fe5c82245807/knowledge/model/inference/runbooks/runtime/hccl_timeout_secondary_to_rank_failure_oom.md) and [per-rank participation](https://gitcode.com/cann/cannbot-knowledge/blob/7ea0efbeb79f2559f121fa8514a9fe5c82245807/knowledge/model/inference/runbooks/runtime/collective_participation_per_rank_consistency.md): compare a peer that exited with one that took a different branch. |
| Can a silent replay be bisected? | [ACLGraph marker case](https://gitcode.com/cann/cannbot-knowledge/blob/be5882ef29fa9943305085652d2025a038ba491c/knowledge/model/inference/guides/experience/interventions/aclgraph_print_bisect_silent_hang.md): distinguish inserting a marker during capture from executing it during replay. Its `acl_graph_print` is not ordinary Python `print`. Verify backend support first. |
| Which fixes are worth inspecting? | Search SGLang history for `6624999385` (#40446, completion fence before NPU length-buffer reuse), `0fff686ba4` (#41269, local fallback and cross-rank communication) and `3f85a4d36a` (#55022, idle replicas and fixed exchange sizes). Check for equivalent protections in the serving revision rather than transplanting patches. |
| How to design the next test? | [Google SRE: Effective Troubleshooting](https://sre.google/sre-book/effective-troubleshooting/) for distinguishing hypotheses; [The Debugging Book: Reducing Failure-Inducing Inputs](https://www.debuggingbook.org/html/DeltaDebugger.html#Delta-Debugging) for preserving the failure predicate; [git bisect](https://git-scm.com/docs/git-bisect) for reproducible revision regressions and untestable commits. |
