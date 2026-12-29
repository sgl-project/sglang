# S3.5–S5 tuning guide

Check the verified control and [scope of the assignment](../SKILL.md#whole-model-decisions) with PM, including on resume. Require G1, G3 and G4 with [one real answer](gates.md#one-real-answer-s2s3). Keep [G2](gates.md#g2-gpqa-diamond-accuracy) pending until S6. Use the [comparison procedure](#expected-gain-and-repair) for actual changes. Read capture details only when profiling.

## Native profiling

The [service owner](adaptation.md#device-ownership) uses **one** native entry point per window under `direct`. Check the [deployed version](#official-sources), effective server profiler mode, port, locks and space on every target. Provide `SGLANG_ADMIN_API_KEY` securely to the server before launch and to the authorized client. Never print it or include it in argv, logs or evidence.

Use a fresh `$REMOTE_TRIAL/profiles/P` or `$REMOTE_TRIAL/profiles/D` visible to the server. Run the matching [AISBench case](measurement.md#aisbench) in a separate traffic shell. Neither profiler generates requests. Match the workload and concurrency of that phase’s current control. Exclude all diagnostic traffic from [formal timing](gates.md#tuning-checks-s3s5).

- **P** — Finish compilation and warmup first. Trigger just before a short burst or during representative chunks. Check new vs cached tokens against the unprofiled run. Replaying frozen prompts can raise reuse.
- **D** — Keep native prefix warmup. Trigger during sustained decode in the next pass, before drain. Confirm active rows and reuse with counters or repeated `Decode batch` logs. A fixed delay or stage filter alone can catch warmup.

Check the deployed server's effective `SGLANG_PROFILE_V2` before selecting a request. Allow subsequent eligible batches on **every** recipient. If the window could run out of traffic, prefer supported manual capture or a verified alternative.

### Fixed forward steps in the serving environment

Use [profile.sh](../assets/profile/profile.sh) for the default profiler with a shared SGLang environment and output path. Check the deployed `python3 -m sglang.profiler --help` and loopback URL. This CLI first fetches `/server_info` without a header. If a regular API key protects it, even with an admin key set, use [HTTP](#direct-http-control) for profiling and authenticate the information request separately. Keep authentication enabled. Use HTTP for V2 to select one stage.

Keep the script under `$LOCAL_TRIAL/scripts/<full-model-name>/profile/` and [stage the verified copy](state-templates.md#artifact-transfer). From the staged model directory in the container, set `PHASE=P` or `PHASE=D` and run at the trigger.

```bash
case ${PHASE:-} in P|D) ;; *) exit 2 ;; esac
export SGLANG_TORCH_PROFILER_DIR="${REMOTE_TRIAL:?}/profiles/$PHASE"
bash profile/profile.sh
```

The script runs `exec python3 -m sglang.profiler` with `--num-steps 5`. The CLI prints a timestamped directory and a waiting message before POST. Confirm actual start and stop in server logs. The CLI exit alone cannot establish completion. Skip `/stop_profile` and [verify](#verify-and-analyze).

### Direct HTTP control

In a dedicated Bash shell, set the verified loopback or tunnel `PORT`, absolute server-side `REMOTE_TRIAL`, `PHASE=P` or `D` and one row below. The client cannot switch the server implementation. Ascend maps `GPU` to NPU.

| Server | Example selection | Start and stop |
| --- | --- | --- |
| Default | `IMPL=default MODE=auto STEPS=5` | Start immediately. Count all forward batches. `PHASE` only labels the directory. |
| Default | `IMPL=default MODE=manual` | Start immediately. Stop explicitly after the event. |
| V2 | `IMPL=v2 MODE=auto STEPS=5` | Arm only the selected stage. No manual start or stop. |

Prepare the body before traffic. `output_dir` overrides the server default. On the default implementation `profile_by_stage` can arm both stages even if `profile_stages` names only one. Leave both fields out.

```bash
set +x
set -eo pipefail
umask 077
: "${SGLANG_ADMIN_API_KEY:?}" "${PORT:?}" "${REMOTE_TRIAL:?}"
[[ $REMOTE_TRIAL = /* && $PORT =~ ^[0-9]+$ && ${PHASE:-} =~ ^(P|D)$ ]] || exit 2
url="http://127.0.0.1:$PORT"
out="$REMOTE_TRIAL/profiles/$PHASE"
body=$(MSYS2_ARG_CONV_EXCL='*' python3 -I - "$out" "${IMPL:?}/${MODE:?}" "$PHASE" "${STEPS:-5}" <<'PY'
import json, sys
out, mode, phase, steps = sys.argv[1:]
req = dict(output_dir=out, activities=["CPU", "GPU"],
           record_shapes=True, with_stack=False, merge_profiles=False)
if mode not in ("default/manual", "default/auto", "v2/auto"):
    sys.exit("Check IMPL and MODE. V2 requires auto.")
if mode != "default/manual":
    if not steps.isdecimal() or int(steps) < 1:
        sys.exit("STEPS must be a positive integer")
    req["num_steps"] = int(steps)
if mode == "v2/auto":
    req.update(profile_by_stage=True, profile_stages=["prefill" if phase == "P" else "decode"])
print(json.dumps(req))
PY
)
```

At the trigger, start once. Check the response and server logs.

```bash
printf 'Authorization: Bearer %s\n' "$SGLANG_ADMIN_API_KEY" |
    curl -qfsS --noproxy '*' -H @- -H 'Content-Type: application/json' \
        --data "$body" "$url/start_profile"
```

**Manual only.** End a confirmed capture you started in the same shell at the window boundary, even if traffic failed.

```bash
if [[ $IMPL == default && $MODE == manual ]]; then
    printf 'Authorization: Bearer %s\n' "$SGLANG_ADMIN_API_KEY" |
        curl -qfsS --noproxy '*' -H @- -X POST "$url/stop_profile"
fi
```

Check the deployed stop predicate before a short run. With `num_steps=5` and continuous target batches, the default counter here stops **before batch 6**. V2's `_StageBasedTrigger` starts at zero and tests `> target_count` before each subsequent forward, so it stops **before batch 7**. A stage change can end V2 early. IDLE advances neither its counters nor closure. Check the mapping for mixed or speculative batches. Count complete forwards in the trace.

If traffic ends early, check every recipient for a pending trigger or active capture. Keep diagnostics separate. If safe, supply enough matching diagnostic traffic to finish an automatic window. Never send `/stop_profile` to V2. If closure cannot be verified, preserve the attempt and [reconcile ownership](adaptation.md#device-ownership). Drain and restart only the owned service when authorized, or report the blocker. Recheck health, effective configuration, warmup and cache state before reuse.

### Verify and analyze

1. **Reconcile capture.** An HTTP 200 or one exported rank cannot confirm global cleanup. Check start, stop and export status for every worker that received the request, including idle replicas. On a lost reply or an uncertain window, [reconcile live jobs](../SKILL.md#progress-and-recovery) before retrying. Keep formal timing on hold until no capture is armed or active, interfering export and analysis have cleared, and service health and reference conditions are restored.
2. **Find the output.** Follow server logs on each worker host or container. Inspect individual `*_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json` files. Merges may be incomplete. For background parsing check `sglang_analysis.json` for `state=succeeded` and inspect `sglang_analysis.log` on failure. Native parsing needs no such files. Reparse only a copy.
3. **Validate coverage.** Match PID, device, rank, stream and interval to the launch. Correlate complete target steps with NPU events. Check the slow rank and relevant peers. Compare batch shapes, sequence lengths, reuse and effective work per rank with unprofiled evidence. Exclude warmup, drain and partial steps. Limit claims to supported coverage. Keep gaps open and retry only affected windows in fresh trials.
4. **Return evidence.** Analyze large exports on the target with compatible official tools such as msprof-analyze. Use MindStudio Insight for `trace_view.json` and inspect available `kernel_details.csv`, `operator_details.csv` and `step_trace_time.csv`. Save the sanitized command, exits, logs, coverage, conclusions, supporting numbers and [raw file index](state-templates.md#artifact-transfer) under `$LOCAL_TRIAL/profiles/`. Use `llm-torch-profiler-analysis` only as a reference after checking format support. Its CUDA examples and accuracy checks do not define this workflow.

For graphs see [Verify served replay](#verify-served-replay). Return to the assigned [baseline diagnosis](#s35-baseline-diagnosis) or [expected gain and repair](#expected-gain-and-repair).

If blocked, record the sanitized command, version, error or missing evidence. Fix authentication, configuration and export issues first. If native capture is unsupported, use the installed Ascend `msprof` workflow for the owned job. Do not inject scheduler hooks or build custom collectors, load generators or database analyzers. If official tools cannot answer a specific question, report the gap and obtain explicit user approval before minimal supplemental instrumentation. Continue independent work.

### Verify served replay

1. Check the deployed parser first. For integer lists use separate arguments (e.g. `--cuda-graph-bs-decode 4 8`), choosing sizes from actual batches. Compare `/server_info`, **captured** buckets and served batch logs by phase. Alignment can filter requested sizes. Separate deliberate eager prefill from decode fallback. Startup logs alone cannot prove replay.
2. Reuse [G3](gates.md#g3-state-graph-speculation) evidence. For missing coverage use supported replay logs on a diagnostic copy. Match actual per-rank rows to padded bucket, idle participation and fallback. Correlate with official NPU events for performance attribution. Breakable graphs can include eager work between segments.
3. Trace ambiguous dispatch through `ModelRunner._forward_raw` and `NPUCudaGraphBackend.replay` where applicable. Test only the unresolved transition. Remove debug logging before formal timing. Reuse prior checks only where the served path still matches.

## Official sources

Use the SGLang checkout that actually serves the model. Compare its imported path and revision with `E0_RESULT.json` → `evidence.repos.sglang` (`path`, `commit`). Record any difference in `CONTEXT.md`. Paths below are relative to `docs/docs/hardware-platforms/ascend-npus/` in that checkout unless marked repo-root.

| Decision | Read only the relevant section |
| --- | --- |
| Select an experiment for TTFT, TPOT, throughput or memory | `optimization/parameter_tuning.mdx`: **Tuning by Goal** or **From an observed symptom**. Check **Feature Compatibility** before combining changes. |
| Check platform and feature coverage | `reference/support_features.mdx`, `reference/support_models.mdx`; for a specific switch check `reference/environment_variables.mdx`. |
| Find a starting configuration | `model-deployment/best-practices/` for the matching model, precision, device and deployment role. A similar model is a hypothesis, not a preset. |
| Distinguish queueing from memory or batch limits | Repo-root `docs/docs/advanced_features/hyperparameter_tuning.mdx`. Check Ascend applicability before adopting a general recommendation. |
| Diagnose a feature result or locate a hotspot at any tuning step | Follow `optimization/profiling.mdx` for trace collection and `development/operator_performance_optimizing.mdx` for operator benchmarks. |

Use the [knowledge lookup procedure](model-contract.md#knowledge-lookup) and verify each recommendation against pinned source and the installed runtime. Send the PM the revision, path or section, applicable conditions and one testable change. Missing documentation leaves applicability open.

## S3.5 baseline diagnosis

Start from the verified S3 launch and unprofiled result for each phase. Preserve the original evidence. Use a separate trial directory for diagnostics and each fix.

1. **Capture P and D separately.** Follow [native profiling](#native-profiling) on each corresponding warmed S3 deployment with its own frozen inputs and concurrency. Sample representative prefill chunks and sustained decode after prefix warmup. Record actual batch shapes, reuse, ranks, streams and time ranges. Reuse matching traces only for the shapes they cover. Keep trace export and heavy analysis outside capture. Check for profiler distortion before attributing small differences.
2. **Account for the critical path.** Align host scheduling and kernel launches with device work and peer ranks. Separate queueing, synchronization and uncovered device gaps. For MoE, follow routing, dispatch, collectives, combine and waits for peers. Inspect Attention, Indexer where present, and KV reads, writes, layout and quantization. Measure exposed time per comparable chunk or decode step without double-counting overlap. Narrow unexplained intervals with targeted tracing before blaming host or device.
3. **Audit baseline anomalies.** Map S2 patches to their actual calls. Fix unintended fallback, redundant transfers or host readbacks that distort the baseline. Preserve model semantics and precision. A correct but expensive operator is an observation. Identify which topology or feature could change its workload. Skip tiling searches, fusion development and kernel rewrites for speed.
4. **Verify and hand off.** For each necessary fix use the [repair and retest procedure](#expected-gain-and-repair). Otherwise retain S3. Stop when both paths are understood well enough to select a trustworthy control and guide feature tests.

### S3.5 handoff

PM checks each S3 result, representative trace, verified fixes and retained control. Summarize the critical path and the feature questions it raises for each phase in [BOTTLENECKS.md](state-templates.md#bottlenecksmd). Repair gaps in baseline evidence before handoff. Record other costs with the shapes and conditions that could change them. They require no speed experiment here.

## Expected gain and repair

### Before changing the control

Use the same evidence standard at different depths. In S3.5 test a demonstrated baseline defect. In S4 test the feature and its integration. In S5 test the selected whole-model bottleneck. Diagnose any shortfall within the assigned decision.

Within each affected phase, keep a verified control **A**. Name one change **B** and its rollback. A client-only [concurrency sweep](#search-concurrency-per-phase) uses a fixed launch and needs no feature diagnosis per load. In the [existing record](state-templates.md#bottlenecksmd), link the control trace, the work to remove and the first consumer that should start earlier. For each affected phase predict a measurable change and what must hold steady. Use exposed time to estimate a range when possible. Keep the original prediction even if a later explanation is better.

For example, a 10 ms operation may overlap 8 ms of independent work. Removing it can save at most 2 ms at that join if the other work stays fixed. Check whether a later dependency absorbs even that saving. Do not convert a kernel percentage directly into a p95 prediction.

### Before leaving a candidate

Audit each [formal window](measurement.md#warmup-and-timing-audit) as it finishes. A failed gate, hang or invalid measurement goes to [triage](adaptation.md#failure-triage) before a performance verdict. When the same error recurs, use the first differing event to choose the next test.

For a shortfall, tie, regression, missing local saving or unexplained jump, **secure paired A/B traces for the affected phase before routine rollback**. Reuse matching evidence. If missing, capture on the healthy service after formal timing, or preserve its exact deployment and run a separate diagnostic copy. If unsafe, preserve what is available and recover first. Keep the item open through the retry. Do not replay an invalid window as a control.

### Locate the lost time

1. Align comparable requests and complete steps in [official exports](#verify-and-analyze). Check rank mapping, layer, batch, sequence lengths, precision, cache reuse, useful and padded rows. Account for the factor deliberately changed. Compare a similar amount of **new input** for P or **committed output** for D. A longer chunk or more speculative rows changes the denominator.
2. Start at the delayed response or step end. Trace the last dependency backward across the slow rank, host launch, device streams, waits and peers until the first divergence from A. Record the producer, waiting consumer and source line. For a p95 miss inspect tail requests and queueing alongside steady work. A `Free` interval, summed kernel durations or a host stack at synchronization cannot identify the cause alone.
3. Account for time removed, new preparation or waits, and overlap before the join. Compare the resulting **exposed** delta with unprofiled step cost and the service trend. Keep unexplained time visible. Check profiling distortion and alternate clean runs when noise could explain the difference.

Choose **one** test that distinguishes a defect in this change from an independent cost. Predict its trace signal first.

| Observation | Discriminating test and repair target |
| --- | --- |
| The option changed but the same calls ran | Check effective sizes, ABI, coverage and fallback. Fix the launch or dispatch predicate and prove the new call ran. |
| A faster call leaves its consumer waiting | Include packing, padding, copies and joins in the comparison. Vary the suspected preparation alone. Check whether the change introduced it. |
| An apparent communication hotspot | Align the same collective across peers. If one arrives late, inspect its upstream work or host readback. With aligned arrivals compare actual payload, layout and communication path. |
| A larger chunk or bucket loses throughput | Compare useful tokens per step, occupancy, tail work, queue depth and padded rows. Separate capacity reserved from work actually issued. Check the full request after changing one limit. |
| Overlap, graph or speculation loses its predicted gain | Check work still exposed after the join, [actual replay](#verify-served-replay) and refresh costs, or proposal, verification and rollback per committed token. Hold routing and history fixed where relevant. |

### Verify the repair

**If the assigned path is defective**, patch its code or launch script now. Verify the deployed diff and actual dispatch, recheck affected G1/G3/G4 and one real answer, then recapture the interval. Confirm the predicted event moved. Retest each affected phase without instrumentation under [its own matched workload](gates.md#tuning-checks-s3s5). For a shared fix affecting both paths, run both with their respective launchers.

For repaired **B′**, report B′ vs B as recovery and B′ vs A as net gain. Skip ratios against invalid results. For coupled changes claim only the combination unless isolated.

**If the path works but another cost limits the gain**, establish that limit under the [outcome rules](gates.md#feature-outcomes). Report the affected shapes, measured impact and conditions for reassessment. Stop at the boundary of the assignment. If the shortfall is still unexplained, keep it open and run the next discriminating test.

## S4: choose the execution path

Develop each applicable feature in order. Adapt missing operators and repair faulty dispatch, extra synchronization or padding introduced by the feature. Verify what ran and its effect on each affected phase. A feature can be retained for just one phase. For example, fix a decode path that processes capacity-sized padding. If the correct rows are issued and a working matmul independently dominates, quantify the limit before handing it off. Leave kernel tuning for speed to the selected combination.

| Order | What to test | Evidence before moving on |
| --- | --- | --- |
| 1. Parallelism | Compare feasible splits on the same devices. Check head/expert divisibility and group mapping. Test prefill CP for long-input work and decode CP for replicated KV/index storage separately. | Check cross-rank causal bounds, global selection, merge precision, communication and draft acceptance. Establish a control at the chosen topology. |
| 2. Attention and state | Separate prefill, decode and verify. Check which backend runs at actual lengths, batch shapes, page layouts and sparsity. For sparse paths, look for redundant ranking, expanded indices or reusable selection. | Preserve masking, precision and window semantics. Verify actual dispatch and fallback around transitions with [G3](gates.md#g3-state-graph-speculation). |
| 3. Scheduling | Within each phase hold client concurrency fixed while comparing chunk size or admission limits. Check the per-rank chunk after partitioning. | Queueing, actual batch sizes, preemption, TTFT and peak memory. Do not use mixed traffic as P/D evidence. |
| 4. Graphs | Compare eager with decode replay, then prefill if applicable. Choose buckets from actual per-rank batches. Check how indices, page tables and valid lengths refresh between replays. | Record [replay vs fallback](#verify-served-replay), alignment, padding and memory. Recheck when topology or speculation changes. |
| 5. Speculation | Check draft weights and positions. Inspect draft decode, target verify and draft extension separately. Compare fixed vs compact verification where supported and check safe reuse of shared computations. | Check commit/rollback, actual verified vs padded rows, acceptance length/rate, TPOT and throughput against non-speculative decode at target load. |
| 6. Multi-stream and overlap | Isolate scheduling, transfers, communication and shared-expert overlap. Test shared-expert fusion separately in S5. Speculation is optional. | Compare overlap off/on. Check stream joins during capture, buffer lifetime, concurrent outputs and replay. |
| 7. Communication and MoE | Compare collectives and dispatch/combine, including padded buffer capacity. Test EPLB or redundant experts only on measured routing skew. | Same EP topology off/on. Check routing weights, packed storage and graph addresses after migration. Include migration cost and tail latency. |

When adapting [serve.sh](../assets/serve/serve.sh), check effective sizes after partitioning. Its 30,720-token chunk splits into 1,920 per attention group. Size dispatch limits for actual rows including speculative verification and graph padding. Test `SGLANG_NPU_USE_MULTI_STREAM` only on a path that consumes it and try `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` separately.

For P and D separately, PM hands off the retained launcher (topology, backends, flags and patches), matching benchmark, control, supported shapes, memory headroom, latency gap and rollback. Recheck interactions on the retained path. A change to the parallel split, graph coverage or effective batch can invalidate an earlier hotspot ranking.

## S5: improve and confirm the operating point

- **Reuse first.** Check the [operator catalog](operator-catalog.md#dispatch-evidence) and [related fixes](model-contract.md#related-prs). Prefer installed CANN or model-vendor fusions with matching semantics. Verify actual dispatch, scaling, clipping order, rounding and fallback. Check revision support for `fused_op_max_tokens_per_rank` and size `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` from effective shapes where applicable.
- **Reassess the whole model.** After existing fusions, [capture P and D separately](#native-profiling) or reuse traces matching each phase’s retained launch and load. Recheck earlier observations against current shapes, calls and dependencies. Drop costs that disappeared or are fully hidden. Rank remaining work by recoverable end-to-end time at representative frequencies, memory and risk for that phase. Avoid counting a shared wait twice.
- **Act on the largest exposed cost.** For a device hotspot [optimize the operator or caller](#optimize-a-measured-operator). For a host gap follow the next step. After each verified change update the ranking from the new trace. Continue while a measured, actionable gap remains in scope. Record the evidence when no further change is justified.
- **Host.** For exposed stalls, trace data-dependent indexing, scalar reads and device-to-host copies. Check whether valid metadata already exists where it is consumed and how it stays current. For input starvation, isolate tokenization, output processing and process affinity within assigned CPUs. Leave host-wide settings untouched.
- **Capacity and load.** Inspect redundant KV, index and workspace allocations before sizing the final graph, draft and communication buffers. Distinguish submitted requests, admitted requests and active rows per group. Tune one limit at a time. Report capacity separately from same-load speed and maximum eligible throughput.
- **Search and accept.** [Search concurrency per phase](#search-concurrency-per-phase) and independently verify each finalist. Report the highest measured eligible P input rate and D output rate with their respective scripts and constraints.

### Search concurrency per phase

1. Hold that phase's server settings fixed for one client sweep. Use the [phase workload and latency limit](gates.md#tuning-checks-s3s5). Retain the initial result. Unless the user fixes concurrency, test lower loads after a miss and higher loads after a pass, including above 32. Refine near the boundary and check for throughput plateaus or reversals. Do not assume the largest concurrency wins.
2. Check requested vs achieved concurrency and admission, queueing and cache reuse. Use enough requests to reach the tested concurrency. If the input set grows, freeze the new group and rerun its matched control. If launch settings change, revalidate the service and start a separate sweep. Use the representative load for any new hotspot analysis.
3. For each phase record tested points, the best valid result below its limit or a miss, and why the search stopped. A single C32 result leaves the search open unless explicitly fixed or constrained by evidence. Verify each finalist against its own control at matched load in alternating AB/BA order. Keep feature deltas separate from the effect of changing concurrency.

### Optimize a measured operator

Use this only for a hotspot selected above. The service owner controls deployment and traffic even if a specialist prepares the patch.

1. **Locate the executed call.** Map the exposed interval to the [actual dispatch](operator-catalog.md#dispatch-evidence) and deployed source line. Compare the complete chain including preparation, packing and writeback. Fix the caller first if it dominates.
2. **Choose one mechanism.** Use the [official operator guide](#official-sources) and a real-shape benchmark. Reuse or improve an existing implementation first. Develop a new performance kernel only for a measured gap, with an explicit capability check and fallback.

| Observed cost | Candidate change | What could disprove it |
| --- | --- | --- |
| Repeated reads, casts or format copies | Reuse a layout, prepack an invariant weight or fuse a compatible epilogue | Extra workspace, invalidation, another consumer repacking or an unchanged critical interval |
| Excess padded work or long tails on a few cores | Separate reserved capacity from valid rows or adjust tile size and work partition | Tail masks, local memory limits, tiling fallback or more idle cores at the common shape |
| Gaps between dependent kernels | Check submission and producer completion. If launches dominate, batch or fuse operations | A late peer, host readback or stream join still delays the consumer |

3. **Deploy the patch.** Use an authorized writable checkout and matching toolkit. Preserve the reference trees, installed control and unfused path. Record the diff, build command and artifact hash or JIT identity. After reload verify the loaded path and actual dispatch. Resolve stale artifacts without clearing shared caches.
4. **Check the contract.** Use existing tests at representative and relevant boundary shapes (empty, tail, alignment, partial graph batch). Compare identical inputs against a trusted implementation with justified numerical tolerances. Check accumulation, scales, clipping order, masks, state writes and buffer lifetime as applicable. Test shared consumers including mixed fused/unfused phases.
5. **Verify the service gain.** [Recapture and retest](#verify-the-repair) the integrated model. If a local saving disappears, follow the next dependency. Report the measured service effect, unsupported shapes and rollback before reranking.
