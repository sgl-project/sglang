# Diagnose performance losses and verify gains

Use the verified control and formal measurements to judge whole-model gains. Traces explain where time went. They do not replace formal timing.

## S3.5 baseline diagnosis

Start from the verified S3 launch and unprofiled result for each phase. Preserve the original evidence. Use a separate trial directory for diagnostics and each fix.

1. **Capture P and D separately.** Follow native profiling on each corresponding warmed S3 deployment with its own frozen inputs and concurrency. Sample representative prefill chunks and sustained decode after prefix warmup. Record actual batch shapes, reuse, ranks, streams and time ranges. Reuse matching traces only for the shapes they cover. Keep trace export and heavy analysis outside capture. Check for profiler distortion before attributing small differences.
2. **Account for the critical path.** Align host scheduling and kernel launches with device work and peer ranks. Separate queueing, synchronization and uncovered device gaps. For MoE, follow routing, dispatch, collectives, combine and waits for peers. Inspect Attention, Indexer where present, and KV reads, writes, layout and quantization. Measure exposed time per comparable chunk or decode step without double-counting overlap. Narrow unexplained intervals with targeted tracing before blaming host or device.
3. **Audit baseline anomalies.** Map S2 patches to their actual calls. Fix unintended fallback, redundant transfers or host readbacks that distort the baseline. Preserve model semantics and precision. A correct but expensive operator is an observation. Identify which topology or feature could change its workload. Skip tiling searches, fusion development and kernel rewrites for speed.
4. **Verify and hand off.** For each necessary fix use the [repair and retest procedure](#expected-gain-and-repair). Otherwise retain S3. Stop when both paths are understood well enough to select a trustworthy control and guide feature tests.

### S3.5 handoff

PM checks each S3 result, representative trace, verified fixes and retained control. Summarize the critical path and the feature questions it raises for each phase in `BOTTLENECKS.md`. Repair gaps in baseline evidence before handoff. Record other costs with the shapes and conditions that could change them. They require no speed experiment here.

## Expected gain and repair

### Before changing the control

Use the same evidence standard at different depths. In S3.5 test a demonstrated baseline defect. In S4 test the feature and its integration. In S5 test the selected whole-model bottleneck. Diagnose any shortfall within the assigned decision.

Within each affected phase, keep a verified control **A**. Name one change **B** and its rollback. A client-only concurrency sweep uses a fixed launch and needs no feature diagnosis per load. In `BOTTLENECKS.md`, link the control trace, the work to remove and the first consumer that should start earlier. For each affected phase predict a measurable change and what must hold steady. Use exposed time to estimate a range when possible. Keep the original prediction even if a later explanation is better.

For example, a 10 ms operation may overlap 8 ms of independent work. Removing it can save at most 2 ms at that join if the other work stays fixed. Check whether a later dependency absorbs even that saving. Do not convert a kernel percentage directly into a p95 prediction.

### Before leaving a candidate

Audit each formal window as it finishes. A failed gate, hang or invalid measurement goes to triage before a performance verdict. When the same error recurs, use the first differing event to choose the next test.

For a shortfall, tie, regression, missing local saving or unexplained jump, **secure paired A/B traces for the affected phase before routine rollback**. Reuse matching evidence. If missing, capture on the healthy service after formal timing, or preserve its exact deployment and run a separate diagnostic copy. If unsafe, preserve what is available and recover first. Keep the item open through the retry. Do not replay an invalid window as a control.

### Locate the lost time

1. Align comparable requests and complete steps in official exports. Check rank mapping, layer, batch, sequence lengths, precision, cache reuse, useful and padded rows. Account for the factor deliberately changed. Compare a similar amount of **new input** for P or **committed output** for D. A longer chunk or more speculative rows changes the denominator.
2. Start at the delayed response or step end. Trace the last dependency backward across the slow rank, host launch, device streams, waits and peers until the first divergence from A. Record the producer, waiting consumer and source line. For a p95 miss inspect tail requests and queueing alongside steady work. A `Free` interval, summed kernel durations or a host stack at synchronization cannot identify the cause alone.
3. Account for time removed, new preparation or waits, and overlap before the join. Compare the resulting **exposed** delta with unprofiled step cost and the service trend. Keep unexplained time visible. Check profiling distortion and alternate clean runs when noise could explain the difference.

Choose **one** test that distinguishes a defect in this change from an independent cost. Predict its trace signal first.

| Observation | Discriminating test and repair target |
| --- | --- |
| The option changed but the same calls ran | Check effective sizes, ABI, coverage and fallback. Fix the launch or dispatch predicate and prove the new call ran. |
| A faster call leaves its consumer waiting | Include packing, padding, copies and joins in the comparison. Vary the suspected preparation alone. Check whether the change introduced it. |
| An apparent communication hotspot | Align the same collective across peers. If one arrives late, inspect its upstream work or host readback. With aligned arrivals compare actual payload, layout and communication path. |
| A larger chunk or bucket loses throughput | Compare useful tokens per step, occupancy, tail work, queue depth and padded rows. Separate capacity reserved from work actually issued. Check the full request after changing one limit. |
| Overlap, graph or speculation loses its predicted gain | Check work still exposed after the join, actual replay and refresh costs, or proposal, verification and rollback per committed token. Hold routing and history fixed where relevant. |

### Verify the repair

**If the assigned path is defective**, patch its code or launch script now. Verify the deployed diff and actual dispatch, recheck affected G1/G3/G4 and one real answer, then recapture the interval. Confirm the predicted event moved. Retest each affected phase without instrumentation under its own matched workload. For a shared fix affecting both paths, run both with their respective launchers.

For repaired **B′**, report B′ vs B as recovery and B′ vs A as net gain. Skip ratios against invalid results. For coupled changes claim only the combination unless isolated.

**If the path works but another cost limits the gain**, establish that limit with clean matched-load results, paired traces and a one-factor test. Report the affected shapes, measured impact and conditions for reassessment. Stop at the boundary of the assignment. If the shortfall is still unexplained, keep it open and run the next discriminating test.

## S4: choose the execution path

Develop each applicable feature in order. Adapt missing operators and repair faulty dispatch, extra synchronization or padding introduced by the feature. Verify what ran and its effect on each affected phase. A feature can be retained for just one phase. For example, fix a decode path that processes capacity-sized padding. If the correct rows are issued and a working matmul independently dominates, quantify the limit before handing it off. Leave kernel tuning for speed to the selected combination.

| Order | What to test | Evidence before moving on |
| --- | --- | --- |
| 1. Parallelism | Compare feasible splits on the same devices. Check head/expert divisibility and group mapping. Test prefill CP for long-input work and decode CP for replicated KV/index storage separately. | Check cross-rank causal bounds, global selection, merge precision, communication and draft acceptance. Establish a control at the chosen topology. |
| 2. Attention and state | Separate prefill, decode and verify. Check which backend runs at actual lengths, batch shapes, page layouts and sparsity. For sparse paths, look for redundant ranking, expanded indices or reusable selection. | Preserve masking, precision and window semantics. Verify actual dispatch and fallback around transitions with G3. |
| 3. Scheduling | Within each phase hold client concurrency fixed while comparing chunk size or admission limits. Check the per-rank chunk after partitioning. | Queueing, actual batch sizes, preemption, TTFT and peak memory. Do not use mixed traffic as P/D evidence. |
| 4. Graphs | Compare eager with decode replay, then prefill if applicable. Choose buckets from actual per-rank batches. Check how indices, page tables and valid lengths refresh between replays. | Record replay vs fallback, alignment, padding and memory. Recheck when topology or speculation changes. |
| 5. Speculation | Check draft weights and positions. Inspect draft decode, target verify and draft extension separately. Compare fixed vs compact verification where supported and check safe reuse of shared computations. | Check commit/rollback, actual verified vs padded rows, acceptance length/rate, TPOT and throughput against non-speculative decode at target load. |
| 6. Multi-stream and overlap | Isolate scheduling, transfers, communication and shared-expert overlap. Test shared-expert fusion separately in S5. Speculation is optional. | Compare overlap off/on. Check stream joins during capture, buffer lifetime, concurrent outputs and replay. |
| 7. Communication and MoE | Compare collectives and dispatch/combine, including padded buffer capacity. Test EPLB or redundant experts only on measured routing skew. | Same EP topology off/on. Check routing weights, packed storage and graph addresses after migration. Include migration cost and tail latency. |

When adapting a copy of `$SKILL/assets/serve/serve.sh`, check effective sizes after partitioning. Its 30,720-token chunk splits into 1,920 per attention group. Size dispatch limits for actual rows including speculative verification and graph padding. Test `SGLANG_NPU_USE_MULTI_STREAM` only on a path that consumes it and try `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` separately.

For P and D separately, record the retained launcher (topology, backends, flags and patches), matching benchmark, control, supported shapes, memory headroom, latency gap and rollback. Recheck interactions on the retained path. A change to the parallel split, graph coverage or effective batch can invalidate an earlier hotspot ranking.

## S5: improve and confirm the operating point

- **Reuse first.** Check the operator catalog and related fixes. Prefer installed CANN or model-vendor fusions with matching semantics. Verify actual dispatch, scaling, clipping order, rounding and fallback. Check revision support for `fused_op_max_tokens_per_rank` and size `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` from effective shapes where applicable.
- **Reassess the whole model.** After existing fusions, capture P and D separately or reuse traces matching each phase’s retained launch and load. Recheck earlier observations against current shapes, calls and dependencies. Drop costs that disappeared or are fully hidden. Rank remaining work by recoverable end-to-end time at representative frequencies, memory and risk for that phase. Avoid counting a shared wait twice.
- **Act on the largest exposed cost.** For a device hotspot [optimize the operator or caller](#optimize-a-measured-operator). For a host gap follow the next step. After each verified change update the ranking from the new trace. Continue while a measured, actionable gap remains in scope. Record the evidence when no further change is justified.
- **Host.** For exposed stalls, trace data-dependent indexing, scalar reads and device-to-host copies. Check whether valid metadata already exists where it is consumed and how it stays current. For input starvation, isolate tokenization, output processing and process affinity within assigned CPUs. Leave host-wide settings untouched.
- **Capacity and load.** Inspect redundant KV, index and workspace allocations before sizing the final graph, draft and communication buffers. Distinguish submitted requests, admitted requests and active rows per group. Tune one limit at a time. Report capacity separately from same-load speed and maximum eligible throughput.
- **Search and accept.** [Search concurrency per phase](#search-concurrency-per-phase) and independently verify each finalist. Report the highest measured eligible P input rate and D output rate with their respective scripts and constraints.

### Search concurrency per phase

1. Hold that phase's server settings fixed for one client sweep. Use that phase's workload and latency limit from `ENDSTATE.md`. Retain the initial result. Unless the user fixes concurrency, test lower loads after a miss and higher loads after a pass, including above 32. Refine near the boundary and check for throughput plateaus or reversals. Do not assume the largest concurrency wins.
2. Check requested vs achieved concurrency and admission, queueing and cache reuse. Use enough requests to reach the tested concurrency. If the input set grows, freeze the new group and rerun its matched control. If launch settings change, revalidate the service and start a separate sweep. Use the representative load for any new hotspot analysis.
3. For each phase record tested points, the best valid result below its limit or a miss, and why the search stopped. A single C32 result leaves the search open unless explicitly fixed or constrained by evidence. Verify each finalist against its own control at matched load in alternating AB/BA order. Keep feature deltas separate from the effect of changing concurrency.

### Optimize a measured operator

Use this only for a hotspot selected above. The service owner controls deployment and traffic even if a specialist prepares the patch.

1. **Locate the executed call.** Map the exposed interval to the actual dispatch and deployed source line. Compare the complete chain including preparation, packing and writeback. Fix the caller first if it dominates.
2. **Choose one mechanism.** Use the [official operator guide](#official-sources) and a real-shape benchmark. Reuse or improve an existing implementation first. Develop a new performance kernel only for a measured gap, with an explicit capability check and fallback.

| Observed cost | Candidate change | What could disprove it |
| --- | --- | --- |
| Repeated reads, casts or format copies | Reuse a layout, prepack an invariant weight or fuse a compatible epilogue | Extra workspace, invalidation, another consumer repacking or an unchanged critical interval |
| Excess padded work or long tails on a few cores | Separate reserved capacity from valid rows or adjust tile size and work partition | Tail masks, local memory limits, tiling fallback or more idle cores at the common shape |
| Gaps between dependent kernels | Check submission and producer completion. If launches dominate, batch or fuse operations | A late peer, host readback or stream join still delays the consumer |

3. **Deploy the patch.** Use an authorized writable checkout and matching toolkit. Preserve the reference trees, installed control and unfused path. Record the diff, build command and artifact hash or JIT identity. After reload verify the loaded path and actual dispatch. Resolve stale artifacts without clearing shared caches.
4. **Check the contract.** Use existing tests at representative and relevant boundary shapes (empty, tail, alignment, partial graph batch). Compare identical inputs against a trusted implementation with justified numerical tolerances. Check accumulation, scales, clipping order, masks, state writes and buffer lifetime as applicable. Test shared consumers including mixed fused/unfused phases.
5. **Verify the service gain.** [Recapture and retest](#verify-the-repair) the integrated model. If a local saving disappears, follow the next dependency. Report the measured service effect, unsupported shapes and rollback before reranking.

## Official sources

Use the SGLang checkout that actually serves the model. Compare its imported path and revision with `E0_RESULT.json` → `evidence.repos.sglang` (`path`, `commit`). Record any difference in `CONTEXT.md`. Paths below are relative to `docs/docs/hardware-platforms/ascend-npus/` in that checkout unless marked repo-root.

| Decision | Read only the relevant section |
| --- | --- |
| Select an experiment for TTFT, TPOT, throughput or memory | `optimization/parameter_tuning.mdx`: **Tuning by Goal** or **From an observed symptom**. Check **Feature Compatibility** before combining changes. |
| Check platform and feature coverage | `reference/support_features.mdx`, `reference/support_models.mdx`; for a specific switch check `reference/environment_variables.mdx`. |
| Find a starting configuration | `model-deployment/best-practices/` for the matching model, precision, device and deployment role. A similar model is a hypothesis, not a preset. |
| Distinguish queueing from memory or batch limits | Repo-root `docs/docs/advanced_features/hyperparameter_tuning.mdx`. Check Ascend applicability before adopting a general recommendation. |
| Diagnose a feature result or locate a hotspot at any tuning step | Follow `optimization/profiling.mdx` for trace collection and `development/operator_performance_optimizing.mdx` for operator benchmarks. |

Follow the KB requirements in the brief and verify each recommendation against pinned source and the installed runtime. Send the PM the revision, path or section, applicable conditions and one testable change. Missing documentation leaves applicability open.
