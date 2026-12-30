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

**Choose what to change first.** PM uses S3.5 traces, the model architecture and relevant KB findings to identify what limits P and D separately. Favor changes that remove an entire stretch of work, improve the target workload or inform several later decisions. Let dependencies determine the order. Use the table below for ideas and explore other approaches when the evidence warrants it.

For example, if slow P requests spend most of their time in the queue, distinguish admission limits from chunk scheduling. If P stays slow with little queueing, examine partitioning, attention and communication. For repeated host launch gaps in D, try graph replay first and reassess the remaining opportunity for stream overlap. If devices wait for a peer, trace the work that finishes last on that rank.

### Adapt ideas from other implementations

**Search for the observed cost.** Use terms such as per-step decode synchronization or padded expert dispatch. Look at similar SGLang models, upstream PRs and subsequent fixes or reverts. Other engines such as vLLM, vendor implementations and recent technical reports can also suggest approaches. Use only public information in external queries. Under local-only restrictions, use local history and the KB. Start testing once you can design a comparison. There is no need to exhaust sources or existing switches.

**Check what transfers.** Identify the work the reference avoids and the assumptions behind the saving. Compare model semantics, tensor layouts and backend capabilities. If the approach fits, implement the smallest reversible change in an authorized checkout and test it under the serving workload. Adapt hardware-specific techniques to local capabilities. Record the source, key differences and predicted trace signal in the existing trial entry. External results support a hypothesis only.

For example, suppose the host rebuilds and transfers the page table at every decode step. A related model updates only changed pages. Check how many mappings survive across steps. If most persist, try passing changed ranges from the scheduler to the backend, keeping full refresh as the control. Test page crossings, cancellation and slot reuse. Check whether transfers shrink, attention starts earlier and TPOT falls. If most mappings change every step, lower this candidate's priority.

### Verify candidate features

Add missing model integration, backend dispatch or required operators as needed. If a feature requires a particular topology or layout, establish a control that meets those prerequisites. Leave kernel tuning for speed to S5.

| Direction | What to try when applicable | How to verify the effect |
| --- | --- | --- |
| Parallelism | Compare feasible splits on the same devices. Check head and expert divisibility and group mapping. Consider context parallelism (CP) for long inputs or replicated KV and index storage. | Check cross-rank causal bounds, global selection, merge precision, communication and draft acceptance. Establish a control at the chosen topology. |
| Attention and state | Separate prefill, decode and verify. Check which backend runs at actual lengths, batch shapes, page layouts and sparsity. For sparse paths, look for redundant ranking, expanded indices or reusable selection. | Preserve masking, precision and window semantics. Verify actual dispatch and fallback around transitions with G3. |
| Scheduling | Within each phase hold client concurrency fixed while comparing chunk size or admission limits. Check the per-rank chunk after partitioning. | Check queueing, actual batch sizes, preemption, TTFT and peak memory. Do not use mixed traffic as P/D evidence. |
| Graphs | Compare eager with decode replay, then prefill if applicable. Choose buckets from actual per-rank batches. Check how indices, page tables and valid lengths refresh between replays. | Record replay vs fallback, alignment, padding and memory. Recheck when topology or speculation changes. |
| Speculation (optional) | Check draft weights and positions. Inspect draft decode, target verify and draft extension separately. Compare fixed vs compact verification where supported and check safe reuse of shared computations. | Check commit/rollback, actual verified vs padded rows, acceptance length/rate, TPOT and throughput against non-speculative decode at target load. |
| Multi-stream and overlap | Isolate scheduling, transfers, communication and shared-expert overlap. Leave kernel optimization of shared-expert fusion to S5. | Compare overlap off/on. Check stream joins during capture, buffer lifetime, concurrent outputs and replay. |
| Communication and MoE | Compare collectives and dispatch/combine, including padded buffer capacity. Test EPLB or redundant experts only on measured routing skew. | Use the same EP topology for both runs. Check routing weights, packed storage and graph addresses after migration. Include migration cost and tail latency. |

When adapting a copy of `$SKILL/assets/serve/serve.sh`, check effective sizes after partitioning. Its 30,720-token chunk splits into 1,920 per attention group. Size dispatch limits for actual rows including speculative verification and graph padding. For multi-stream work, check whether the active path uses `SGLANG_NPU_USE_MULTI_STREAM` or `SGLANG_ENABLE_OVERLAP_PLAN_STREAM`.

**Evaluate features in combination.** Disable or replace a candidate in the proposed combination and compare whole-model results at the same load. Use short tests for screening and the full workload for the final choice. If a feature helps in isolation but hurts the combination, [diagnose the interaction](#expected-gain-and-repair). P and D may retain different combinations. Hand off each effective path, applicable workload, measured gain, rollback and major remaining costs.

## S5: improve and confirm the operating point

**What decision could the next experiment change?** An independent analyst reviews representative traces matching each retained deployment and load. The service owner captures missing evidence. PM weighs how much request time each approach could save, how often the cost occurs and what implementation would take. If latency misses the target, distinguish queueing from computation on slow requests. If a point qualifies, identify what limits further throughput.

- **Go deeper** when a consumer still waits for work that a specific change could reduce. For device work, [optimize the operator or caller](#optimize-a-measured-operator). For host stalls, check index readbacks, scalar synchronization, metadata reuse and input supply. For batch limits, compare graph, draft, KV and workspace allocations with admitted requests and active rows per group.
- **Consider alternatives** when parameter tuning levels off. Compare the potential of changing the algorithm, layout or division of work between producers and consumers. If overlap hides a local speedup, verify the limiting dependency and focus on what still delays completion. Revisit S4 when a different execution path offers more potential. Reuse unaffected findings.
- **Stop** when representative traces and controls explain the main limits and the evidence no longer suggests a concrete way to improve the whole-model objective. Record why and when to reconsider in `BOTTLENECKS.md`. Residual costs alone do not require further work. If the final deployment lacks a full formal measurement, complete it for the affected phase.

### Search concurrency per phase

1. Hold that phase's server settings fixed for one client sweep. Use that phase's workload and latency limit from `ENDSTATE.md`. Retain the initial result. Unless the user fixes concurrency, test lower loads after a miss and higher loads after a pass, including above 32. Refine near the boundary and check for throughput plateaus or reversals. Do not assume the largest concurrency wins.
2. Check requested vs achieved concurrency and admission, queueing and cache reuse. Use enough requests to reach the tested concurrency. If the input set grows, freeze the new group and rerun its matched control. If launch settings change, revalidate affected operating points. Repeat the boundary search when the change affects capacity, batch shapes or queueing.
3. For each phase record tested points, the best valid result below its limit or a miss, and why the search stopped. A single C32 result leaves the search open unless explicitly fixed or constrained by evidence. Verify each finalist against its own control at matched load in alternating AB/BA order. Keep feature deltas separate from the effect of changing concurrency.

### Optimize a measured operator

Use this only for a hotspot selected above. The service owner controls deployment and traffic even if a specialist prepares the patch.

1. **Locate the executed call.** Map the exposed interval to the actual dispatch and deployed source line. Compare the complete chain including preparation, packing and writeback. Fix the caller first if it dominates.
2. **Choose an implementation based on the work to eliminate.** Check the operator catalog, KB and [official sources](#official-sources). Compare available CANN or vendor implementations at actual serving shapes. If existing interfaces leave the main cost intact, the worker can change the algorithm, reorganize data flow, fuse adjacent operations or develop a new kernel. Test the key assumption in a small experiment before investing in the full implementation. Keep a capability check and fallback for the new path.

   For example, suppose an operator writes a large tensor and the next operator keeps only the top k values. If traces and memory traffic point to this round trip, try selecting the top k within each tile and merging only those candidates. Check masks, tie breaking and precision on identical inputs. If merging consumes the savings, return the evidence to PM to reassess priorities.

| Observed cost | Candidate change | What could disprove it |
| --- | --- | --- |
| Repeated reads, casts or format copies | Reuse a layout, prepack an invariant weight or fuse a compatible epilogue | Extra workspace, invalidation, another consumer repacking or an unchanged critical interval |
| Excess padded work or long tails on a few cores | Separate reserved capacity from valid rows or adjust tile size and work partition | Tail masks, local memory limits, tiling fallback or more idle cores at the common shape |
| Gaps between dependent kernels | Check submission and producer completion. If launches dominate, batch or fuse operations | A late peer, host readback or stream join still delays the consumer |

3. **Deploy the patch.** Use an authorized writable checkout and matching toolkit. Preserve the reference trees, installed control and unfused path. Record the diff, build command and artifact hash or JIT identity. After reload verify the loaded path and actual dispatch. Resolve stale artifacts without clearing shared caches.
4. **Check the contract.** Use existing tests at representative and relevant boundary shapes (empty, tail, alignment, partial graph batch). Compare identical inputs against a trusted implementation with justified numerical tolerances. Check accumulation, scales, clipping order, masks, state writes and buffer lifetime as applicable. Test shared consumers including mixed fused/unfused phases.
5. **Verify the service gain.** [Recapture and retest](#verify-the-repair) the integrated model. Check whether the consumer finishes earlier. Report the measured whole-model gain, remaining limits, applicable shapes and rollback to PM.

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
