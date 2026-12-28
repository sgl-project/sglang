# S3.5–S5 tuning guide

Before running any candidate, require the PM's [S3 entry evidence](../SKILL.md#s3-baseline). Require G1, G3 and G4 to pass; G2 is pending until S6. Return unresolved failures to the PM before launching a probe. Do only the assigned direction, using the last PM-approved control and your own trial copy. Adapt missing code, verify active dispatch, rerun affected gates and compare one change at a time. Leave the S3 reference intact. Record the rollback and result; PM decides whether to stack the feature. For authorized trials, [schedule device work directly](adaptation.md#device-ownership). Follow the [service and measurement rules](adaptation.md#s3-acceptance-and-baseline); only the owner controls an existing service. A profiling analyst needs trace paths, not device access. `@generate-profile` and `@llm-torch-profiler-analysis` are optional.

After an inference change, recheck the affected paths and [one real answer](gates.md#one-real-answer-s2s3). Reserve [G2](gates.md#g2-gpqa-diamond-accuracy) for the final candidate, separate from timing. Do not tune on GPQA answers or use AISBench as an accuracy score.

## Official sources

Use the SGLang checkout that will actually serve the model. Start with `E0_RESULT.json` → `evidence.repos.sglang` (`path`, `commit`); reconcile any import or revision drift in `CONTEXT.md`. Paths below are relative to `docs/docs/hardware-platforms/ascend-npus/` in that checkout unless marked repo-root.

| Decision | Read only the relevant section |
| --- | --- |
| Select an experiment for TTFT, TPOT, throughput or memory | `optimization/parameter_tuning.mdx`: **Tuning by Goal** or **From an observed symptom**. Check **Feature Compatibility** before combining changes. |
| Check platform and feature coverage | `reference/support_features.mdx`, `reference/support_models.mdx`; for a specific switch check `reference/environment_variables.mdx`. |
| Find a starting configuration | `model-deployment/best-practices/` for the matching model, precision, device and deployment role. A similar model is a hypothesis, not a preset. |
| Distinguish queueing from memory or batch limits | Repo-root `docs/docs/advanced_features/hyperparameter_tuning.mdx`. Check Ascend applicability before adopting a general recommendation. |
| Diagnose a feature result or locate a hotspot at any tuning step | Follow `optimization/profiling.mdx` for trace collection and `development/operator_performance_optimizing.mdx` for operator benchmarks. |

Cross-check the recommendation with the coordinator KBs, MindIE KB, pinned source and installed runtime. Log the revision, path/section, applicable conditions and one testable change in `KNOWLEDGE_LOG.md`. Reuse that lookup until the question or revision changes. If a page is missing or conflicts with the runtime, record the gap and verify locally. Never infer unsupported status from missing documentation or claim a gain without a matched trial.

## S3.5 baseline diagnosis

Start from the verified S3 service and its unprofiled P and D results. Preserve the original evidence. Use a separate trial directory for diagnostics and each fix.

1. **Capture P and D separately.** Have the service owner collect short, warmed `msprof` or `torch_npu.profiler` traces on the S3 deployment with the frozen inputs and concurrency. Sample representative prefill chunks and sustained decode after prefix warmup. Record actual batch shapes, reuse, ranks, streams and time ranges. Reuse matching traces only for the shapes they cover. Keep trace export and heavy analysis outside capture. Check for profiler distortion before attributing small differences.
2. **Account for the critical path.** Align host scheduling and kernel launches with device work and peer ranks. Separate queueing, synchronization and uncovered device gaps. For MoE, follow routing, dispatch, collectives, combine and waits for peers. Inspect Attention, Indexer where present, and KV reads, writes, layout and quantization. Measure exposed time per comparable chunk or decode step without double-counting overlap. Narrow unexplained intervals with targeted tracing before blaming host or device.
3. **Audit S2 patches against the traces.** Map hot calls to the deployed diff and check their frequency. Look for fallback paths, repeated conversions, redundant cache movement and host readbacks. Test the largest actionable cost first with one reversible change. Preserve precision and model semantics. Keep optional features in S4 and new performance kernels in S5.
4. **Verify and hand off.** Recheck affected gates and one real answer after a fix. Reprofile the changed path, then retest affected phases with instrumentation off under the [measurement rules](gates.md#tuning-checks-s3s5). Retest both phases for shared changes. Keep a verified improvement or roll back. If no fix is justified, document why and retain S3. Follow the [S4 handoff](gates.md#s35-handoff) before stacking features.

## Diagnose a tie or regression

Use profiling whenever it can guide the next change. For a baseline fix or feature, investigate a flat or worse result on each affected phase before closing the investigation. A speedup in P does not explain a regression in D.

1. **Compare the same work.** Keep the unprofiled AISBench results. Have the service owner collect short, warmed control and candidate traces with `msprof` or `torch_npu.profiler` in separate diagnostic windows. Reuse matching traces. Match the frozen workload and deployment except for the change under test. Check actual batches, cache reuse and any coupled changes. If a dependency also changed, isolate it or limit the finding to the combination.
2. **Prove execution and account for time.** Locate the expected calls on the host and device timelines. Quantify coverage and fallback at the measured shapes. Compare time per equivalent batch or delivered token on the critical rank and its peers. Show where time was saved, added or hidden by overlap. Include exposed copies, synchronization, idle gaps and communication. Flags, stack samples and summed kernel durations alone cannot establish this.
3. **Test the explanation.** For graphs, compare replay coverage with refresh and copy costs. For overlap, measure concurrent work and waits at the join. For near-zero speculative acceptance, check proposals and verification against the same committed history, positions and KV state. Separate draft and verify cost per committed token. Investigate unexpected counters even when the feature ran.
4. **Resolve or keep open.** If dispatch is missing, falls back unexpectedly or reveals a defect, correct it, recheck affected gates, profile the fix and retime without instrumentation. Reuse valid unprofiled results for unchanged builds and settings. Repeat a matched comparison if noise could explain the difference. Cite both traces, the mechanism and unprofiled measurements for any no-gain verdict. If capture fails, distorts the path or leaves the cause unclear, record the gap and next test. Continue independent work with the verified control.

## S4: choose the execution path

| Order | What to test | Evidence before moving on |
| --- | --- | --- |
| 1. Parallelism | Compare feasible splits on the same devices. Check head/expert divisibility and group mapping. Test prefill CP for long-input work and decode CP for replicated KV/index storage separately. | Check cross-rank causal bounds, global selection, merge precision, communication and draft acceptance. Establish a control at the chosen topology. |
| 2. Attention and state | Separate prefill, decode and verify. Check which backend runs at actual lengths, batch shapes, page layouts and sparsity. For sparse paths, look for redundant ranking, expanded indices or reusable selection. | Preserve masking, precision and window semantics. Verify actual dispatch and fallback around transitions with [G3](gates.md#g3-state-graph-speculation). |
| 3. Scheduling | At fixed concurrency vary prefill chunk and admission limits independently. Check the per-rank chunk after partitioning. | Queueing, actual batch sizes, preemption, TTFT and peak memory. Do not use mixed traffic as P/D evidence. |
| 4. Graphs | Compare eager with decode replay, then prefill if applicable. Choose buckets from actual per-rank batches. Check how indices, page tables and valid lengths refresh between replays. | Record replay vs fallback, alignment, padding and memory. Recheck when topology or speculation changes. |
| 5. Speculation | Check draft weights and positions. Inspect draft decode, target verify and draft extension separately. Compare fixed vs compact verification where supported and check safe reuse of shared computations. | Check commit/rollback, actual verified vs padded rows, acceptance length/rate, TPOT and throughput against non-speculative decode at target load. |
| 6. Multi-stream and overlap | Isolate scheduling, transfers, communication and shared-expert overlap. Test shared-expert fusion separately in S5. Speculation is optional. | Compare overlap off/on. Check stream joins during capture, buffer lifetime, concurrent outputs and replay. |
| 7. Communication and MoE | Compare collectives and dispatch/combine, including padded buffer capacity. Test EPLB or redundant experts only on measured routing skew. | Same EP topology off/on. Check routing weights, packed storage and graph addresses after migration. Include migration cost and tail latency. |

## S5: improve and confirm the operating point

- **Reuse first.** Check the [operator catalog](operator-catalog.md) and [related fixes](model-contract.md#related-prs). Verify actual dispatch, scaling, clipping order, rounding, padded rows and fallback for the installed version.
- **Profile P and D separately.** Trace the critical rank and its peers through host preparation, launches, collectives and device idle gaps. Count only exposed time. A shorter host step can overlap an unchanged device step.
- **Remove redundant work.** Check repeated casts, transposes and index expansion. Fold constants or prepack weights at load time only after checking every consumer, including cached and draft paths. Preserve an unfused control. Write new performance kernels only for remaining measured gaps. Verify service gains without profiling.
- **Host.** For exposed stalls, trace data-dependent indexing, scalar reads and device-to-host copies. Check whether valid metadata already exists where it is consumed and how it stays current. For input starvation, isolate tokenization, output processing and process affinity within assigned CPUs. Leave host-wide settings untouched.
- **Capacity and load.** Inspect redundant KV, index and workspace allocations before sizing the final graph, draft and communication buffers. Measure capacity separately from same-load speed and maximum eligible throughput. Tune batch limits and admitted requests one at a time.
- **Search and accept.** Freeze the server for each client sweep. Start at the agreed point (default C32/N64). If latency misses, try lower concurrency; if it passes, increase and refine near the boundary. Do not sweep when fixed. Keep at least one full batch; if more requests are needed, freeze a new dataset and rerun the control. Compare finalists against matched controls at the same concurrency using [the measurement gates](gates.md#tuning-checks-s3s5). Retain the original point and report the best observed eligible results, not a theoretical maximum.
