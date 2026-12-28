# S3.5–S5 tuning guide

Before S3.5–S5, including resume, check the verified control with PM. Require G1, G3 and G4, including [one real answer](gates.md#one-real-answer-s2s3). Keep [G2](gates.md#g2-gpqa-diamond-accuracy) pending for S6. Tune only the assigned direction. Change one factor in a private trial, preserve the control and record rollback. Recheck affected gates and the answer after inference changes. A failed candidate returns to its owner for repair. PM may continue independent work with a healthy control.

## Native profiling

1. **Capture through SGLang first.** The [service owner](adaptation.md#device-ownership) checks the deployed version's Ascend guide and uses the [native capture case](../assets/README.md#native-profiling) with existing AISBench traffic. Use `python3 -m sglang.profiler` or the server's `/start_profile` API. Verify actual NPU events, phase, rank coverage and export completion. Keep [formal timing](gates.md#tuning-checks-s3s5) separate.
2. **Analyze with Ascend tools first.** Read the official per-rank exports, step and kernel summaries and timeline. Use MindStudio Insight or a compatible official CLI such as msprof-analyze for the relevant format. Use `llm-torch-profiler-analysis` from the checkout only as a reference after checking format support. CUDA examples and their accuracy checks do not define this workflow.
3. **If blocked**, record the command, version, error or missing evidence. Resolve authentication, configuration and export issues first. If native capture is unsupported, use the installed Ascend `msprof` workflow for the owned job. Do not inject scheduler hooks or build custom collectors, load generators or database analyzers. If the official tools still cannot answer a specific question, report the gap and get explicit user approval before any minimal supplemental instrumentation. Continue independent work.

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

Start from the verified S3 service and its unprofiled P and D results. Preserve the original evidence. Use a separate trial directory for diagnostics and each fix.

1. **Capture P and D separately.** Follow [native profiling](#native-profiling) on the warmed S3 deployment with the frozen inputs and concurrency. Sample representative prefill chunks and sustained decode after prefix warmup. Record actual batch shapes, reuse, ranks, streams and time ranges. Reuse matching traces only for the shapes they cover. Keep trace export and heavy analysis outside capture. Check for profiler distortion before attributing small differences.
2. **Account for the critical path.** Align host scheduling and kernel launches with device work and peer ranks. Separate queueing, synchronization and uncovered device gaps. For MoE, follow routing, dispatch, collectives, combine and waits for peers. Inspect Attention, Indexer where present, and KV reads, writes, layout and quantization. Measure exposed time per comparable chunk or decode step without double-counting overlap. Narrow unexplained intervals with targeted tracing before blaming host or device.
3. **Audit S2 patches against the traces.** Map hot calls to the deployed diff and check their frequency. Look for fallback paths, repeated conversions, redundant cache movement and host readbacks. Test the largest actionable cost first with one reversible change. Preserve precision and model semantics. Keep optional features in S4 and new performance kernels in S5.
4. **Verify and hand off.** Recheck affected gates and one real answer after a fix. Reprofile the changed path, then retest affected phases with instrumentation off under the [measurement rules](gates.md#tuning-checks-s3s5). Retest both phases for shared changes. Keep a verified improvement or roll back. If no fix is justified, document why and retain S3.

### S3.5 handoff

Before S4 or on resume, PM checks `BOTTLENECKS.md` against both S3 results. For each phase link the trace, critical path, S2 patch audit, fixes and unprofiled retests. Identify the verified S4 control. Use the [template](state-templates.md#bottlenecksmd) only when creating the record. Assign an owner and next test to unexplained intervals. Repair failed or unrepresentative captures and retry only the affected windows. Keep missing evidence open and continue independent work.

## Diagnose a tie or regression

Use profiling to guide the next change. Investigate a tie or regression in each affected phase, including after a baseline fix.

1. **Compare the same work.** Use the [baseline trace method](#s35-baseline-diagnosis) for both paths. Match the deployment except for the change under test. If a dependency also changed, isolate it or limit the finding to the combination.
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
- **Profile P and D separately.** Apply the [baseline trace method](#s35-baseline-diagnosis) to the selected deployment after existing fusions. Reuse valid traces for unchanged paths. Prioritize remaining exposed time on the critical path.
- **Remove redundant work.** Check repeated casts, transposes and index expansion. Fold constants or prepack weights at load time only after checking every consumer, including cached and draft paths. Preserve an unfused control. Write new performance kernels only for remaining measured gaps. Verify service gains without profiling.
- **Host.** For exposed stalls, trace data-dependent indexing, scalar reads and device-to-host copies. Check whether valid metadata already exists where it is consumed and how it stays current. For input starvation, isolate tokenization, output processing and process affinity within assigned CPUs. Leave host-wide settings untouched.
- **Capacity and load.** Inspect redundant KV, index and workspace allocations before sizing the final graph, draft and communication buffers. Distinguish submitted requests, admitted requests and active rows per group. Tune one limit at a time. Report capacity separately from same-load speed and maximum eligible throughput.
- **Search and accept.** Freeze the server for each client sweep. Start at the agreed point. If latency misses, try lower concurrency. If it passes, increase and refine near the boundary. Do not sweep a fixed load. Keep at least one full batch. If more requests are needed, freeze a new dataset and rerun the control. Verify finalists against matched controls at the same concurrency in alternating AB/BA order. Retain the original point and report the best observed eligible results or the misses.
