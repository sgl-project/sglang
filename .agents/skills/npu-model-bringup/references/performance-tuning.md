# S4/S5 tuning guide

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
| Investigate remaining hotspots after existing fusions | `optimization/profiling.mdx` for trace collection; `development/operator_performance_optimizing.mdx` for operator benchmarks and optimization. Keep profiling separate from formal timing. |

Cross-check the recommendation with the coordinator KBs, MindIE KB, pinned source and installed runtime. Log the revision, path/section, applicable conditions and one testable change in `KNOWLEDGE_LOG.md`. Reuse that lookup until the question or revision changes. If a page is missing or conflicts with the runtime, record the gap and verify locally. Never infer unsupported status from missing documentation or claim a gain without a matched trial.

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
