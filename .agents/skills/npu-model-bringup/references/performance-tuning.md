# S3.5–S5 tuning guide

Before S3.5–S5, including resume, check the verified control with PM. Require G1, G3 and G4, including [one real answer](gates.md#one-real-answer-s2s3). Keep [G2](gates.md#g2-gpqa-diamond-accuracy) pending for S6. Tune only the assigned direction. Change one factor in a private trial, preserve the control and record rollback. Recheck affected gates and the answer after inference changes. A failed candidate returns to its owner for repair. PM may prepare independent work while the owner investigates. Use the [expected gain and repair procedure](#expected-gain-and-repair) for each change.

## Native profiling

The [service owner](adaptation.md#device-ownership) chooses **one** SGLang entry point per diagnostic window. Both trigger the same server profiler. Check the [deployed version's Ascend guide](#official-sources) for supported modes, stage filters and authentication. Use a private output directory visible to the server. Provide `SGLANG_ADMIN_API_KEY` securely to the server and the authorized profiling client. Never print the key or pass it in command arguments.

Replay the matching [AISBench case](measurement.md#aisbench) separately from [formal timing](gates.md#tuning-checks-s3s5). Profile warmed P chunks or sustained D steps after native prefix warmup. Keep enough traffic running to cover the window. Neither entry point generates inference requests.

### Fixed forward steps in the serving environment

Use [profile.sh](../assets/profile/profile.sh) when the client shares the server's SGLang environment and output path. The script runs `exec python3 -m sglang.profiler` with `--num-steps 5`. Capture ends automatically after five forward steps. The service keeps running. Do not send `/stop_profile`.

Check `python3 -m sglang.profiler --help` on that build. Keep the script in the local trial under `scripts/<full-model-name>/profile/` and [stage the verified copy](state-templates.md#artifact-transfer). Run from its model directory in the serving container. Use separate fresh `P` and `D` output paths visible to the server.

```bash
export SGLANG_TORCH_PROFILER_DIR="${REMOTE_TRIAL:?}/profiles/P"
bash profile/profile.sh
```

### Direct HTTP control

Use HTTP to coordinate with existing traffic, set fields the module omits or control a verified service without the matching Python client. Use loopback or an authorized loopback tunnel. The example uses `SGLANG_TORCH_PROFILER_DIR` set **on the server before launch**. To separate windows on an existing service, pass a fresh absolute server-side `output_dir` in each start request. On Ascend, SGLang maps the `GPU` activity to the NPU.

For an event-bounded window, confirm this build supports manual stop. In a separate control terminal, start once when the target phase is active. End the window after the event, even if the diagnostic workload fails. Stop only a capture you started. For a fixed window add `"num_steps": 5` to the start body and **omit the stop request**.

```bash
set +x
set -eo pipefail
url=http://127.0.0.1:30000
: "${SGLANG_ADMIN_API_KEY:?}"
printf 'Authorization: Bearer %s\n' "$SGLANG_ADMIN_API_KEY" |
    curl -qfsS --noproxy '*' -H @- -H 'Content-Type: application/json' \
        --data '{"activities":["CPU","GPU"],"record_shapes":true,"with_stack":false}' \
        "$url/start_profile"
```

**Manual mode only.** End the capture in the same shell after the target interval.

```bash
: "${SGLANG_ADMIN_API_KEY:?}"
printf 'Authorization: Bearer %s\n' "$SGLANG_ADMIN_API_KEY" |
    curl -qfsS --noproxy '*' -H @- -X POST "$url/stop_profile"
```

### Verify and analyze

A successful response does not prove export completion. Wait for parsing, check server logs and verify per-rank `*_ascend_pt/ASCEND_PROFILER_OUTPUT/` results for the requested phase and actual NPU events. Check the slow rank and its communication peers. Analyze large exports on the target with compatible official tools such as msprof-analyze. Use MindStudio Insight for `trace_view.json` and inspect available `kernel_details.csv`, `operator_details.csv` and `step_trace_time.csv`. Save conclusions, supporting numbers and the [raw file index](state-templates.md#artifact-transfer) under `$LOCAL_TRIAL/profiles/`. Reparse incomplete exports on a copy only. Use `llm-torch-profiler-analysis` only as a reference after checking format support. Its CUDA examples and accuracy checks do not define this workflow.

If blocked, record the sanitized command, version, error or missing evidence. Fix authentication, configuration and export issues first. If native capture is unsupported, use the installed Ascend `msprof` workflow for the owned job. Do not inject scheduler hooks or build custom collectors, load generators or database analyzers. If official tools cannot answer a specific question, report the gap and obtain explicit user approval before minimal supplemental instrumentation. Continue independent work.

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
4. **Verify and hand off.** Apply the [repair and retest procedure](#expected-gain-and-repair). Keep verified improvements or roll back. If no baseline fix is justified, document the evidence and retain S3.

### S3.5 handoff

Before S4 or on resume, PM checks `BOTTLENECKS.md` against both S3 results. For each phase link the trace, critical path, S2 patch audit, fixes and unprofiled retests. Identify the verified S4 control. Use the [template](state-templates.md#bottlenecksmd) only when creating the record. Repair failed or unrepresentative captures and retry only the affected windows. Return actionable gaps to their owners before handoff.

## Expected gain and repair

**Before changing code or launch settings**, use the control trace to identify the work to remove and its exposed cost per chunk or committed token. Give PM a prediction for each affected phase: which trace interval should shrink, how throughput or latency should change, and what must not regress. Estimate a range when the evidence supports one. Otherwise state a falsifiable prediction, not a universal percentage. Do not revise it to fit the result.

Apply this to S3.5 fixes and every S4/S5 optimization. Investigate a smaller gain than expected, a tie, a regression, missing local savings or disagreement between a short trace and formal results **on this item**. Evaluate the feature separately from the service latency target.

1. **Match the work.** Reuse or [capture](#native-profiling) warmed control and candidate traces. Check the actual calls, coverage, fallback, shapes and cache reuse. Isolate coupled changes or evaluate the combination. If results disagree, check tail batches, queueing, sampling bias and profiler interference. Alternate unprofiled runs if noise could explain the delta.
2. **Find the blocking dependency.** Align the slow rank and its peers across host calls, device streams and collectives. Follow the last completed work to the next delayed launch. Map the wait to the deployed source line or effective launch option. Quantify saved and added time excluding overlap. A larger `Free` bucket, a call count or a sum of kernel durations is not a cause.
3. **Test one explanation.** Predict which wait or operation should change, then isolate one factor. For communication, distinguish late peer arrival from host readback before dispatch. For graphs, compare replay coverage against metadata refresh and copies. For overlap, measure work hidden before the join. For low speculative acceptance, align history, positions and KV state and separate proposal and verification cost per committed token. If the predicted effect is absent, revise the hypothesis rather than repeating the same capture.
4. **Repair and verify.** Correct the launch script if effective options or shapes prevent the intended path. Fix the implementation for fallback, redundant work or synchronization. Preserve semantics and precision. Recheck affected gates and one real answer, reprofile the changed path, then retime without instrumentation under the [same workload](gates.md#tuning-checks-s3s5). Retest both phases for shared changes. If the expected gain is still missing, follow the remaining exposed cost and repeat until the [outcome criteria](gates.md#feature-outcomes) are met.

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

When adapting [serve.sh](../assets/serve/serve.sh), check effective sizes after partitioning. Its 30,720-token chunk splits into 1,920 per attention group. Use `fused_op_max_tokens_per_rank` only on compatible revisions. Size `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` for actual fused decode rows including speculative verification and graph padding. Test `SGLANG_NPU_USE_MULTI_STREAM` only on a path that consumes it and try `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` separately.

## S5: improve and confirm the operating point

- **Reuse first.** Check the [operator catalog](operator-catalog.md) and [related fixes](model-contract.md#related-prs). Verify actual dispatch, scaling, clipping order, rounding, padded rows and fallback for the installed version.
- **Profile P and D separately.** Apply the [baseline trace method](#s35-baseline-diagnosis) to the selected deployment after existing fusions. Reuse valid traces for unchanged paths. Prioritize remaining exposed time on the critical path.
- **Remove redundant work.** Check repeated casts, transposes and index expansion. Fold constants or prepack weights at load time only after checking every consumer, including cached and draft paths. Preserve an unfused control. Write new performance kernels only for remaining measured gaps. Verify service gains without profiling.
- **Host.** For exposed stalls, trace data-dependent indexing, scalar reads and device-to-host copies. Check whether valid metadata already exists where it is consumed and how it stays current. For input starvation, isolate tokenization, output processing and process affinity within assigned CPUs. Leave host-wide settings untouched.
- **Capacity and load.** Inspect redundant KV, index and workspace allocations before sizing the final graph, draft and communication buffers. Distinguish submitted requests, admitted requests and active rows per group. Tune one limit at a time. Report capacity separately from same-load speed and maximum eligible throughput.
- **Search and accept.** Freeze the server for each client sweep. Start at the agreed point. If latency misses, try lower concurrency. If it passes, increase and refine near the boundary. Do not sweep a fixed load. Keep at least one full batch. If more requests are needed, freeze a new dataset and rerun the control. Verify finalists against matched controls at the same concurrency in alternating AB/BA order. Retain the original point and report the best observed eligible results or the misses.
