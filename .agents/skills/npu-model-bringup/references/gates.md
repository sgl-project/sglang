# Correctness and performance gates

## Evidence rules

- Every conclusion in `reports/gates.md` must point to a concrete artifact: path, script, command, exit code, and SHA256 (where applicable).
- Keep verified evidence in the coordinator's `trials/<trial-id>/`. Label any target-only raw files explicitly. Preserve earlier attempts and use a new trial ID for reruns.
- Use the locked `ENDSTATE.md` criteria. Only explicit prospective user changes may alter them.
- Check the producer exit, logs, gate result and cleanup. A detached launch or SSH disconnect leaves completion unverified.
- Cite the workload digest and actual lengths, concurrency, reuse and sampling with any rate or ratio.

## G1 Loader / Config

Check:

- Parse architecture, dtype, tokenizer and any quantization metadata from the actual checkpoint. Check nested configs and per-layer overrides.
- SGLang model class resolves for this architecture; model instantiation/weight-load path reached.
- Account for every checkpoint key. Record exact missing or unexpected keys and explain intentional exclusions such as non-text towers or separate draft weights. Verify all required text weights loaded.
- Inventory each quantization scheme and missing operators. Check precision per projection before merging weights. Verify scales, offsets, packing, shard order, activation scaling and clipping order against the reference. Keep incompatible projections separate. Check the installed operator package version, signature and layout.
- Reuse matching S2 evidence. Verify loading and required dispatch on the serving revision using load logs, effective settings and execution evidence. CPU checks or a correct answer alone cannot prove dispatch. Use targeted checks for remaining gaps on the active path. G1 requires no per-operator test suite.

Evidence: `trials/<id>/results/g1_*.log` (or json), key mapping report, `gates.md` entry with verdict + path.

## G2 GPQA-Diamond accuracy

In S6, run the full `gpqa_diamond` dataset once on the final inference path with the E0 EvalScope setup and the agreed script settings. Let EvalScope grade each prediction, including answers that reach the output cap.

- **At or above the threshold (default 80%):** accept the final native `accuracy/mean`. Timeouts, retries or length limits alone do not invalidate a passing score or require a rerun.
- **Below the threshold:** check whether missing results, request failures or configuration errors affected the measurement. Fix an invalid evaluation before repeating it. For a valid low score, diagnose the model and rerun after repair.

Record the native report, settings and verdict. If no final score is available, reconcile the original job. Do not score partial progress or combine attempts.

## G3 State, Graph, Speculation

Reuse successful checks. Pick a short case relevant to the active path. If it succeeds, move on. Investigate observed failures such as invalid state, non-finite values or stalled requests, not differences in wording or token IDs.

- **Batch changes:** let a short request finish while a longer one keeps decoding. Check that both complete correctly and a new request can run.
- **Cache and isolation:** try a page boundary, a prefix hit or slot reuse. Check positions and request isolation.
- **Graphs or speculation:** try a partial batch or partial draft acceptance. Check the path that ran, valid rows and committed state.

If a capacity limit avoids a hang, report the tested range and keep the underlying defect open.

## G4 Serving end-to-end

- Before traffic check startup logs, `/health` or `/health_generate`, `/server_info`, model identity, parallelism and cache settings. Verify [one real answer](#one-real-answer-s2s3) through the actual tokenizer. This establishes serving readiness.
- For performance trials, separate startup, compilation and warmup from formal timing. Take `/metrics` snapshots before and after. Record actual batch and queue counts, preemptions, KV use, throughput and applicable p50/p95 and available tail latency. Explain any preemption before claiming stability. Use [formal timing](#tuning-checks-s3s5) for eligibility. Smoke and diagnostic requests need no benchmark score.

### One real answer (S2–S3)

Reuse a completed, checkable S2 answer from the same deployment. Otherwise ask once. Run the example under `$REMOTE_TRIAL` on the serving side with the verified ID and loopback port, then return `reply.json` to the local trial.

```bash
curl -qfsS --noproxy '*' http://127.0.0.1:30000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"<served-id>","messages":[{"role":"user","content":"I had 12 apples and gave away 5. How many remain? Answer briefly."}],"max_tokens":512}' \
    -o reply.json
```

Check the HTTP result, `choices[0].finish_reason` and `choices[0].message.content`. The final answer must be complete, coherent and correct for the question (here, seven apples; wording may vary). HTTP 200 alone, an empty answer, a loop or unrelated text is not a pass. If cut off, allow more output and retry. Investigate genuine failures before tuning. This is a serving check, not an accuracy score; leave G2 pending.

Evidence: `serve/startup.log`, `serve/start.argv`, `serve/server.pid`, request and private response, metrics before/after snapshots, trial `meta.json`.

## Tuning checks (S3–S5)

Start each phase with the official AISBench examples using GSM8K, concurrency 32 (C32), 64 requests (N64) and request rate 0 by default. Tune concurrency above or below 32. Freeze the JSONL and ordered prompt hashes within each comparison group. Require all requested cases to succeed. Use the formal `total` only. The first D prefix report is warmup. Keep the official `gsm8k.json`, `gsm8k_details.jsonl`, timing data, server counter deltas and window audit. Exclude profiled, compiling, incomplete, timed-out, mismatched or unverified windows from control selection and gains. A clean D result cannot validate P or vice versa. An optional native stable summary reuses the same outputs. A valid latency miss is still a useful control.

| Phase | Default workload | Eligibility | Maximize |
| --- | --- | --- | --- |
| P | ~16K input, 1 output, low prefix reuse | TTFT p95 < 6,000 ms | Input tokens/s |
| D | ~16K input, 1,024 outputs, high reuse after native prefix warmup | TPOT p95 < 20 ms | Output tokens/s |

- Target 16K input and preserve the same ordered requests within a comparison group. Small template or tokenizer differences need no trimming or reruns.
- Judge the workload as a whole. Small shared prefixes in P and short page-aligned tails in D are valid. Report actual lengths, cached tokens and hit rates from request details or server counters. Investigate material deviations such as cold D. Never patch, restart or rerun just to reach 0% or 100% reuse.
- If timing is flagged invalid, check the resolved model-level stream setting and raw event times. Keep suspect latency diagnostic; never silence the warning or promote an invalid run.
- Compute TTFT as `first_token_time - start_time` and TPOT as `(last_token_time - first_token_time) / (output_tokens - 1)` for outputs longer than one token. Convert to ms and take the linearly interpolated p95 over all successful formal requests before rounding. Equality misses the strict target. Use physical packages for per-card throughput.
- Within a phase, measure feature gains at matching precision, device set, input digest, request count, concurrency, rate and sampling. Change only the factor under test and its required dependencies. After changing topology, establish a control at the new split. Compare different loads only to choose operating points.
- Rank P and D independently. Each can use different launch and benchmark settings. For each phase, select the highest observed throughput among valid points below its own latency limit. If none qualify, report that phase's miss and closest valid measurement. Preserve the other phase's result. Never add the rates or imply that independently measured peaks are simultaneous.
- Verify G1, G3 and G4 for each retained deployment. Defer G2 to S6. Before claiming tuning is complete, report tested concurrency levels, the eligible point or miss, and why the search stopped for each phase.

## Feature outcomes

PM checks each affected phase against its **original** prediction and primary artifacts. Verify the deployment and patch hashes, effective path, quality, comparable uninstrumented windows and rollback. Record the retained configuration separately from the verdict in `BOTTLENECKS.md`. A faster operator alone cannot establish a service gain.

| Verdict | Required evidence and action |
| --- | --- |
| **Open** | Keep the item open for missing evidence, invalid timing, lost coverage, hangs, unexplained differences or pending repairs. If the hypothesis fails, use paired traces to revise the explanation or choose a different test. Rollback alone leaves the diagnosis open. |
| **Met** | The intended path ran. Valid service measurements meet the predicted improvement or guardrail, and execution evidence explains the effect. Verify unexpected gains. A predicted regression or a passing guardrail alone cannot qualify a failed optimization. |
| **Limited** | The feature works. Valid service results, matched A/B traces and a one-factor test explain the shortfall at this load. Repair and retest defects in the feature first. A measured cost outside its implementation may remain. Report its effect and scope. Log timings or an isolated kernel result alone are insufficient. |
| **Blocked** | A specific external dependency or authorization boundary prevents the next test. Record owner, evidence and resumption condition. Continue independent work on the known-good control. No performance verdict. |

**Separate scheduling from closure.** Only remove an item from `open_diagnoses` when **all affected phases** are `met` or `limited`. Keep the owner, missing evidence and next test for unresolved items. Do not build on an unverified change. Once the candidate is isolated, PM may pursue independent work on a verified control. Resolve shared correctness, stability or measurement issues before relying on any affected path.

Document inapplicability with evidence. Missing code, a rejected flag or a failed test does not establish inapplicability. An unmet SLO remains a miss even when a feature works.
