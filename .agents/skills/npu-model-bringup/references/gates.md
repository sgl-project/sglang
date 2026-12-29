# Correctness and performance gates

## Evidence rules

- Every conclusion in `reports/gates.md` must point to a concrete artifact: path, script, command, exit code, and SHA256 (where applicable).
- Keep [verified evidence](state-templates.md#artifact-transfer) in the coordinator's `trials/<trial-id>/`. Label any target-only raw files explicitly. Preserve earlier attempts and use a new trial ID for reruns.
- Use the locked `ENDSTATE.md` criteria. Only explicit prospective user changes may alter them.
- Check the producer exit, logs, gate result and cleanup. A detached launch or SSH disconnect leaves completion unverified.
- Cite the workload digest and actual lengths, concurrency, reuse and sampling with any rate or ratio.

## G1 Loader / Config

Check:

- Parse architecture, dtype, tokenizer and any quantization metadata from the actual checkpoint. Check nested configs and per-layer overrides.
- SGLang model class resolves for this architecture; model instantiation/weight-load path reached.
- Account for every checkpoint key. Record exact missing or unexpected keys and explain intentional exclusions such as non-text towers or separate draft weights. Verify all required text weights loaded.
- Inventory each quantization scheme and missing operators. Check precision per projection before merging weights. Verify scales, offsets, packing, shard order, activation scaling and clipping order against the reference. Keep incompatible projections separate. Check the installed operator package version, signature and layout.
- Reuse matching S2 evidence. Verify loading and required dispatch on the serving revision using load logs, effective settings and execution evidence. CPU checks or a correct answer alone cannot prove dispatch. Use [targeted checks](adaptation.md#s2-adaptation) for remaining gaps on the active path. G1 requires no per-operator test suite.

Evidence: `trials/<id>/results/g1_*.log` (or json), key mapping report, `gates.md` entry with verdict + path.

## G2 GPQA-Diamond accuracy

**S6 only, before shutdown.** During S3–S5, keep `G2=pending` and use the [G4 answer check](#one-real-answer-s2s3). A run that stops before S6 has no formal accuracy result.

**Only EvalScope on the full served model decides accuracy.** Follow the [S6 script instructions](measurement.md#s6-evaluation) with the exact tool and data prepared by E0. Use `gpqa_diamond` (evaluation split `train`), 198 questions, zero-shot, one prediction each, seed 42, built-in rule grading and primary metric `accuracy/mean`. No subset, reused predictions, external judge, manual scoring or best-of retries. AISBench GSM8K is performance only.

1. Lock the served model, quantization, topology, template and sampling. Use `eval_batch_size=16` and `max_tokens=65536` (an output cap, not a forced length). Default to `temperature=1.0`, `top_p=0.95` and omit `top_k`. Check `/server_info`, the served ID and room for the longest rendered prompt **plus** 65,536 output tokens. Confirm a real request reaches a final answer. Resolve insufficient context or silent clamping before evaluation.
2. Run once on the full, uninstrumented service, separately from load tests. Require the correct model and dataset, 198 requested, successful and scored, no execution errors or truncation, and a finite native accuracy. Keep incorrect and unparseable completed answers in the native score. Never remove difficult questions. Check `execution_summary`, the primary metric, predictions and reviews, not shell success alone.
3. **Pass** if valid accuracy is ≥70% (at least 139/198). **Fail** if valid and below 70%. Only an explicit user decision before testing may replace the floor. Match the trial script to that threshold before execution. For a low score [diagnose the cause](precision-debugging.md), repair and rerun all 198.
4. **Invalid** if data, configuration, service, scorer, output budget or report is incomplete or wrong. Repair and repeat in a fresh trial, preserving both attempts. Reserve `blocked` for a genuine external dependency. No independent inference engine or matching logits are required. Token, logprob and tensor comparisons are diagnostic only.

Evidence: E0 receipt digest, model and serving revision, client script, producer exit, `configs/`, `predictions/`, `reviews/`, `reports/*/gpqa_diamond.json`, hashes, count, accuracy and verdict in `reports/gates.md`. A changed inference path needs its own G2 before acceptance; reuse a verified unchanged run.

## G3 State, Graph, Speculation

Check the enabled paths for actual state corruption, not word-for-word repeatability. Fail on demonstrated wrong state, invalid positions, cross-request leakage, non-finite model values or incorrect commit/rollback. Different token IDs, scores or reasoning text alone, even at temperature zero, are not a failure. Do not start a determinism investigation unless explicitly requested or supported by a separate defect. Rerun affected checks when switching paths.

- **State and prefix reuse** — Verify the same consumed prefix, expected positions and cache accounting on fresh and cached prompts at two or more lengths. Check routing to the same cache and the number of reusable complete pages before interpreting a miss. Exercise whole vs chunked prefill and lengths just below, at and above the relevant page, window or compression boundary. Check logical positions, physical slots and multi-turn recurrent state or checksums where applicable.
- **Isolation**: compare sequential and concurrent requests with different lengths. Check state after cancellation, release and slot reuse when changing allocation or scheduling.
- **Graph replay** — Reuse existing evidence for valid row mapping, state refresh and [served replay](performance-tuning.md#verify-served-replay). Include partial batches and idle ranks where applicable. When replay or distributed scheduling changes, cover a transition where requests finish at different lengths and rows are reassigned. Check forward progress, actual buckets, fallback, padding and stale state.
- **Speculation**: compare state transitions with non-speculative decoding on the same committed history. Check draft, target verification and draft extension. After partial acceptance, rejection or EOS, verify committed length, KV positions and rollback. Record acceptance rate and length. Recheck graph interactions when changed.

Evidence: comparison scripts/results, graph-mode toggle logs, acceptance-rate log, checksum files.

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

Start each phase with the [official AISBench examples](measurement.md#aisbench) using GSM8K, concurrency 32 (C32), 64 requests (N64) and request rate 0 by default. Tune concurrency above or below 32. Freeze the JSONL and ordered prompt hashes within each comparison group. Require all requested cases to succeed. Use the formal `total` only. The first D prefix report is warmup. Keep the official `gsm8k.json`, `gsm8k_details.jsonl`, timing data, server counter deltas and [window audit](measurement.md#warmup-and-timing-audit). Exclude profiled, compiling, incomplete, timed-out, mismatched or unverified windows from control selection and gains. A clean D result cannot validate P or vice versa. An optional native stable summary reuses the same outputs. A valid latency miss is still a useful control.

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
- Verify G1, G3 and G4 for each retained deployment. Defer G2 to S6. Require [search evidence](performance-tuning.md#search-concurrency-per-phase) before claiming tuning is complete.

## Feature outcomes

PM checks each affected phase against its **original** [prediction](performance-tuning.md#expected-gain-and-repair) and primary artifacts. Verify the deployment and patch hashes, effective path, quality, comparable uninstrumented windows and rollback. Record the retained configuration separately from the verdict in [BOTTLENECKS.md](state-templates.md#bottlenecksmd). A faster operator alone cannot establish a service gain.

| Verdict | Required evidence and action |
| --- | --- |
| **Open** | Default until verified. Missing or invalid timing, lost coverage, [hangs](adaptation.md#hangs-during-serving-or-evaluation), unexplained deltas, a falsified hypothesis or a pending repair require another test on this item. Keep the known-good control available. A rollback leaves the diagnosis open. |
| **Met** | The intended path ran. Valid service measurements meet the predicted improvement or guardrail, and execution evidence explains the effect. Verify unexpected gains. A predicted regression or a passing guardrail alone cannot qualify a failed optimization. |
| **Limited** | The feature works. Valid service results, matched A/B traces and a one-factor test explain the shortfall at this load. Repair and retest defects in the feature first. A measured cost outside its implementation may remain. Report its effect and scope. Log timings or an isolated kernel result alone are insufficient. |
| **Blocked** | A specific external dependency or authorization boundary prevents the next test. Record owner, evidence and resumption condition. Continue independent work on the known-good control. No performance verdict. |

Only remove the item from `open_diagnoses` when **all affected phases** are `met` or `limited`. Until then, return missing checks to the owner and withhold advancement and stacking. A verified independent cost can remain in [the whole-model summary](state-templates.md#bottlenecksmd) after closure. Follow [PM's scope decision](../SKILL.md#whole-model-decisions) before assigning work on it.

Document inapplicability with evidence. Missing code, a rejected flag or a failed test does not establish inapplicability. An unmet SLO remains a miss even when a feature works.
