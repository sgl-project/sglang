# Gates, Evidence, and State Templates

Read only the section needed for the current decision. For E0 failures see [E0 recovery](e0-recovery.md).

## E0 environment evidence (before S1)

Link the full `E0_RESULT.json` and its SHA256 in `CONTEXT.md` instead of copying its payload. A plan or partial run is not a pass. Record the following in the receipt or supplement missing fields in `CONTEXT.md`:

- MindIE-Agent version/shim path and `mindie doctor --json` outcome (plus remediation if any, e.g. privacy `local-only` reset)
- current client integration and doctor result. A CLI fallback for KB queries still requires a healthy integration.
- `evidence.accuracy`: selected runtime and container ID if applicable, EvalScope version and executable, GPQA-Diamond revision, directory, data digest and offline sample count (198)
- target alias/IP, verified host key fingerprint, SSH/auth method (no secrets), native `npu-smi` health and occupancy, physical card count and matching logical device nodes
- container ID, image ID, verified mounts and read-only model directory. E0 requires the full host logical device mapping. Restrict later jobs to the authorized IDs even if more are visible.
- container Python, `torch_npu`, CANN, runtime device count, repository pins, AISBench verification, coordinator KBs and any import drift. Verify live port availability and occupation at launch.
- any user-authorized change to scope or acceptance criteria, recorded by PM in `STATE.md`

For a failed E0 step, preserve the original error, exit and evidence and follow [recovery](e0-recovery.md). Reserve a blocked run for a genuine unresolved dependency. Before the target run exists, keep this record on the coordinator.

## S1 contract evidence (before adaptation)

Link the collector summary, `KNOWLEDGE_LOG.md` and the [S1 handoff](model-contract.md#hand-off-decisions-not-raw-files) in the run checkpoint. Check that S2 has actionable gaps, source evidence, operator constraints and an explicit GPQA generation plan. Do not duplicate the scan or mark G1/G2 passed from metadata.

## Tuning checks (S3–S5)

Use the [official AISBench examples](../assets/README.md#aisbench) with GSM8K, C32/N64 and request rate 0 by default. Freeze the JSONL and ordered prompt hashes. Require all requested cases to succeed. Use the formal `total` only. The first D prefix report is warmup. Keep the official `gsm8k.json`, `gsm8k_details.jsonl`, timing data, server counter deltas, warmup and compile audit. Exclude profiled, compiling, incomplete, timed-out or mismatched runs. An optional native stable summary reuses the same outputs. A valid latency miss is still a useful control.

| Phase | Default workload | Eligibility | Maximize |
| --- | --- | --- | --- |
| P | ~16K input, 1 output, low prefix reuse | TTFT p95 < 6,000 ms | Input tokens/s |
| D | ~16K input, 1,024 outputs, high reuse after native prefix warmup | TPOT p95 < 20 ms | Output tokens/s |

- Target 16K input and preserve the same ordered requests across comparisons. Small template or tokenizer differences need no trimming or reruns.
- Judge the workload as a whole. Small shared prefixes in P and short page-aligned tails in D are valid. Report actual lengths, cached tokens and hit rates from request details or server counters. Investigate material deviations such as cold D. Never patch, restart or rerun just to reach 0% or 100% reuse.
- If timing is flagged invalid, check the resolved model-level stream setting and raw event times. Keep suspect latency diagnostic; never silence the warning or promote an invalid run.
- Compute TTFT as `first_token_time - start_time` and TPOT as `(last_token_time - first_token_time) / (output_tokens - 1)` for outputs longer than one token. Convert to ms and take the linearly interpolated p95 over all successful formal requests before rounding. Equality misses the strict target. Use physical packages for per-card throughput.
- Compare like phases with the same workload, precision, input digest, device set and concurrency. For topology trials change only the parallel split and its required dependencies. Establish a fresh control at the chosen split before claiming any subsequent feature gain. A concurrency sweep locates operating points, not a feature speedup.
- Check actual execution and regressions in G1, G3 and G4. Defer G2 to S6. Joint eligibility requires both phases on the same configuration and concurrency apart from phase flags. Report non-dominated points when throughput trades off; never add P and D rates or promote incomplete pairs.
- For each [tuning experiment from S3.5 onward](performance-tuning.md), record the hypothesis, applicability, effective path, patch/config SHA, P and D results or gaps, quality, rollback, decision and next action. A rejected flag alone is not an adaptation attempt. Separate tool errors from experiment failures.
- For a tie or regression, link the [paired profiles and diagnosis](performance-tuning.md#diagnose-a-tie-or-regression) in `BOTTLENECKS.md`. PM checks both traces and the unprofiled results before accepting a workload-specific no-gain conclusion. If evidence is missing, keep the measured delta and record the open question, owner and next check. A failed or invalid run has no performance verdict.

## Evidence rules

- Every conclusion in `reports/gates.md` must point to a concrete artifact: path, script, command, exit code, and SHA256 (where applicable).
- Store raw evidence under `trials/<trial-id>/`; never overwrite an earlier attempt. Re-runs create a new trial id.
- In S1 initialize `ENDSTATE.md` using the [measurement contract](#tuning-checks-s3s5) and [G2 defaults](#g2-gpqa-diamond-accuracy). Fill actual workload digests and serving settings before each comparison. Only explicit prospective user changes may alter criteria.
- Check the actual command exit status, logs, gate results and cleanup. SSH disconnects and detached launches do not prove completion. Reconcile container ID, process group, device occupancy and port before retrying. Never stop another job.
- Cite the workload digest and actual lengths, concurrency, reuse and sampling with any rate or ratio.

## G1 Loader / Config

Check:

- Parse architecture, dtype, tokenizer and any quantization metadata from the actual checkpoint. Check nested configs and per-layer overrides.
- SGLang model class resolves for this architecture; model instantiation/weight-load path reached.
- Account for every checkpoint key. Record exact missing or unexpected keys and explain intentional exclusions such as non-text towers or separate draft weights. Verify all required text weights loaded.
- Inventory each quantization scheme and missing operators. Check precision per projection before merging weights. Verify scales, offsets, packing, shard order, activation scaling and clipping order against the reference. Keep incompatible projections separate. Check the installed operator package version, signature and layout.
- Reuse matching S2 tests and load logs. CPU checks can establish configuration or mapping, not real loading or device dispatch. Verify those on the actual serving revision and rerun what changed. No mandatory CPU simulation before NPU work.

Evidence: `trials/<id>/results/g1_*.log` (or json), key mapping report, `gates.md` entry with verdict + path.

## G2 GPQA-Diamond accuracy

**S6 only, before shutdown.** During S3–S5, keep `G2=pending` and use the [G4 answer check](#one-real-answer-s2s3). A run that stops before S6 has no formal accuracy result.

**Only EvalScope on the full served model decides accuracy.** Follow the [S6 script instructions](../assets/README.md#s6-evaluation) with the exact tool and data prepared by E0. Use `gpqa_diamond` (evaluation split `train`), 198 questions, zero-shot, one prediction each, seed 42, built-in rule grading and primary metric `accuracy/mean`. No subset, reused predictions, external judge, manual scoring or best-of retries. AISBench GSM8K is performance only.

1. Lock the served model, quantization, topology, template and sampling. Use `eval_batch_size=16` and `max_tokens=65536` (an output cap, not a forced length). Default to `temperature=1.0`, `top_p=0.95` and omit `top_k`. Check `/server_info`, the served ID and room for the longest rendered prompt **plus** 65,536 output tokens. Confirm a real request reaches a final answer. Resolve insufficient context or silent clamping before evaluation.
2. Run once on the full, uninstrumented service, separately from load tests. Require the correct model and dataset, 198 requested, successful and scored, no execution errors or truncation, and a finite native accuracy. Keep incorrect and unparseable completed answers in the native score. Never remove difficult questions. Check `execution_summary`, the primary metric, predictions and reviews, not shell success alone.
3. **Pass** if valid accuracy is ≥70% (at least 139/198). **Fail** if valid and below 70%. Only an explicit user decision before testing may replace the floor. Match the trial script to that threshold before execution. For a low score [diagnose the cause](precision-debugging.md), repair and rerun all 198.
4. **Invalid** if data, configuration, service, scorer, output budget or report is incomplete or wrong. Repair and repeat in a fresh trial, preserving both attempts. Reserve `blocked` for a genuine external dependency. No independent inference engine or matching logits are required. Token, logprob and tensor comparisons are diagnostic only.

Evidence: E0 receipt digest, model and serving revision, client script, producer exit, `configs/`, `predictions/`, `reviews/`, `reports/*/gpqa_diamond.json`, hashes, count, accuracy and verdict in `reports/gates.md`. A changed inference path needs its own G2 before acceptance; reuse a verified unchanged run.

## G3 State, Graph, Speculation

Check the enabled paths for actual state corruption, not word-for-word repeatability. Fail on demonstrated wrong state, invalid positions, cross-request leakage, non-finite model values or incorrect commit/rollback. Different token IDs, scores or reasoning text alone, even at temperature zero, are not a failure. Do not start a determinism investigation unless explicitly requested or supported by a separate defect. Rerun affected checks when switching paths.

- **State and prefix reuse**: verify the same consumed prefix, expected positions and cache accounting on fresh and cached prompts at two or more lengths. Exercise whole vs chunked prefill and lengths just below, at and above the relevant page, window or compression boundary. Check logical positions, physical slots and multi-turn recurrent state or checksums where applicable.
- **Isolation**: compare sequential and concurrent requests with different lengths. Check state after cancellation, release and slot reuse when changing allocation or scheduling.
- **Graph replay**: verify valid row mapping and state updates in eager and replay, including a partial batch and idle ranks where applicable. Record actual replay buckets, fallback and padding. Check that stale rows do not affect valid tokens.
- **Speculation**: compare state transitions with non-speculative decoding on the same committed history. Check draft, target verification and draft extension. After partial acceptance, rejection or EOS, verify committed length, KV positions and rollback. Record acceptance rate and length. Recheck graph interactions when changed.

Evidence: comparison scripts/results, graph-mode toggle logs, acceptance-rate log, checksum files.

## G4 Serving end-to-end

- Before traffic check startup logs, `/health` or `/health_generate`, `/server_info`, model identity, parallelism and cache settings. Verify [one real answer](#one-real-answer-s2s3) through the actual tokenizer. This establishes serving readiness.
- For performance trials, separate startup, compilation and warmup from formal timing. Take `/metrics` snapshots before and after. Record actual batch and queue counts, preemptions, KV use, throughput and applicable p50/p95 and available tail latency. Explain any preemption before claiming stability. Use [formal timing](#tuning-checks-s3s5) for eligibility. Smoke and diagnostic requests need no benchmark score.

### One real answer (S2–S3)

Reuse a completed, checkable S2 answer from the same deployment. Otherwise, ask one simple question. For example, in a fresh private trial directory, substitute the verified served ID and loopback port:

```bash
curl -qfsS --noproxy '*' http://127.0.0.1:30000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"<served-id>","messages":[{"role":"user","content":"I had 12 apples and gave away 5. How many remain? Answer briefly."}],"max_tokens":512}' \
    -o reply.json
```

Check the HTTP result, `choices[0].finish_reason` and `choices[0].message.content`. The final answer must be complete, coherent and correct for the question (here, seven apples; wording may vary). HTTP 200 alone, an empty answer, a loop or unrelated text is not a pass. If cut off, allow more output and retry. Investigate genuine failures before tuning. This is a serving check, not an accuracy score; leave G2 pending.

Evidence: `serve/startup.log`, `serve/start.argv`, `serve/server.pid`, request and private response, metrics before/after snapshots, trial `meta.json`.

## Failure triage matrix

| Symptom | First checks | Tools |
| --- | --- | --- |
| CANN/RTS error | First failing operation, installed version and error signature | Rank logs, CANN diagnostics and KBs |
| Hang / HCCL timeout | Last collective per rank, device health, process group | Rank logs, `docker top`, `npu-smi info` |
| Model load / missing keys | Exact unresolved projection and shard | G1, collector evidence, loader source |
| Low GPQA accuracy or proven numerical defect | Verify the harness and final answers, then [localize the defect](precision-debugging.md) if needed | Native report and reviews, fixed history, targeted replay |
| Graph capture failure | Unsupported op, graph buckets, stream joins | Eager control, capture and replay logs |
| OOM | Per-device HBM, KV pool and workspace | `npu-smi info`, allocation logs |
| Server not ready | Startup errors, PID, [listener and ownership](adaptation.md#device-ownership) | `docker top`, health endpoint |

Always append the triage record (hypothesis → fix → rerun gate) to the trial evidence; do not overwrite previous attempts.

## S3.5 handoff

Before S4 or on resume, PM verifies the [baseline diagnosis](performance-tuning.md#s35-baseline-diagnosis) in `BOTTLENECKS.md`. Link each S3 formal result to its P or D trace and measured critical path. Include the S2 patch audit, any fixes and unprofiled retests, and the exact verified control for S4. Record unexplained intervals with an owner and next test. If a capture fails or misses the workload, repair and retry the affected window. Preserve a genuine blocker as a gap and continue independent work. Never mark missing evidence as a completed diagnosis.

## Progress checks

For a repeated investigation, check live trial, PID, port and job state. If running or uncertain, reconcile it and wait; never duplicate or abandon a submission. Otherwise check for a new patch/test or disconfirming evidence. If none, redirect the worker to the next runnable test instead of another scan. If it recurs, end that idle worker and assign a replacement using the checkpoint and failed probe; PM chooses the needed history. Keep unresolved work queued with its own next test. Do not promote, relax a gate or declare a global blocker because one investigation stalled.

## State file templates

### `STATE.md`

```markdown
# Bring-up state
- run_id: <run_id>
- stage: E0|S1|S2|S3|S3.5|S4|S5|S6|blocked
- status: in_progress|waiting_user|blocked|done
- updated_at: <ISO8601>
- model: <full model name>
- target: <alias> / container <container> / weight <path>
- npu_access_mode: <direct|static-only>
- stop_after: <stage or ->
- gates: G1=pending, G2=pending, G3=pending, G4=pending
- current_trial: <trial-id or ->
- workers: <role, worker ID or inline reason, assigned files, evidence path, status>
- in_flight: <unsubmitted | unknown | job ID/PID + receipt | terminal + cleanup evidence>
- last_evidence: <confirmed or falsified fact, path:line or hash>
- phase_pairs: P=<baseline, candidate>; D=<baseline, candidate>; <deferred dependency + next probe>
- open_diagnoses: <feature, phase, BOTTLENECKS.md entry, owner and next check, or none>
- next_action: <one concrete next step>
- blockers: <list with evidence paths>
- waivers: <none | user-confirmed scope changes>
```

### `CONTEXT.md`

```markdown
# Shared anchors
- machine: <IP> (hostname=<hostname>, host_tz=<tz>, container_tz=<tz>)
- container: <name> image_id=<digest> image_labels=<...> mounts=<...>
- repo: <path> commit=<sha> dirty=<yes/no> dirty_diff_sha=<...>
- KB_ROOT: <coordinator-local knowledge root>
- knowledge_repo: <coordinator path and verified revision for cannbot-knowledge>
- sglang_kb_repo: <coordinator path and verified revision for sglang-kb>
- ops_transformer_repo: <path> ref=<CANN-matched branch or master> commit=<sha>
- aisbench_benchmark: <path> commit=<sha> cli_verified=<yes/no>
- aisbench_auto_tools_prefix: <path> commit=<sha> config_sha256=<sha> cli_verified=<yes/no>
- operator_catalog: OPERATOR_CATALOG.md sha256=<...>; missing ops=<n>; kernel_orders=<n>
- knowledge_log: KNOWLEDGE_LOG.md sha256=<...>; queries=<n>; knowledge_gaps=<n>
- runtime: container_python=<ver> host_python=<ver> torch_npu=<ver> CANN=<ver> sglang=<ver>
- import_paths: sglang=<path> sgl_kernel_npu=<path> checkout_drift=<none or evidence>
- weights: <verified path, size and source revision or manifest if available>
- npu_devices: host=<N> visible=<M> authorized=<logical IDs> probe=<IDs and rank mapping> full_topology=<all authorized IDs unless explicitly limited>
- host_inventory: <SSH verification, health, busy IDs, evidence>
- npu_access_mode: <direct | static-only>
- scripts: <path> sha256=<...>
- accuracy: <E0 runtime, EvalScope CLI/version, GPQA-Diamond directory/revision/SHA256, 198 samples>
- kb_refs: [id@rev, ...] (conditions matched: apply|reference)
- run_dir: <container-local work_root>/<run_id>
- host_mounts: <only user-authorized mounts, e.g. weights ro>
```

### `ENDSTATE.md`

```markdown
# Locked end-state contract
- workload: <agreed P and D workload, concurrency policy and frozen input digests>
- slo: <strict phase-specific latency targets and throughput objectives from the measurement contract>
- topology_candidate: tp=<...> dp=<...> ep=<...> pp=<...> quant=<...>
- concurrency: <initial, fixed or sweep, requests per comparison group>
- g2: <E0 EvalScope version and dataset digest, locked G2 settings and threshold>
- generation: <served ID, template, locked generation settings, budget check and smoke evidence>
```

### `BOTTLENECKS.md`

```markdown
# Profiling evidence for <baseline or feature> in <P or D>
- Comparison: <S3 reference or control, candidate if tested, unprofiled results, workload, actual shapes and coupled changes>
- Traces: <paths for each measured arm, rank, stream, time range, active calls and fallback counts>
- Critical path: <kernels, callers, dtypes, exposed time per unit of work, overlap, unexplained gaps and any measured change>
- Diagnosis: <cause and test, or evidence gap, owner and next check>
- Decision: <scope of finding, configuration retained, rollback and retest evidence>
- Candidate ranking: <expected gain, risk, cost>
```

### trial `meta.json`

```json
{
  "run_id": "<run_id>",
  "trial_id": "<trial-id>",
  "machine_ip": "<ip>",
  "role": "mix|prefill|decode",
  "timezone": "<tz>",
  "container": "<name>",
  "image_id": "<image id>",
  "source_commit": "<sha>",
  "script_path": "<repo-relative path>",
  "script_sha256": "<sha256>",
  "params": {},
  "workload_digest": "<digest>",
  "exit_code": 0,
  "outputs": ["serve/startup.log", "profiles/", "results/"]
}
```
