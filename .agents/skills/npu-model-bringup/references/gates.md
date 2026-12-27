# Gates, Evidence, and State Templates

Read this before G1–G4, before creating state files, and when a gate fails. For E0 failures see [E0 recovery](e0-recovery.md).

## E0 environment evidence (before S1)

Link the full `E0_RESULT.json` and its SHA256 in `CONTEXT.md` instead of copying its payload. A plan or partial run is not a pass. Record the following in the receipt or supplement missing fields in `CONTEXT.md`:

- MindIE-Agent version/shim path and `mindie doctor --json` outcome (plus remediation if any, e.g. privacy `local-only` reset)
- current client integration status (healthy or CLI fallback declared)
- target alias/IP, verified host key fingerprint, SSH/auth method (no secrets), native `npu-smi` health and occupancy, physical card count and matching logical device nodes
- container name + image ID/labels + mounts (only user-authorized user-data mounts, weights dir read-only default; tool-managed compiler cache mounts allowed; no host home/work/evidence bind mounts), host/container NPU device count (`npu_devices` must show all host devices by default; subset only on explicit user request), weights path/file stats, repo remotes/refs/commits/dirty state for SGLang, kernel, CANN knowledge-base, SGLang knowledge-base, and `ops-transformer` (CANN-matched branch) repositories, `python3`/`torch_npu`/CANN versions, host Python version, execution scope, busy device IDs and port check before compute
- any user-approved exception (e.g. missing container creation pending) in `STATE.md` `waivers`

On a failed E0 step, record `stage: blocked` with the command, error and remediation. After a full successful receipt, honor the requested stopping point or enter S1 directly.

## S1 contract evidence (before adaptation)

Link the collector summary, `KNOWLEDGE_LOG.md` and the [S1 handoff](model-contract.md#hand-off-decisions-not-raw-files) in the run checkpoint. Check that S2 has actionable gaps, source evidence, operator constraints and an explicit reference verdict. Do not duplicate the scan or mark G1/G2 passed from metadata.

## Tuning checks (S3–S5)

Use the formal AISBench total only. Keep the original reports, per-request details, server counter deltas, warmup and compile audit. Read the official formal `gsm8k.json`, `gsm8k_details.jsonl` and timing data directly. The first report of a native D prefix test is warmup, not a measurement. Check `/server_info` before sending requests. The latency test is separate from request validity: exceeding a limit is a valid measurement but not an eligible result. Missing, failed, profiled, timed-out, compiling or mismatched runs are not comparable. Stable-stage visualization reuses the same outputs; it does not replace total.

- Target 16K input. Report actual lengths; small template/tokenizer differences do not require trimming or reruns. Preserve the same ordered requests across comparisons. P: 1 output, cached=0. D: 1,024 outputs, cached=actual prompt length per request. Record partial hits as near-full diagnostics and continue independent work; never round them to 100%.
- If timing is flagged invalid, check the resolved model-level stream setting and raw event times. Keep suspect latency diagnostic; never silence the warning or promote an invalid run.
- For the default scenario use per-request TTFT (first token minus start) or TPOT (elapsed after first token divided by output length minus one). Compute p95 over all successful formal requests using linear interpolation, in ms, before rounding. Require P < 6,000 ms or D < 20 ms respectively; equality fails. Do not substitute average or another percentile. Record input tokens/s for P and output tokens/s for D, both from the official total. Per-card throughput uses physical packages.
- Compare like phases with the same workload, precision, input digest, device set and concurrency. For topology trials change only the parallel split and its required dependencies. Establish a fresh control at the chosen split before claiming any subsequent feature gain. A concurrency sweep locates operating points, not a feature speedup.
- Check actual execution and G1–G4 regressions. Joint eligibility requires both phases on the same configuration and concurrency apart from phase flags. Report non-dominated points when throughput trades off; never add P and D rates or promote incomplete pairs.
- For each [S4/S5 experiment](performance-tuning.md), record the hypothesis, applicability, effective path, patch/config SHA, P and D results or gaps, quality, rollback, decision and next action. A rejected flag alone is not an adaptation attempt. Separate tool errors from experiment failures.

## Evidence rules

- Every conclusion in `reports/gates.md` must point to a concrete artifact: path, script, command, exit code, and SHA256 (where applicable).
- Store raw evidence under `trials/<trial-id>/`; never overwrite an earlier attempt. Re-runs create a new trial id.
- Lock G2 thresholds and workload descriptor in `ENDSTATE.md` **before** running G2. Do not edit them after seeing results; any waiver needs explicit user confirmation recorded in `STATE.md` `waivers`.
- Check the actual command exit status, logs, gate results and cleanup. SSH disconnects and detached launches do not prove completion. Reconcile container ID, process group, device occupancy and port before retrying. Never stop another job.
- Percentages/ratios must cite the exact workload (prompt/output lens, concurrency, prefix reuse, sampling) and its digest. Never compare across workloads. Freeze and verify actual inputs; a seed is not a digest. Exclude any arm with runtime compilation inside the formal window.

## G1 Loader / Config

Check:

- Parse architecture, dtype, tokenizer and any quantization metadata from the actual checkpoint. Check nested configs and per-layer overrides.
- SGLang model class resolves for this architecture; model instantiation/weight-load path reached.
- Weight key mapping: every weight key mapped; missing/unexpected keys counted and explained (0 is target; non-zero must list exact keys and why acceptable).
- Inventory each quantization scheme and missing operators. Check precision per projection before merging weights. Verify scales, offsets, packing, shard order, activation scaling and clipping order against the reference. Keep incompatible projections separate. Check the installed operator package version, signature and layout.
- Reuse matching S2 tests and load logs. CPU checks can establish configuration or mapping, not real loading or device dispatch. Verify those on the actual serving revision and rerun what changed. No mandatory CPU simulation before NPU work.

Evidence: `trials/<id>/results/g1_*.log` (or json), key mapping report, `gates.md` entry with verdict + path.

## G2 Numerical alignment

Prerequisite: G2 thresholds in `ENDSTATE.md` (example fields):

```yaml
reference: <fix prompt slice + reference source (trusted model output / CPU fp32 slice / golden logits)>
metrics:
  max_abs_err: <threshold>
  rel_err: <threshold>
  cosine_min: <threshold>
  topk_match_min: <threshold>   # e.g. top-1 argmax match
prompts: <fixed prompt set, seed, sampling=deterministic>
```

Check:

- Run identical prompts on target with deterministic decoding; record output tokens, logprobs/logits where available, or output text/scores if logits are unavailable (state which).
- No NaN/Inf; check repeatability before reference parity. Compare the same token IDs at the same step, layer and TP shard or after reduction. Use separate dumps per rank/request/step. A deterministic repeat is not a G2 pass.
- Compare against the declared reference; write raw comparison files and summary metrics; verdict pass/fail against pre-registered thresholds.
- `fail`: keep S3 active. Reuse the failed inputs, check reference equivalence and the first divergent operation, fix one cause and rerun the original thresholds. If the reference itself is wrong, preserve the failed verdict and document the corrected reference before comparing again. A stable output or a completed performance run does not clear failure.
- `unverifiable`: no independent reference is feasible. Continue basic adaptation and baseline work. Only this missing-reference case can proceed to tuning with explicit user acceptance; it is never a pass.

Evidence: harness script, raw outputs/logits, metrics JSON/table, run parameters/seed.

## G3 State, Graph, Speculation

Pick cases for the enabled features and changed path. Rerun the affected cases after stacking features or switching backends. Keep G2 independent.

- **State and prefix reuse**: compare deterministic continuations from fresh and cached prompts at two or more lengths. Exercise whole vs chunked prefill and lengths just below, at and above the relevant page, window or compression boundary. Check logical positions, physical slots and multi-turn recurrent state or checksums where applicable.
- **Isolation**: compare sequential and concurrent requests with different lengths. Check state after cancellation, release and slot reuse when changing allocation or scheduling.
- **Graph replay**: compare eager and replay within tolerance, including a partial batch and idle ranks where applicable. Record actual replay buckets, fallback and padding. Check that stale rows do not affect valid tokens.
- **Speculation**: verify draft, target verification and draft extension against non-speculative output. For partial acceptance, rejection or EOS compare committed state and next token with token-by-token replay of the accepted prefix. Report acceptance rate and length. Recheck with graphs enabled and disabled if the interaction changed.

Evidence: comparison scripts/results, graph-mode toggle logs, acceptance-rate log, checksum files.

## G4 Serving end-to-end

- Server ready: startup log, `/health` (or `/health_generate`), `/server_info` (model, TP/DP, cache flags) recorded.
- Real tokenizer requests (use actual tokenizer geometry; not synthetic token ids only) succeed.
- Take `/metrics` snapshots before and after measurement windows. Record TTFT/TPOT p50/p95 and available tail metrics, throughput, preemption count (zero for stable acceptance unless explained), KV utilization and running/waiting counts. Use formal AISBench per-request results for the latency decision.
- Separate server cold-boot/warmup from the measurement window; record warmup requests.
- Accuracy: use `sgl-eval` from its own virtualenv (per `.claude/rules/prefer-sgl-eval.md`) for any benchmark accuracy; pass the model's recommended sampling/thinking settings explicitly; report harness/settings used. Never compare scores from different harness/settings.
- Record trial `meta.json` with all identity fields.

Evidence: `serve/startup.log`, `serve/start.argv`, `serve/server.pid`, probe script + output, metrics before/after snapshots, trial `meta.json`, accuracy report.

## Failure triage matrix

| Symptom | First checks | Tools |
| --- | --- | --- |
| CANN/RTS error | First failing operation, installed version and error signature | Rank logs, CANN diagnostics and KBs |
| Hang / HCCL timeout | Last collective per rank, device health, process group | Rank logs, `docker top`, `npu-smi info` |
| Model load / missing keys | Exact unresolved projection and shard | G1, collector evidence, loader source |
| NaN / precision divergence / inconsistent output | [Localize the first differing operation](precision-debugging.md) before attributing a cause | Fixed token history, aligned layer traces, isolated replay |
| Graph capture failure | Unsupported op, graph buckets, stream joins | Eager control, capture and replay logs |
| OOM | Per-device HBM, KV pool and workspace | `npu-smi info`, allocation logs |
| Server not ready | Startup errors, PID, port | `docker top`, `ss -ltnp`, health endpoint |

Always append the triage record (hypothesis → fix → rerun gate) to the trial evidence; do not overwrite previous attempts.

## Progress checks

For a repeated investigation, check live trial, PID, port and job state. If running or uncertain, reconcile it and wait; never duplicate or abandon a submission. Otherwise check for a new patch/test or disconfirming evidence. If none, redirect the worker to the next runnable test instead of another scan. If it recurs, end that idle worker and assign a replacement using the checkpoint and failed probe; PM chooses the needed history. Keep unresolved work queued with its own next test. Do not promote, relax a gate or declare a global blocker because one investigation stalled.

## State file templates

### `STATE.md`

```markdown
# Bring-up state
- run_id: <run_id>
- stage: E0|S1|S2|S3|S4|S5|S6|blocked
- status: in_progress|waiting_user|blocked|done
- updated_at: <ISO8601>
- model: <full model name>
- target: <alias> / container <container> / weight <path>
- npu_access_mode: <direct|static-only>
- stop_after: <stage or ->
- gates: G1=pending|pass|fail|blocked, G2=..., G3=..., G4=...
- current_trial: <trial-id or ->
- workers: <role, worker ID or inline reason, assigned files, evidence path, status>
- in_flight: <unsubmitted | unknown | job ID/PID + receipt | terminal + cleanup evidence>
- last_evidence: <confirmed or falsified fact, path:line or hash>
- phase_pairs: P=<baseline, candidate>; D=<baseline, candidate>; <deferred dependency + next probe>
- next_action: <one concrete next step>
- blockers: <list with evidence paths>
- waivers: <none | user-confirmed scope changes>
- experiment_ref: <campaign/journal id or ->
```

### `CONTEXT.md`

```markdown
# Shared anchors
- machine: <IP> (hostname=<hostname>, host_tz=<tz>, container_tz=<tz>)
- container: <name> image_id=<digest> image_labels=<...> mounts=<...>
- repo: <path> commit=<sha> dirty=<yes/no> dirty_diff_sha=<...>
- KB_ROOT: <Codex/coordinator-local knowledge root>
- knowledge_repo: <path> commit=<sha> (cannbot-knowledge, default ref master; Codex-local clone)
- sglang_kb_repo: <path> commit=<sha> (pengpengR/sglang-kb, default ref main; Codex-local clone)
- ops_transformer_repo: <path> ref=<CANN-matched branch or master> commit=<sha>
- aisbench_benchmark: <path> commit=<sha> cli_verified=<yes/no>
- aisbench_auto_tools_prefix: <path> commit=<sha> config_sha256=<sha> cli_verified=<yes/no>
- benchmark_contract: P-only=output_len1/no-prefix; D-only=prefix_cache 100% + prefix_test + radix cache; separate results required
- operator_catalog: OPERATOR_CATALOG.md sha256=<...>; missing ops=<n>; kernel_orders=<n>
- knowledge_log: KNOWLEDGE_LOG.md sha256=<...>; queries=<n>; knowledge_gaps=<n>
- knowledge_search: <terms + matching card paths recorded in MODEL_CONTRACT/CONTEXT; knowledge_gap if absent>
- runtime: container_python=<ver> host_python=<ver> torch_npu=<ver> CANN=<ver> sglang=<ver>
- import_paths: sglang=<path> sgl_kernel_npu=<path> checkout_drift=<none or evidence>
- weights: <path> files=<n> total_bytes=<n> manifest_sha=<...>
- npu_devices: host=<N> visible=<M> authorized=<logical IDs> probe=<IDs and rank mapping> full_topology=<all authorized IDs unless explicitly limited>
- host_inventory: <SSH verification, health, busy IDs, evidence>
- npu_access_mode: <direct | static-only>
- scripts: <path> sha256=<...>
- kb_refs: [id@rev, ...] (conditions matched: apply|reference)
- run_dir: <container-local work_root>/<run_id>
- host_mounts: <only user-authorized mounts, e.g. weights ro>
```

### `ENDSTATE.md`

```markdown
# Locked end-state contract
- workload: GSM8K ~16K/1024; P output=1 cache=0; D cache=100%; start C32 N64; <sweep policy + data digests>
- slo: P TTFT p95 < 6000 ms; D TPOT p95 < 20 ms; maximize eligible P input / D output tokens per second
- topology_candidate: tp=<...> dp=<...> ep=<...> pp=<...> quant=<...>
- concurrency: <initial, fixed or sweep, requests per comparison group>
- g2_thresholds: max_abs=<...> rel=<...> cosine_min=<...> topk_match_min=<...>
- reference: <source/paths>
```

### `BOTTLENECKS.md`

```markdown
# Bottleneck decomposition (trial <id>, profile <path>)
| phase | component | observed_ms | share | L_compulsory | delta_core | delta_outer | evidence |
- prefill/decode separated; include shapes/dtypes/callers and top kernels.
- candidate ranking: <1..n with expected gain, risk, cost>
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
