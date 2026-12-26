---
name: npu-model-bringup
description: "Bring up text models on SGLang Ascend NPU: prepare the environment, adapt and verify the model, then tune applicable features and fused operators under latency constraints."
disable-model-invocation: true
---

# SGLang Ascend Model Bring-up (PM State Machine)

Act as PM for one model on one authorized target. Own the correctness gates, tuning order, evidence and recovery. Delegate a bounded experiment, not the entire optimization strategy. The skill is self-contained.

## Intake and defaults

For a continuation, start at [resume](#resume--failure-rules) with the existing binding. For a new run, ask once for missing required inputs, then fill the example config and run `scripts/e0/e0_bootstrap.py` before any manual probes. Do not dump the environment or read installer internals to prepare a normal invocation.

- **Required**:
  - model full name (with quant suffix, e.g. `<ModelName>` / `<ModelName>-<Quant>`)
  - target host alias or `[user@]host:port` and platform (`A3` or `A5`); never infer the address from a platform
  - weights directory on target (or a weights source: Hugging Face / ModelScope repo id/URL + revision)
  - execution environment: either an existing container name, **or** an image reference the user authorizes to use for creating a new isolated container
  - Repository URLs/refs are optional overrides. E0 supplies the defaults; runtime and AISBench live inside the target container, both knowledge checkouts on the coordinator.
- Scope: use `target.npu_mode=direct` for authorized NPU work. For setup, no-compute requests or unclear permission use `static-only` (default): no model load, service, NPU computation, profiling or benchmark. Never infer compute permission from an idle card. Honor `stop_after` and narrower user limits.
- Optional: workload, SLO, accuracy slices and user-defined budget. Default to 16,384 input / 1,024 output, starting at concurrency 32 with 64 requests. Maximize measured throughput subject to pure P TTFT p95 < 6 s and pure D TPOT p95 < 20 ms. Fix the workload, sampling, latency limits, percentile and allowed concurrency search at intake. Record these in `ENDSTATE.md` when the run directory is created.
- **New container**: use the explicitly approved, trusted image with privileged native Docker, host networking and host IPC. Confirm this access if not already authorized. Never reuse, recreate or delete another container. A named container is inspected only.
- **Defaults**: use all authorized logical devices. Choose topology from the S1 contract and E0 inventory, not the example. Record host and container counts in `CONTEXT.md`; resolve mismatches without silently reducing the device set. Use fewer devices only on explicit request. Bring up the native text path first, document excluded weights and defer other modalities unless requested.
- **Mount policy (hard rule)**: when creating a new container, the **only** user-data host bind mount by default is the user-specified model/weights directory mounted read-only (e.g. `<weights_path>:<weights_path>:ro`). Do **not** mount host `/home`, host home directories, work dirs, repo dirs, or other host paths by default. For a named container, verify any extra cache mounts against the approved mount list. All run state, logs, evidence, and cloned repos stay inside the container filesystem (passing evidence back requires an explicit export/pull or a user-authorized extra mount). If the user explicitly asks for a host-persisted work dir or extra mount, require their exact mount spec, keep it minimal, and record it in `CONTEXT.md`.
- **Hard rule**: write target, container, image ID/labels, timezone, repo commit/status (incl. dirty state), weights path, mounts, work root (container-local) and script hashes into `CONTEXT.md` before any write to the model/server. Do not hardcode machine-specific IPs, proxy settings, container names, or directories in this skill; take them from the user/target config.

## Workspace (container-local `<work_root>`)

Create `<work_root>/<run_id>/` **inside the declared target container** (resolve `<work_root>` in E0 as a writable container-local directory; never host-mount `/home` or other host paths by default; record it in `CONTEXT.md`) with:

```
STATE.md          # PM-only: stage, gate status, next action, blockers, waivers
CONTEXT.md        # skill VERSION and commit or snapshot SHA256, target/container/image digest, repo commits, weights path, mounts, work_root, script hashes and KB refs
KNOWLEDGE_LOG.md  # knowledge retrieval audit: queries/conditions/refs/hits/misses + knowledge_gap entries for knowledge engineering
MODEL_CONTRACT.md # S1: model structure/driving contract + provenance/confidence + gap list
REFERENCES.md     # S1: reference-output source matrix, golden prompts, tolerances, gaps
OPERATOR_CATALOG.md # S1/S2: required ops vs available APIs/kernels + constraints + gap/work orders
ENDSTATE.md       # workload, latency criteria, reference plan, quality thresholds and topology
BOTTLENECKS.md    # profile evidence + prefill/decode gap decomposition
trials/<id>/      # meta.json, serve/{startup.log,server.pid,start.argv}, profiles/, results/
reports/          # gates.md, final-report.md
scripts/          # exact scripts used this run
```

Read only the relevant section of [gates.md](references/gates.md) for state, failures or G1–G4. Use the operator guide before kernel work.

## Non-negotiable rules

1. **Own container only**: operate only in the container declared by the user/target config; never touch other users' files/processes/containers; never recreate/delete containers without explicit user approval; weights are read-only.
2. **Direct execution**: before each device job verify authorization, container ID, all required device IDs, health and occupancy (`npu-smi info`), and ports (`ss -ltnp`). On conflict or unclear ownership wait or do independent CPU work. Never preempt, reset, or silently shrink the topology. Serialize overlapping services and shared AISBench tools. On failure or completion drain and stop only the verified run-owned process group, then confirm cleanup.
3. **Evidence**: keep raw logs, scripts, counters, hashes and comparisons under `trials/<id>/`. Never lower workload, precision or thresholds to pass. Record authorized changes as a new comparison group.
4. **Single writer**: PM owns `STATE.md`, `CONTEXT.md`, `ENDSTATE.md`, `BOTTLENECKS.md`, `reports/gates.md`; workers own assigned subdirs and return concise summaries + paths (never dump huge logs/traces into context).
5. **Check target before acting**: verify hostname/IP/timezone, container, image ID, mounts, repo commit/clean tree, NPU occupancy; do not assume prior session state.
6. **No invented flags**: use `--help` / `--schema` for unfamiliar commands. Prefer `--json` on every `mindie` call.
7. **Ask the user only for**: missing required inputs, threshold waivers, destructive/out-of-scope permissions, budget stop choices. Otherwise proceed autonomously.
8. **Knowledge**: in S1, on adaptation failures and before S4/S5 changes, query MindIE KB and search both coordinator checkouts (`cannbot-knowledge`, `sglang-kb`). Record `KB_ROOT`, paths and commits in `CONTEXT.md`; log each query, conditions, pinned refs, hits/misses and applicability in `KNOWLEDGE_LOG.md`. Record `knowledge_gap` for absent, stale or inapplicable results. If MindIE lacks corpora or consent, document it and use local evidence.

## Stage state machine

`E0 ENVIRONMENT → S1 CONTRACT → S2 ADAPT → S3 BASELINE → S4 FEATURES → S5 FUSION & PROFILE → S6 DELIVER`
Routine model/loader/quantization/kernel/startup errors are expected adaptation input: loop on error → diagnose → patch/adapt → retest. Only true external blockers (missing weights/permissions/hardware/driver/network that cannot be repaired in scope, or a required user decision) end `blocked`; record attempts and evidence. Update `STATE.md` on every transition. If the user set `stop_after=<stage>`, stop at the end of that stage, record `status: done`/`next_action: stop (user stop_after=<stage>)` in `STATE.md`, and do not auto-advance.

### E0 ENVIRONMENT BOOTSTRAP (mandatory first step)

1. Set `$SKILL` to this skill directory. Fill a private `e0.json` from `assets/config/e0.example.json` in a fresh coordinator run directory. Use the given SSH alias and set `target.npu_mode` from the authorized scope. Codex is auto-detected; outside Codex set `mindie.client` to the actual integration ID (e.g. `cc`), never the machine name. For **new** containers set `container.image` and the authorized `container.privileged=true`, never invent a name. For an **existing** approved container use `container.name` instead of both fields. Use `target.machine_type=A3` or `A5` and a dedicated container-local work root. Never copy a previous platform’s device count, image or paths. No secrets.
2. Execute **once**: `python3 -I "$SKILL/scripts/e0/e0_bootstrap.py" --config e0.json --apply --json`. Environment installation with no NPU work uses `static-only` plus `--apply`; omit `--apply` only for inspection without setup. The script owns installation, host registration, **native Docker only** for provisioning, checks, repo transfer, AISBench and KB setup. Never use a MindIE provisioning command, including on retry. Keep the same config and `E0_CONTAINER.json` binding across retries.
3. Only `phase=all, status=ok` passes. On `blocked`, look up `blockers[].step` in [E0 recovery](references/e0-recovery.md), correct that item and rerun with the same binding. A plan or partial receipt is not a pass.
4. Reuse the receipt instead of repeating inventory. For a new run, initialize `$RUN=<work_root>/<run_id>` and the state files above; link `E0_RESULT.json` and its SHA256 in `CONTEXT.md`. Record the resolved SGLang and kernel package paths under the intended service environment and flag any difference from the pinned checkouts. For inspection only, do not write to the target.
5. For `stop_after=E0` or an environment-only request, report and stop. Otherwise continue directly to S1 within the authorized scope.

### S1 CONTRACT

Initialize the container's [state fields](references/gates.md#state-file-templates) with `stage: S1` and `in_flight: unsubmitted` for a fresh trial. Sync and hash-check `scripts/s1/` under `$RUN/scripts/` outside the weights. In the target container (Python 3.11+, CPU only):

```bash
python3 -I -B "$RUN/scripts/s1/collect.py" --weights "$WEIGHTS" --run "$RUN" --out "$RUN/trials/$TRIAL/s1"
```

The collector records static facts in `MODEL_CONTRACT.md` and a receipt in `STATE.md`. To repair a stale handoff for a verified, unchanged scan, reuse its trial and add `--resume-summary-sha256 "$SAVED_SHA256"`. Never rerun a completed scan to recover notes. Resolve `invalid`; investigate only gaps for `partial`.

Check the pinned source and cookbook; query the KBs by architecture, quantization and platform. [Search related PRs or local commits](references/model-contract.md#related-prs). Log each finding as you go. Start with matching paths or symbols and short excerpts, not full files. Put unresolved loader and operator behavior into the [S2 handoff](references/model-contract.md#hand-off-decisions-not-raw-files) as focused tests instead of extending the survey. Prompt IDs are inputs only. Never execute unapproved checkpoint code.

### S2 ADAPT (model adaptation, CPU-first)

1. Give the worker the S1 gap list and evidence paths. Start from the model cookbook (`docs/cookbook/`); document deviations. Inspect only the affected code and tensor keys. Follow repo rules and mandatory component skills.
2. Implement the smallest working text path in `$REPO`. Check per-projection precision, packing, activation math and state layout before reusing a fused path. Preserve required weights and operators. Justify exclusions, defer optional acceleration and run any S1 regression case.
3. Missing classes, mappings, config fields, quantization handlers or ops are adaptation tasks. Check KB and operator evidence, patch the failing path, run CPU tests, sync and verify the patch hash, then retry G1. Record error → hypothesis → fix → result in the trial and update `reports/gates.md` and `STATE.md`.

### S3 BASELINE (start service, pass G1–G4)

1. **Use the examples for command structure, not defaults.** From the E0 inventory, S1 contract and target cookbook, write fresh trial copies of [serve.sh](assets/serve/serve.sh), [pure P](assets/bench/bench_16k_0k_r0_p0_cc32_rr0_n64.sh) and [pure D](assets/bench/bench_16k_1k_r100_p1_cc32_rr0_n64.sh). Preserve the originals and baseline.
   - Save `serve/mix/serve.sh` under `scripts/<full-model-name>/`. Choose backend, memory, topology and environment for the actual model, precision, device and installed runtime. Verify partitioning and capacity. Only use `--trust-remote-code` for reviewed, authorized code.
   - Save the two C32/N64 cases under `bench/`. Set `--npu_num` from the physical card count and D warmup `--dp` from the number of independent prefix caches, not from TP. Keep `--disable-radix-cache` for P and remove it in the D copy. Save other workloads separately. See [examples](assets/README.md#adapt-the-scripts).

2. Review each command and run `bash -n`. These are real commands: never execute them in static-only mode. For authorized direct runs, sync the trial copies, compare hashes, check model/KV memory fit, device and port availability, then start the service in the verified container via a managed job. Record job ID, PID, process group, port, argv and log. Match `tools/config.py` to the service and verify `/health` and `/server_info` before benchmarking.
   - **First launch is minimal**: start without optional graph capture, speculation, overlap or fused kernels. Keep any implementation required for correctness. Verify `/health`, `/server_info` and a simple text request before adding features one at a time. Record deferred features in `STATE.md`/`reports/gates.md`.
3. Execute G1–G4 per `references/gates.md`; create one `trials/<trial-id>/` per attempt with `meta.json` + raw evidence. Update `reports/gates.md` and `STATE.md`.
4. Failure loop: on service/startup/G1–G4 failure, do not stop at the first error; collect logs/exit codes, triage with `mindie dbg decode-code/triage/exception/sanitize` + KB error signatures, delegate a focused adaptation/fix worker to patch model/loader/quant/kernel/config, and rerun from the earliest failing gate or minimal service start. For serving incident symptoms or multi-rank hangs, you may reuse `@sglang-prod-incident-triage` / `@debug-distributed-hang` if helpful; not required if direct triage is sufficient. Keep all attempts in trials. Escalate to `blocked` only for true external blockers defined above or after documented adaptation attempts/budget are exhausted.
5. Record an unprofiled baseline with the measurement contract below. Proceed to S4 once correctness checks pass or the documented G2 exception applies. A latency miss is an optimization input, not a reason to skip tuning.

### Measurement contract (S3–S5)

Run the `aisbench_auto_tools_prefix` + AISBench cases directly, never a custom request driver. Read the official results and request details yourself; for D exclude the first (prefix warmup) report. Keep total and native stable summaries separate. Separate warmup/compilation from formal timing and never score a profiled run. Preserve the exact GSM8K JSONL and compare ordered prompt hashes, not just seed and length. Record the baseline JSONL path and SHA256. For subsequent P runs verify its digest and add `--dataset <frozen-jsonl>` to the copied AISBench command.

| Phase | Required per formal request | Strict p95 condition | Maximize (official total) |
| --- | --- | --- | --- |
| P only | 16,384 input, 1 output, radix off, cached=0 | TTFT < 6,000 ms | input tokens/s |
| D only | 16,384 input, 1,024 output, radix on, native 100% prefix prewarm; cached=input exactly | TPOT < 20 ms | output tokens/s |

Record baseline P → candidate P and baseline D → candidate D independently. Do the ready pair first. Partial cache hits or missing proof invalidate D, not P. If both arms miss identically, isolate the shared measurement issue. Never alter model semantics or counters to manufacture a pass. Log failures, actual concurrency, p50/p95, throughput, exact cache evidence and rollback. See `references/gates.md` for scoring.

### S4 FEATURES (fixed order)

Follow the [tuning guide](references/performance-tuning.md) in order, not as a list of switches to enable. Start with the serving revision's official docs and cross-check both local KBs and MindIE KB. Use S1 evidence and S3 measurements to decide applicability. For each applicable item, verify actual use, **adapt missing code**, rerun affected gates and compare one change against the last working scripts. Roll back regressions. Record evidence for skips and a next test for open gaps; continue independent work.

1. **Parallelism**: compare viable TP, replicas, attention DP, EP and context parallelism on the same devices. Establish a control for the chosen topology.
2. **Attention and KV cache**: verify the backend, paging, layout and prefix reuse against the model contract. Preserve precision and attention semantics.
3. **Scheduling and batching**: tune chunked prefill and batch limits at fixed load. Check queueing and actual per-rank batches.
4. **NPU graphs**: verify decode replay against eager, then evaluate prefill capture where applicable. Match buckets to observed shapes.
5. **Speculative decoding**: choose a compatible method. Verify token parity, acceptance, rollback and D throughput at the target concurrency.
6. **Multi-stream and overlap**: test scheduling, compute and communication overlap independently of speculation. Verify synchronization and graph compatibility.
7. **Communication and MoE**: compare collective and dispatch paths. For routed experts only, test EPLB and redundancy when measured skew warrants them. Carry the best verified configuration and pending gaps into S5.

### S5 FUSION & PROFILE (fixed order)

1. **Reuse fused operators**: update `OPERATOR_CATALOG.md` for the chosen stack. Prefer CANN or model-vendor fusions. Verify installed ABI, precision, layout, dispatch, numerical parity, fallback and service gains.
2. **Profile**: use the [Ascend guides](references/performance-tuning.md) for separate short P/D traces. In `BOTTLENECKS.md` tie exposed waits and idle gaps to critical ranks, shapes and trace paths.
3. **Optimize residual hotspots**: first eliminate redundant work and data movement. Only now consider custom kernels or scheduling changes for measured gaps. Check boundaries, parity and unprofiled service gains. S2 correctness fixes are independent.
4. **Tune host processing** if traces show CPU, input/output or synchronization stalls. Verify an end-to-end improvement without changing the workload.
5. **Tune memory, batch and concurrency**: account for final graph and workspace costs. Separate server capacity changes from client concurrency sweeps; honor fixed concurrency. Retain C32 results for the default workload.
6. **Validate and select**: apply the [tuning checks](references/gates.md#tuning-checks-s3s5). Require matched AB/BA, quality and rollback before promotion. Report best eligible P and D throughput separately and any jointly feasible points. If none qualify, report diagnostics and gaps, never a pass. Finish after useful comparisons are exhausted or gains stop reproducing, not at the first SLO pass. No implicit time cap.

### S6 DELIVER

Drain and stop this run's service and verify no leftover owned jobs, ports or processes. Deliver `reports/final-report.md`: exact commands, versions, scripts/patches and SHA256, correctness gates, paired phase metrics, latency verdicts, selected configuration(s), rejected changes, outstanding gaps and rollback instructions. Explicitly distinguish incomplete or unmet targets. Sync actual scripts to the approved scripts directory. Distill reusable evidence locally via `mindie kb distill`, lint and redact. Never commit, push or publish without authorization.

## Worker brief contract

Every delegated worker gets: objective, target alias/container, weights path, repo path+commit, run_id/workspace, exact inputs (paths/KB refs), constraints (own container, respect direct/static-only scope, no threshold edits), repo rule reminders (repo rules, cookbook-first, sgl-eval for accuracy, mandatory skill reads before modifying listed components), acceptance criteria, and required return: `≤200 words summary + artifact paths`. Verify artifacts on disk before accepting.

## Tool quick map

| Need | Use |
| --- | --- |
| E0 installation, registration, native Docker and inventory | `scripts/e0/e0_bootstrap.py` |
| Remote files / patch / search / exec | MCP `remote_Read/Write/Edit/ApplyPatch/Glob/Grep/Ls/Bash/Task` (or `mindie remote ...`) |
| Knowledge | MCP `kb_query`/`kb_explain`; `mindie kb ...`; **Codex-local** cloned `cannbot-knowledge` and `sglang-kb` read-only reference (`KB_ROOT`; search repo paths/`wiki/index.md`) |
| S1 evidence | Target `scripts/s1/collect.py` → `summary.json`. [PR and Git history](references/model-contract.md#related-prs) via `scripts/lookup_prs.py` (`--local-only` skips GitHub). |
| Operator/kernel capability lookup | `references/operator-catalog.md`; search `cannbot-knowledge` `apis/sgl_kernel_npu/` + `knowledge/ops/**`, `sgl-kernel-npu` docs/wrappers/csrc, `sglang` ops, installed runtime in target, `mindie profiler inspect-op*` / `mindie kernel` |
| Before device work | `npu-smi info`, `docker inspect`, `ss -ltnp` |
| Profile / debug | `mindie profiler analyze`, `mindie dbg decode-code/triage/exception/sanitize` |
| Kernel orders/build/verify | `mindie kernel scaffold/init/build/verify/overlay` |
| Experiment ledger | `mindie exp` record / compare / factor-contrast; verify trial artifacts |
| KB distill / governance | `mindie kb distill/lint/redact` |

## Optional repo skills (use on demand)

Sibling skills in `<sglang-repo>/.agents/skills/` are optional references when useful; invoke with native `@skill` if available, otherwise read their `SKILL.md`. Do not force invocation or block on their availability. Keep any adopted results in the current trial and note NPU divergence.

Examples by stage: S2 code/kernel/test (`@large-class-style`, `@env-var-conventions`, `@speculative-naming`, `@kernel-organization`, `@write-sglang-test`; CUDA steps in `@add-jit-kernel`/`@add-sgl-kernel` are patterns only); S3 incident/hang (`@sglang-prod-incident-triage`, `@debug-distributed-hang`); S5 profiling (`@generate-profile`, `@llm-torch-profiler-analysis`; separate measurement-only trial, measure perturbation, never use profiled step as baseline); later features (`@sglang-multi-graph-check`, `@kl-consistency-test`, `@processor-model-parity`); S6 docs (`@cookbook-add-model`, `@cookbook-migrate-model`).

## Resume & failure rules

- Maintain `STATE.md` in the **target container**, not at the same path on the coordinator. On resume read only that checkpoint and the named evidence first. If stale, reconcile pending jobs and existing trial receipts, repair the checkpoint, then do the next action. Do not restart intake, reread entire guides or repeat completed scans. Wait for live jobs. Recheck E0 without `--apply` only if the environment changed.
- On every submission or finding save the trial/job ID, evidence path and next test. When reading stops producing evidence, run that test, try a reversible fix or move to independent work. Keep unresolved gates open and preserve raw evidence under the original criteria. See [progress checks](references/gates.md#progress-checks).
