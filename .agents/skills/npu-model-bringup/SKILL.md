---
name: npu-model-bringup
description: "Coordinate isolated workers to bring up, verify and tune a text model on SGLang Ascend NPU."
disable-model-invocation: true
---

# SGLang Ascend text model bring-up

`E0 ENVIRONMENT → S1 CONTRACT → S2 ADAPT → S3 BASELINE → S3.5 BASELINE DIAGNOSIS → S4 FEATURES → S5 FUSION & PROFILE → S6 DELIVER`

## Start here

Start PM and workers at the **SGLang checkout root** on the coordinator. Set `$SKILL` to the absolute path of `.agents/skills/npu-model-bringup/`. For an existing session outside the checkout, use the verified root explicitly and preserve the active run. Keep private run files outside the checkout.

Follow project instructions (`AGENTS.md` or `CLAUDE.md` when present). Read only what applies to your role and current step. Load relevant `.claude/rules/` and required sibling skills by path if needed. The owner reads the model cookbook before serving or benchmarking.

- **Assigned worker:** follow your brief and linked sections only. Stay within the assigned files, devices and stop point. Never delegate or advance the run.
- **Resuming PM:** [reconcile the existing run](#progress-and-recovery) first. Do not repeat completed setup or resubmit work of unknown status.
- **New PM:** confirm scope, then delegate [E0](#e0-environment) to one environment worker before any setup or probes. Do not inspect installers, survey model code or preload later guides. Wait for the E0 result.

Ask once for missing inputs. Record the full model and precision, platform (A3/A5), SSH alias or `[user@]host:port`, exact dedicated weights directory, and approved running container or trusted image. Missing weights require an approved source, revision and destination. Creation requires explicit approval for privileged mode, host networking and IPC. Mount only the specified model directory as read-only user data. Never mount a parent, home or workspace, or replace an existing container.

Set a unique run ID, private coordinator directory, skill `VERSION` and commit or snapshot hash. Keep the serving revision separate. Record any user workload, percentile, concurrency, budget and `stop_after` overrides. Default to the [measurement contract](references/gates.md#tuning-checks-s3s5) and [S6 accuracy gate](references/gates.md#g2-gpqa-diamond-accuracy). Stop at the requested boundary and verify cleanup unless a live handoff was requested.

## Dispatch and ownership

Use native subagents. PM chooses context inheritance per assignment. If delegation is unavailable or prohibited, record why and perform both roles serially. Never start nested CLIs or change permissions.

- **PM** owns scope, assignments, shared decisions, acceptance and user updates. Give one owner the objective, authorized scope, verified paths and revisions, relevant guide sections by absolute path, trial, gates and stop point. Link existing evidence instead of pasting it. Do not repeat delegated work or research later stages while waiting.
- **Workers** own source and KB searches, code, launchers, probes, benchmarks, monitoring and detailed analysis for their assignment. Keep large outputs in the private trial. Report material changes or blockers, then return at most 200 words plus evidence paths: result, decisive numbers, producer exit or live job ID, hashes, gaps and next action.

- **Authority.** `static-only` is the default. Allow authorized setup, static analysis and inspection. No model load, service, NPU compute, benchmark or profiling. With `direct`, workers [lock original logical device IDs](references/adaptation.md#device-ownership) themselves. Full loads, services and formal measurements default to all authorized IDs. Independent probes may use disjoint subsets. Serialize shared writers, caches, ports and AISBench tools. Never preempt, reset or modify the host.
- **Access.** Use the approved SSH route, strict host verification and native Docker by ID, including during recovery. No direct fallback, secrets, environment dumps or unapproved checkpoint code. After installation and doctor, MindIE-Agent is for KB access only. Require [KB evidence](references/model-contract.md#knowledge-lookup) in S1, on failures and before tuning changes. Reuse matching findings. Report MindIE failures and missing knowledge separately.
- **Gates.** PM verifies G1, G3 and G4 on the control before S3.5–S5, including on resume. Keep `G2=pending` until S6 without a waiver. Never mark a known failure or hang as pending.
- **Profiling.** Include the [native profiling procedure](references/performance-tuning.md#native-profiling) in each profiling brief. Use `exec python3 -m sglang.profiler` for a fixed number of forward steps or call `/start_profile` directly to coordinate with traffic. Use `/stop_profile` only for manual capture. Analyze with official Ascend tools first. Do not substitute custom collectors or analyzers.
- **Tuning (S3.5–S5).** Give each owner the verified control and the [expected gain and repair procedure](references/performance-tuning.md#expected-gain-and-repair). Record a measurable prediction before the change. If results fall short, even with a small gain, require diagnosis, a code or launch-script fix where possible, and retesting. [Verify the outcome](references/gates.md#feature-outcomes) before advancing. A trace or a follow-up note is not a completed assignment.
- **State.** E0 seeds `CONTEXT.md`. PM maintains shared records in `$RUN`. Workers write [trial metadata](references/state-templates.md#trial-metajson), evidence and assigned patches. PM updates `STATE.md` on transitions: owners, trials, live jobs, last verified fact and next action. Send compatible tests to the current service owner.

### Wait and verify

Use the client's native wait for the next handoff. Only the job owner monitors startup, compilation, traffic and shutdown. A wait timeout alone is not a stall. Do not poll the same logs, rewrite unchanged state or start a second monitor. If status is uncertain, ask the owner for the last change and check only the disputed process or evidence.

PM verifies each handoff independently. Start with the summary, then check the worker and trial IDs, hashes, exit or live ownership, decisive results and cleanup against primary evidence. Filter at the source: request fields, counts or relevant lines, not whole files. For example, compare formal request timestamps with compile and profiling events. Return missing or conflicting evidence to the owner. Reconcile live jobs before clearing them or closing a worker.

### Progress and recovery

Before E0 handoff use the coordinator binding and [E0 recovery](references/environment.md#recovery). Afterwards start with the verified target's `STATE.md` and linked evidence. Recheck E0 without `--apply` only on environment drift. Preserve the original full receipt and digest before any command that rewrites its path.

- Reconcile owner, trial, process group, locks, device occupancy, port and receipts before retrying. Wait for confirmed work, including compilation, loading, measurement and external device contention. Investigate unknown status without resubmitting. On tuning resume, reconcile `open_diagnoses` with `BOTTLENECKS.md` and run the next outstanding test before starting a new direction.
- On failure, preserve the attempt and send the smallest reproducer to its owner for [triage and retest](references/adaptation.md#failure-triage). Resume at the earliest affected step. Continue independent work unless scope, a user decision or a real external blocker prevents it.
- If repeated investigation produces no new test, patch or evidence, assign a discriminating probe. If it stalls again, verify no live job remains before replacing the worker with the checkpoint and failed probe. Keep unresolved items and next tests visible. Never lower precision, workload or gates on your own.

## Stage assignments

### E0 ENVIRONMENT

Give the [environment worker](references/environment.md) the intake, mode, run ID and coordinator directory. Include authorized MindIE installation and client configuration paths. A plan ends here with its actual status. For a successful full check or setup, verify the original receipt locally in that directory using `$SKILL` and the worker's digest.

```bash
python3 -I "$SKILL/scripts/e0/e0_bootstrap.py" --config e0.json --handoff "$RECEIPT_SHA256" --json
```

Require exit 0 and `phase=all, status=ok`. Match the action, actual SSH destination including overrides, scope, image, container, weights and paths to this assignment. The digest authenticates neither freshness nor authorization. On mismatch preserve the originals and return the failing check to the [owner for handoff recovery](references/environment.md#handoff-failure). Stop after inspection or setup-only work. Otherwise verify `$RUN=<work_root>/<run_id>` and the initial context hash, then initialize [STATE.md](references/state-templates.md#statemd).

### S1 CONTRACT

On a fresh run, use the initial `STATE.md` values. Sync and hash-check `scripts/s1/` outside the weights. Run the CPU collector once on target with Python 3.11+, the verified `$WEIGHTS` directory and a fresh trial ID.

```bash
python3 -I -B "$RUN/scripts/s1/collect.py" --weights "$WEIGHTS" --run "$RUN" --out "$RUN/trials/$TRIAL/s1"
```

PM checks the collector exit and summary. Route [scan issues](references/model-contract.md#follow-up-only-where-needed) to the relevant specialist. Give three workers the same summary and verified evidence paths. Run concurrently when possible. Workers may write their own trial notes only. No device tests or model edits.

1. [Architecture](references/model-contract.md) traces the text path, loader, quantization, KV, tokenizer and serving protocol.
2. [Knowledge](references/model-contract.md#knowledge-lookup) checks KBs and related changes for fixes, gaps and boundary tests.
3. [Operators](references/operator-catalog.md) checks required operations, implementations and installed ABI.

PM [merges the verified sections](references/model-contract.md#hand-off-decisions-not-raw-files) without repeating the surveys. Give each unresolved baseline gap one concrete S2 test.

### S2 ADAPT

Assign each gap and success condition to an [adaptation worker](references/adaptation.md#s2-adaptation). With `direct`, the worker selects the smallest useful CPU or NPU test, reproduces, patches and retests. The service owner validates the integrated model with a real request. With `static-only`, report unverified paths and stop before runtime acceptance.

### S3 BASELINE

Keep the [service owner](references/adaptation.md#s3-acceptance-and-baseline) responsible for service, probes and benchmark scripts. The owner reuses matching S2 evidence, including [one real answer](references/gates.md#one-real-answer-s2s3), or asks once with `curl`. PM verifies G1, G3 and G4. Stop here for smoke-only work. Otherwise the owner measures separate unprofiled [AISBench P and D baselines](references/gates.md#tuning-checks-s3s5) as each phase is ready. PM checks each window separately. Latency misses remain valid for tuning. `stop_after=S3` ends before profiling.

### S3.5 BASELINE DIAGNOSIS

Have the owner [profile P and D separately](references/performance-tuning.md#s35-baseline-diagnosis) even if latency passed. Workers audit S2 patches, fix confirmed baseline bottlenecks first and remeasure without profiling. PM verifies the [S4 handoff](references/performance-tuning.md#s35-handoff) and preserves the original S3 results. `stop_after=S3.5` ends before features.

### S4 FEATURES (fixed order)

Assign one worker per applicable direction in the [ordered S4 table](references/performance-tuning.md#s4-choose-the-execution-path). Adapt missing code. Keep actionable shortfalls with their owners, not on a backlog for S5. Independent preparation may run in parallel.

### S5 FUSION & PROFILE (fixed order)

Follow the [S5 sequence](references/performance-tuning.md#s5-improve-and-confirm-the-operating-point). Assign existing fusions, independent trace analysis and one worker per residual hotspot. After host, capacity and permitted load tuning, have an independent worker verify finalists with matched AB/BA results, quality and rollback. PM selects eligible points or reports misses. Do not stop at the first latency pass or invent a time budget.

### S6 DELIVER

Before shutdown, the service owner runs [G2 on the final uninstrumented deployment](references/gates.md#g2-gpqa-diamond-accuracy). Assign invalid evaluations or [low accuracy](references/precision-debugging.md) to a worker for diagnosis and repair. Repeat the full gate and affected measurements after fixes. PM requires G1–G4 on the delivered configuration for full acceptance.

The owner drains and stops this run's service. PM verifies cleanup. A delivery worker drafts the report from the evidence index. PM audits and issues `reports/final-report.md` with reproducible scripts, commits, hashes, patches, quality, performance, failures, unresolved diagnoses, rollback and redacted findings. Sync approved files only. Never commit, push or publish without authorization.
