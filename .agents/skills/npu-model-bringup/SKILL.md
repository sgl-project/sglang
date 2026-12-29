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

Record the run ID, skill `VERSION` and commit or snapshot hash separately from the serving revision. Record user workload, percentile, concurrency, budget and `stop_after` overrides. Default to the [measurement contract](references/gates.md#tuning-checks-s3s5) and [S6 accuracy gate](references/gates.md#g2-gpqa-diamond-accuracy). Stop at the requested boundary and verify cleanup unless a live handoff was requested.

## Files and execution

- **Coordinator** (where the agent runs, including its local container). PM creates one private absolute `$RUN` outside the checkout for this run and tells the user its location. PM and workers share it. Keep E0 files, state, assignments, drafts, analysis and reports here. Each owner writes `meta.json`, scripts, patches and results in `$LOCAL_TRIAL=$RUN/trials/<trial-id>`. Unqualified artifact paths are local.
- **Target container** (execution only). Use `$REMOTE_RUN=<work_root>/<run_id>` for device locks and `$REMOTE_TRIAL=$REMOTE_RUN/trials/<trial-id>` for jobs that need the target. Stage only required scripts, patches and runtime inputs. Never mirror `$RUN`, mount it on the target or maintain a remote copy of agent state. Follow the [transfer and evidence rules](references/state-templates.md#artifact-transfer).

## Dispatch and ownership

Use native subagents. PM chooses context inheritance per assignment. If delegation is unavailable or prohibited, record why and perform both roles serially. Never start nested CLIs or change permissions.

- **PM** owns scope, assignments, shared decisions, acceptance and user updates. Give each owner the absolute local trial and expected filenames. Label any remote execution path separately. Specify the objective, scope, revisions, guide sections by absolute path, gates and stop point. Link existing evidence. Do not repeat delegated work or research later stages while waiting.
- **Workers** own source and KB searches, code, launchers, probes, benchmarks, monitoring and detailed analysis for their assignment. Large traces may be analyzed on the target. Write conclusions and supporting results locally. Report material changes or blockers, then return at most 200 words plus local evidence paths covering decisive numbers, producer exit or live job ID, hashes, gaps and next action.

- **Authority.** `static-only` is the default. Allow authorized setup, static analysis and inspection. No model load, service, NPU compute, benchmark or profiling. With `direct`, workers [lock original logical device IDs](references/adaptation.md#device-ownership) themselves. Full loads, services and formal measurements default to all authorized IDs. Independent probes may use disjoint subsets. Serialize shared writers, caches, ports and AISBench tools. Never preempt, reset or modify the host.
- **Access.** Use the approved SSH route, strict host verification and native Docker by ID, including during recovery. No direct fallback, secrets, environment dumps or unapproved checkpoint code. After installation and doctor, MindIE-Agent is for KB access only. Require [KB evidence](references/model-contract.md#knowledge-lookup) in S1, on failures and before tuning changes. Reuse matching findings. Report MindIE failures and missing knowledge separately.
- **Gates.** PM verifies G1, G3 and G4 on the control before S3.5–S5, including on resume. Keep `G2=pending` until S6 without a waiver. Never mark a known failure or hang as pending.
- **Profiling.** Include the [native profiling procedure](references/performance-tuning.md#native-profiling) in each profiling brief. Use `exec python3 -m sglang.profiler` for a fixed number of forward steps or call `/start_profile` directly to coordinate with traffic. Use `/stop_profile` only for manual capture. Analyze with official Ascend tools first. Do not substitute custom collectors or analyzers.
- **Tuning (S3.5–S5).** Give each owner the verified control and the [expected gain and repair procedure](references/performance-tuning.md#expected-gain-and-repair). Record a measurable prediction before the change. If results fall short, even with a small gain, require diagnosis, a code or launch-script fix where possible, and retesting. [Verify the outcome](references/gates.md#feature-outcomes) before advancing. A trace or a follow-up note is not a completed assignment.
- **State.** E0 seeds `CONTEXT.md`. PM maintains shared records in `$RUN`. Workers write [trial metadata](references/state-templates.md#trial-metajson), evidence and assigned patches. PM updates `STATE.md` on transitions: owners, trials, live jobs, last verified fact and next action. Send compatible tests to the current service owner.

### Wait and verify

Use the client's native wait for the next handoff. Only the job owner monitors startup, compilation, traffic and shutdown. A wait timeout alone is not a stall. Do not poll the same logs, rewrite unchanged state or start a second monitor. If status is uncertain, check the owner's latest progress and the [recovery evidence](#progress-and-recovery).

PM verifies each handoff independently. Start with the summary, then check the worker and trial IDs, hashes, exit or live ownership, decisive results and cleanup against primary evidence. Filter at the source: request fields, counts or relevant lines, not whole files. For example, compare formal request timestamps with compile and profiling events. Return missing or conflicting evidence to the owner. Reconcile live jobs before clearing them or closing a worker.

### Progress and recovery

Before E0 handoff use the coordinator binding and [E0 recovery](references/environment.md#recovery). Afterwards resume from `$RUN/STATE.md` and the local evidence index. Keep existing runs on their recorded layout. Recheck E0 without `--apply` only on environment drift. Preserve the original full receipt and digest before any command that rewrites its path.

- Before declaring a stall or closing a worker, check the exact assigned local paths, drafts, tool results and any pending transfer with the owner. Missing files or an idle device alone prove nothing. Recover misplaced work and resume from verified progress instead of restarting the survey.

- Reconcile owner, trial, process group, locks, device occupancy, port and receipts before retrying. Wait for confirmed work, including compilation, loading, measurement and external device contention. Investigate unknown status without resubmitting. On tuning resume, reconcile `open_diagnoses` with `BOTTLENECKS.md` and run the next outstanding test before starting a new direction.
- On failure, preserve the attempt and send the smallest reproducer to its owner for [triage and retest](references/adaptation.md#failure-triage). Resume at the earliest affected step. Continue independent work unless scope, a user decision or a real external blocker prevents it.
- If repeated investigation produces no new test, patch or evidence, assign a discriminating probe. If it stalls again, verify no live job remains before replacing the worker with the checkpoint and failed probe. Keep unresolved items and next tests visible. Never lower precision, workload or gates on your own.

## Stage assignments

### E0 ENVIRONMENT

**Establish a reproducible environment without inference.** Give one [environment worker](references/environment.md) the intake, mode, run ID and absolute `$RUN` path. Include authorized MindIE installation and client configuration. A plan ends with its actual status. For a successful full check or setup, verify the original coordinator receipt against the worker's digest.

```bash
python3 -I "$SKILL/scripts/e0/e0_bootstrap.py" --config "$RUN/e0.json" --handoff "$RECEIPT_SHA256" --json
```

Require exit 0 and `phase=all, status=ok`. Match the action, actual SSH destination including overrides, scope, image, container, weights and paths to this assignment. The digest authenticates neither freshness nor authorization. On mismatch preserve the originals and return the failing check to the [owner for handoff recovery](references/environment.md#handoff-failure). Stop after inspection or setup-only work. Otherwise check both roots and the local `CONTEXT.md` digest, then initialize [STATE.md](references/state-templates.md#statemd) in `$RUN`.

### S1 CONTRACT

**Choose a viable text baseline.** PM runs [one target scan and a local import](references/model-contract.md#collect-once). Verify the producer exit, paths and digests. Keep weights on the target. Share the evidence with three analysts in separate local trials. Run concurrently when possible. Ask for startup findings and sources first. Route [scan issues](references/model-contract.md#follow-up-only-where-needed) to the relevant owner.

1. [Architecture](references/model-contract.md) identifies the text entry point, loader, precision, KV, tokenizer and required flags.
2. [Knowledge](references/model-contract.md#knowledge-lookup) checks the KBs and relevant fixes for startup constraints.
3. [Operators](references/operator-catalog.md#static-inventory) checks required implementations and installed ABI. PM merges the catalog and assigns only launch dependencies.

For `direct` runs continuing to S2, have the service owner [draft the launcher locally](references/adaptation.md#minimal-service) during this analysis. The architecture worker can own both tasks. No deployment, model edits or device tests in S1.

PM verifies the [launch decisions](references/model-contract.md#hand-off-decisions-not-raw-files) from all three roles. For `stop_after=S1`, finish the static handoff and stop. Otherwise record the decisions and move to S2 without waiting for supporting notes. Track unfinished work in `STATE.md`.

### S2 ADAPT

**Serve the full text model and get a correct answer.** With `direct`, the [service owner](references/adaptation.md#s2-adaptation) fixes startup and correctness issues on the selected path. Use supplied examples and native commands. Avoid custom frameworks and speculative operator tests. Prepare checks and benchmarks locally during loading. Report the live job and first correct answer promptly. Keep the same owner into S3 when in scope. With `static-only`, report unverified paths and stop before runtime acceptance.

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
