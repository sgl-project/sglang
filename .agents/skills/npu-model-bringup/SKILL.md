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

- **PM** owns the [whole-model decisions](#whole-model-decisions), assignments, acceptance and user updates. Each brief names the decision, allowed changes, evidence needed and stop condition. Give the owner the revisions, applicable sections by absolute path, local trial and expected files. Label remote execution paths separately. Link existing evidence. Do not repeat delegated work or research later stages while waiting.
- **Workers** own source and KB searches, patches, scripts, job monitoring and analysis for their assignment. Analyze large traces on the target if needed. Keep results locally. Send decisive evidence as it arrives. Return at most 200 words plus paths covering the change, result, exit or live job ID, hashes, gaps and next action. Link existing evidence instead of writing a fresh report per attempt.

- **Authority.** `static-only` is the default. Allow authorized setup, static analysis and inspection. No model load, service, NPU compute, benchmark or profiling. With `direct`, workers [lock original logical device IDs](references/adaptation.md#device-ownership) themselves. Full loads, services and formal measurements default to all authorized IDs. Independent probes may use disjoint subsets. Serialize shared writers, caches, ports and AISBench tools. Never preempt, reset or modify the host.
- **Access.** Use the approved SSH route, strict host verification and native Docker by ID, including during recovery. No direct fallback, secrets, environment dumps or unapproved checkpoint code. After installation and doctor, MindIE-Agent is for KB access only. Require [KB evidence](references/model-contract.md#knowledge-lookup) in S1, on failures and before tuning changes. Reuse matching findings. Report MindIE failures and missing knowledge separately.
- **Gates.** PM verifies G1, G3 and G4 on the control before S3.5–S5, including on resume. Keep `G2=pending` until S6 without a waiver. Never mark a known failure or hang as pending.
- **Profiling.** Include the [native procedure](references/performance-tuning.md#native-profiling) in each profiling brief. Choose `exec python3 -m sglang.profiler` or `/start_profile` for the deployed mode and authentication. Use `/stop_profile` only for supported manual capture. Use official Ascend tools. No custom collectors or analyzers.
- **State.** E0 seeds `CONTEXT.md`. PM maintains shared records in `$RUN`. Workers write [trial metadata](references/state-templates.md#trial-metajson), evidence and assigned patches. PM updates `STATE.md` on transitions with owners, trials, live jobs, last verified fact and next action. Send compatible tests to the current service owner.

### Whole-model decisions

**Optimize pure P and pure D independently.** Each has its own service launch, AISBench settings, control and winner. They may differ in topology, features, cache policy, concurrency and request count. Reuse an identical service when suitable. Run separately on shared resources. No disaggregated deployment is required.

At dispatch, handoff and resume, PM checks each retained path against `ENDSTATE.md`. Protect correctness and stability first. Track each phase's latency gap, throughput, memory headroom and dependencies in [BOTTLENECKS.md](references/state-templates.md#bottlenecksmd). C32/N64 is a starting point. Only explicit user constraints fix client load across trials.

- **Fix now** within the active stage and authorization. Once adaptation starts, repair correctness, stability and implementation defects on the selected path, including required operators. Verify repairs on the model. Static findings guide the first launch.
- **Investigate now** when a change falls short. For each implementation or launch change open `STATE.md` → `open_diagnoses` with an owner, control and affected phases. [Predict, test and repair](references/performance-tuning.md#expected-gain-and-repair) within the stage's scope. Secure missing comparison traces before routine rollback. PM [verifies each phase](references/gates.md#feature-outcomes) before advancing.
- **Reassess in S5** when a working path has independent optimization potential. Record the observed cost and conditions. A high operator share alone creates no assignment. Never move an unexplained loss, broken feature or missing verification into that list.

### Wait and verify

Keep the owner on the live job. Use waiting time for local preparation within scope. Keep competing work off the target during formal timing. Preparation does not authorize a live change or a stage transition. PM uses native wait, checks [recovery evidence](#progress-and-recovery) on uncertainty and avoids duplicate monitoring. A wait timeout alone is not a stall.

PM checks each short handoff against primary evidence. Verify ownership, hashes, exit or live job, results and cleanup. For every S3–S5 measurement check [the actual request window](references/measurement.md#warmup-and-timing-audit) before planned shutdown or a configuration change. Request only missing or conflicting evidence. Reconcile live jobs before clearing them or closing a worker.

### Progress and recovery

Before E0 handoff use the coordinator binding and [E0 recovery](references/environment.md#recovery). Afterwards resume from `$RUN/STATE.md` and the local evidence index. Keep existing runs on their recorded layout. Recheck E0 without `--apply` only on environment drift. Preserve the original full receipt and digest before any command that rewrites its path.

- Before declaring a stall or closing a worker, check the exact assigned local paths, drafts, tool results and any pending transfer with the owner. Missing files or an idle device alone prove nothing. Recover misplaced work and resume from verified progress instead of restarting the survey.

- Reconcile owner, trial, process group, locks, device occupancy, port and receipts before retrying. Wait for confirmed work, including compilation, loading, measurement and external device contention. Investigate unknown status without resubmitting. On tuning resume, reconcile `open_diagnoses` with `BOTTLENECKS.md` and run the next outstanding test before starting a new direction.
- On failure, preserve the attempt and send the smallest reproducer to its owner for [triage and retest](references/adaptation.md#failure-triage). Resume at the earliest affected step. Continue independent work unless scope, a user decision or a real external blocker prevents it.
- If repeated investigation produces no new test, patch or evidence, assign a discriminating probe. If it stalls again, verify no live job remains before replacing the worker with the checkpoint and failed probe. Keep unresolved items and next tests visible. Preserve locked precision, phase workloads and gates. Vary client load within the agreed search scope.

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

**Establish a baseline for each phase.** The [service owner](references/adaptation.md#s3-acceptance-and-baseline) reuses compatible services and matching S2 evidence. PM verifies G1, G3, G4 and [one real answer](references/gates.md#one-real-answer-s2s3) on each deployment before timing. Stop here for smoke-only work. Otherwise run [AISBench P and D](references/measurement.md#aisbench) separately. Keep verified windows even when latency misses. `stop_after=S3` ends before profiling.

### S3.5 BASELINE DIAGNOSIS

**Explain whole-model costs and correct baseline anomalies.** [Profile P and D](references/performance-tuning.md#s35-baseline-diagnosis) even if latency passed. Audit adaptation patches. Fix and remeasure demonstrated defects. Identify which features could change the dominant costs. PM verifies the [controls for S4](references/performance-tuning.md#s35-handoff) and preserves S3. `stop_after=S3.5` ends before features.

### S4 FEATURES (fixed order)

**Develop features and select a combination for each phase.** Assign one owner per applicable [direction](references/performance-tuning.md#s4-choose-the-execution-path). Implement missing support, prove activation and fix feature-specific losses. Decide what to keep from whole-model results. Recheck interactions after topology, batching or execution changes. Hand off each phase’s verified launch, benchmark, trade-offs and explained residual costs. Independent preparation may run in parallel.

### S5 FUSION & PROFILE (fixed order)

**Optimize each retained deployment in depth.** [Evaluate fusions and reassess hotspots](references/performance-tuning.md#s5-improve-and-confirm-the-operating-point) at the actual P and D loads. Have an independent analyst rank exposed costs for each. Assign deep operator work only on confirmed hotspots. After host and capacity tuning, PM checks [independent concurrency searches](references/performance-tuning.md#search-concurrency-per-phase), matched AB/BA results, quality and rollback for each phase. Report eligible points or misses. Do not invent a time budget.

### S6 DELIVER

**Deliver reproducible P and D results separately.** Before shutdown, the service owner runs [G2 for each distinct final inference path](references/gates.md#g2-gpqa-diamond-accuracy) without instrumentation. Route [hangs](references/adaptation.md#hangs-during-serving-or-evaluation), other invalid evaluations and [valid low scores](references/precision-debugging.md) to their owners for repair. Refresh affected measurements and repeat the full gate after fixes. PM links each result to its own launch and benchmark scripts, load, latency, throughput and G1–G4 evidence.

The owner drains and stops this run's service. PM verifies cleanup. A delivery worker drafts the report from the evidence index and [existing job timestamps](references/state-templates.md#trial-metajson). PM audits and issues `reports/final-report.md` with reproducible scripts, commits, hashes, patches, quality, performance, failures, unresolved diagnoses, rollback and redacted findings. Sync approved files only. Never commit, push or publish without authorization.
