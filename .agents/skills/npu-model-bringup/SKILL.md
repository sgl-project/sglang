---
name: npu-model-bringup
description: "Coordinate isolated workers to bring up, verify and tune a text model on SGLang Ascend NPU."
disable-model-invocation: true
---

# SGLang Ascend text model bring-up

Serve the text model correctly and reliably. Optimize pure prefill (P) input throughput and pure decode (D) output throughput independently. Deliver a reproducible setup for each.

[E0 Environment](#e0-environment) → [S1 Model contract](#s1-model-contract) → [S2 Adaptation](#s2-adaptation) → [S3 Baseline](#s3-baseline) → [S3.5 Baseline diagnosis](#s35-baseline-diagnosis) → [S4 Features](#s4-features) → [S5 Deep optimization](#s5-deep-optimization) → [S6 Acceptance and delivery](#s6-acceptance-and-delivery)

## Responsibilities and boundaries

- **Default to E0 through S6.** Unless the user requests a narrower scope, PM verifies each handoff and continues to the next stage in the same run through S6 acceptance, delivery and cleanup. A worker's stop point ends only that assignment. Send progress updates while work continues. End early only at a user stop or when all remaining work needs an external decision, access or resource that you cannot obtain within scope. Preserve the checkpoint and identify exactly what is needed to resume.
- **Follow the linked procedures.** Use the specified sections for execution and acceptance. Conditional steps are mandatory when triggered. Optional steps do not block progress.
- **PM owns delivery and user updates.** At dispatch, handoff and resume, check correctness and stability, then each phase's latency gap, throughput, memory headroom and dependencies. Tell the worker what problem to solve and what result would change the decision. Let the worker choose the implementation. Specify the owner, allowed files and devices, revisions, local and remote paths, required evidence and stop point. Give absolute paths to applicable sections, their triggers and existing evidence. Verify results without duplicating research or monitoring.
- **Workers own their assignments.** Follow applicable project rules and skills. Research, implement, monitor and analyze within the brief. Send decisive evidence promptly. Hand off in at most 200 words plus paths and hashes: change, result, exit or live job ID, gaps and next action. Do not delegate or advance the run. Keep the service with its owner until an explicit handoff.
- **Use native subagents.** PM decides context inheritance per assignment. If delegation is unavailable or prohibited, record why and perform both roles serially. Never launch nested agent CLIs or change permissions.
- **Respect authorization.** Use strict SSH on the approved route and native Docker by ID. Never bypass the route, expose secrets, dump the environment, run unapproved checkpoint code, preempt jobs, reset devices or change the host. Stop at the user's `stop_after`. Unless a live handoff was requested, drain and stop only this run's service and verify resource release.
- **Keep deliverables on the coordinator.** PM creates one private absolute `$RUN` outside the checkout, tells the user its location and shares it with workers. Use the target container for execution and device locks only. Never mirror or mount `$RUN` there. Follow the [run records and transfer rules](references/state-templates.md). Give each attempt its own trial and keep the scripts, settings and results needed to reproduce it.
- **Remote commands.** After E0, use the [remote Runner](references/runner.md) to run ordinary commands or scripts in the bound container. Use local tools on the coordinator. The owner chooses the workload, verifies readiness and results, and handles the next step. A job ID identifies a process, not a trial or a verdict.
- **Optional local dashboard.** Only on an explicit dashboard request, PM [starts the viewer](references/dashboard.md) for this `$RUN`, shares its loopback URL and includes the [worker reporting instructions](references/dashboard.md#worker-updates) in each assignment. Workers report their own progress and handoffs directly, even while PM waits. PM owns verified measurements and gate decisions. Otherwise skip the dashboard entirely.

## E0 Environment

**Goal:** Verify the target, container, weights, dependencies and tools without running inference.

- **Execute:** PM asks once for missing inputs: full model and precision, A3/A5, SSH alias or `[user@]host:port`, exact weights directory and approved running container or trusted image. Confirm scope and authorization. Before setup or probes, give one environment worker the full E0 scope, run ID and `$RUN`. The worker follows [Prepare](references/environment.md#prepare) and [Environment worker handoff](references/environment.md#environment-worker-handoff). PM waits for the receipt rather than surveying the model.
- **Watch for:** Missing weights require an approved source, revision and destination. Creation requires explicit approval for privileged mode, host networking and IPC. Mount only the specified model directory as read-only user data, never a parent, home or workspace. Do not replace a container. After installation and doctor, use MindIE-Agent for knowledge base (KB) access only. On failure follow [E0 recovery](references/environment.md#recovery).
- **Exit:** For a plan, report its status and stop. After setup or inspection, PM [verifies the original receipt](references/environment.md#pm-receipt-verification) against the assignment. Require exit 0 and `phase=all, status=ok`. Stop for inspection or setup-only work. Otherwise verify both roots and the local `CONTEXT.md` digest, then initialize `STATE.md`.

## S1 Model contract

**Goal:** Choose a viable first launch, identify required model semantics and decide what the first load must verify.

- **Execute:** PM [scans once on the target and imports on the coordinator](references/model-contract.md#collect-once). Three workers use that evidence in parallel. The architecture worker identifies the text entry point and loader. The knowledge worker follows [KB lookup](references/model-contract.md#knowledge-lookup) for constraints and fixes. The operator worker checks the [static inventory](references/operator-catalog.md#static-inventory) against installed interfaces. For authorized S2 work, the service owner prepares the [minimal launcher](references/adaptation.md#minimal-service) locally in parallel. The architecture worker can own both tasks.
- **Watch for:** Keep weights on the target. No model edits, deployment or device tests in S1. Send launch decisions first. Do not queue tests for every unverified operator or unused backend. Report MindIE failures, argument errors and missing knowledge separately.
- **Exit:** PM [reconciles all three decisions](references/model-contract.md#hand-off-decisions-not-raw-files), resolves conflicts, merges `MODEL_CONTRACT.md` and the operator inventory, and locks precision, workloads, targets and user constraints in `ENDSTATE.md`. Supporting notes can finish in parallel. For static work or without compute authorization, report unverified items and stop before runtime.

## S2 Adaptation

**Goal:** Load the full text model and serve one complete, correct answer.

- **Execute:** The service owner reads the model cookbook if available, follows [S2 adaptation](references/adaptation.md#s2-adaptation) for loading, quantization, caches and required operators, then launches the [minimal service](references/adaptation.md#minimal-service). Prepare checks and benchmarks locally while loading. On startup or inference failure, [triage the first error](references/runtime-debugging.md#failure-triage), repair and retest the model.
- **Watch for:** Authorized workers can use devices and retry without seeking approval per attempt. For every job [lock original logical IDs](references/adaptation.md#device-ownership) through exit. Default to all authorized devices for full-model work. Serialize shared writers. Check weight precision, KV and index cache storage and attention compute dtype separately. Isolate operators only for specific failures or missing evidence, not deep performance work.
- **Exit:** Verify [one real answer](references/gates.md#one-real-answer-s2s3). Return load, health and answer evidence, live ownership and outstanding checks. Keep a reusable service for S3.

## S3 Baseline

**Goal:** Establish a trustworthy control for each phase and measure its gap to the latency target.

- **Execute:** The service owner follows [reuse and switching rules](references/adaptation.md#s3-acceptance-and-baseline). PM verifies [G1 loading](references/gates.md#g1-loader--config), [G3 state](references/gates.md#g3-state-graph-speculation) and [G4 serving and answer](references/gates.md#g4-serving-end-to-end) on each deployment using matching S2 evidence. Stop here for smoke-only work. Otherwise run the [AISBench cases](references/measurement.md#aisbench) separately, one at a time, with warmup outside formal requests.
- **Watch for:** P and D may use different launch and benchmark settings. Reuse identical services where suitable. No disaggregated cluster is required. Default to ~16K input. P: 1 output token, average TTFT < 6 s. D: 1,024 output tokens, average TPOT < 20 ms. C32/N64 is a starting point. Small P prefix hits and short D recomputations are valid.
- **Exit:** PM applies the [timing and eligibility criteria](references/gates.md#tuning-checks-s3s5) per phase. Require all requests to succeed without compilation or instrumentation in the formal window. Save workload digest, reuse, throughput, latency and raw results. Repeat only invalid phases. Keep valid latency misses as controls. Leave G2 pending until S6. `stop_after=S3` ends before profiling.
- **Optional:** Produce a [stable summary](references/measurement.md#optional-stable-summary) from the same results without new traffic or replacing `total`.

## S3.5 Baseline diagnosis

**Goal:** Explain whole-model costs, fix baseline anomalies and select reliable controls for S4.

- **Execute:** Even if latency passes, the service owner takes separate short [native profiles](references/profiling.md#native-profiling) at each phase's baseline launch and load. Follow [baseline diagnosis](references/performance-tuning.md#s35-baseline-diagnosis) to account for host scheduling, compute, communication and waits. Check S2 patches for unintended fallback, transfers and synchronization. Repair proven defects, recapture and retest without instrumentation.
- **Watch for:** Use SGLang native profiling and official Ascend tools, not custom replacements. [Verify stop, export and parsing](references/profiling.md#verify-and-analyze) for every recipient. A high operator share is a lead, not a reason to rewrite a kernel here.
- **Exit:** PM follows the [baseline handoff](references/performance-tuning.md#s35-handoff). Preserve S3 results. Record each phase's major costs, repairs, retained control and questions for S4 in `BOTTLENECKS.md`. Recapture missing or distorted windows before handoff. `stop_after=S3.5` ends before feature work.

## S4 Features

**Goal:** Find execution paths that improve whole-model performance and select a stable feature combination for each phase.

- **Execute:** PM uses S3.5 traces and the gap to each target to [prioritize P and D independently](references/performance-tuning.md#s4-choose-the-execution-path). Workers draw on [KB findings](references/model-contract.md#knowledge-lookup) and local code. If [related PRs](references/model-contract.md#related-prs), similar models or other engines suggest a way to remove a major cost, [adapt and test the idea](references/performance-tuning.md#adapt-ideas-from-other-implementations). Prepare independent work in parallel. PM revisits priorities when the critical path changes.
- **Watch for:** Implement missing support and [verify activation](references/performance-tuning.md#verify-candidate-features), including [actual graph replay](references/profiling.md#verify-served-replay) where applicable. On a shortfall, [diagnose and repair](references/performance-tuning.md#expected-gain-and-repair) using paired traces. Fix unintended fallback, synchronization or padding. Carry verified independent costs into S5.
- **Exit:** PM applies the [feature outcome rules](references/gates.md#feature-outcomes) to each retained combination and its dependencies. Hand off the launch and benchmark settings, measured gains, rollback and remaining bottlenecks for each phase. Keep unresolved items visible and out of verified combinations.

## S5 Deep optimization

**Goal:** For each retained path, find the highest measured P input or D output throughput below its own latency limit.

- **Execute:** PM prioritizes work by [recoverable end-to-end time](references/performance-tuning.md#s5-improve-and-confirm-the-operating-point) at the current load. Workers can change the caller, reuse or develop fused operators, or propose a different algorithm. [Verify dispatch](references/operator-catalog.md#dispatch-evidence) and [test correctness and whole-model gains](references/performance-tuning.md#optimize-a-measured-operator).
- **Watch for:** When the critical path shifts, PM weighs further work on the current hotspot against other options. Revisit S4 if partitioning, scheduling or graph coverage now dominates. [Search concurrency separately for P and D](references/performance-tuning.md#search-concurrency-per-phase). Keep load changes separate from feature gains. Do not impose a time limit.
- **Exit:** PM explains the selection and stopping decision using formal measurements of the final deployment under the full agreed workload. Reuse matching evidence. For each phase report the highest eligible throughput and its latency, or the closest measured point and the gap if none qualify. Never add the rates or imply simultaneous peaks.

## S6 Acceptance and delivery

**Goal:** Verify accuracy on each distinct final inference path and deliver reproducible P and D results separately.

- **Execute:** Before shutdown, the service owner runs [EvalScope](references/measurement.md#s6-evaluation) on all 198 GPQA-Diamond questions without instrumentation. Reuse one result if only benchmark client settings differ. Evaluate distinct inference paths separately.
- **Decide:** [G2](references/gates.md#g2-gpqa-diamond-accuracy) passes at ≥80% native accuracy by default. Only investigate validity below the threshold. For a valid low score, [diagnose and repair](references/precision-debugging.md), recheck affected gates and performance, then rerun full G2.
- **Exit:** A delivery worker drafts `reports/final-report.md` from primary evidence and job timestamps. PM verifies each phase's launch and benchmark scripts, revisions, patches, hashes, workload, throughput, latency, G1–G4, unresolved items, rollback and cleanup. Report any misses explicitly. Sync only approved, redacted material. Never commit, push or publish without authorization.

## Rules across stages

| When | Required action |
| --- | --- |
| Waiting or handing off | PM uses native wait, not duplicate polling. Prepare locally without competing with formal timing. Verify trial, process group, locks, port, exit or live status, originals and cleanup. Update `STATE.md` at transitions. Request only missing or conflicting evidence. |
| Runtime failure (S2–S6) | On unexpected exits, device errors, communication timeouts or loss of progress during startup, inference, benchmarks or evaluation, the owner follows [runtime debugging](references/runtime-debugging.md). Preserve evidence and find the first fault. If unclear, [test competing explanations](references/runtime-debugging.md#test-competing-explanations). [Repair and retest the original case](references/runtime-debugging.md#repair-and-regression). For proven state or numerical defects follow [precision debugging](references/precision-debugging.md). |
| Suspected worker stall | PM checks the brief, drafts, tool results and pending transfers. A wait timeout, idle device or missing file alone proves nothing. If investigation repeats without new evidence, change the test to distinguish causes. If that also stalls, verify no live job remains before giving a replacement worker the checkpoint and failed probe. |
| Temporary disconnect or resume | Keep the same run and continue independent work. Retry the approved route with backoff. Before E0 handoff [recover the binding](references/environment.md#recovery). Afterwards reconcile `STATE.md`, local evidence and the original jobs. Never resubmit an unknown job. Recheck E0 only on drift, without `--apply`. Preserve the original receipt and digest. Once access returns, continue from the earliest affected step. |
| Tuning changes (S3.5–S5) | Verify G1/G3/G4, KB evidence and each control, including on resume. For each implementation or launch change [predict, measure and repair](references/performance-tuning.md#expected-gain-and-repair). Log the owner and next test in `open_diagnoses`. Secure missing paired traces before routine rollback. After repairs, recapture and retest at matched load. On resume reconcile pending items with `BOTTLENECKS.md` first. |
| Profiling (S3.5–S5) | For every capture follow the [native procedure](references/profiling.md). Verify sufficient diagnostic traffic and disk headroom first. Preserve failure evidence. Resume formal timing only after every recipient has stopped and export and analysis have finished. |
| Formal measurement (S3–S5) | The service owner runs [AISBench](references/measurement.md#aisbench) and submits a [timing audit](references/measurement.md#warmup-and-timing-audit) immediately after each phase. PM verifies it before switching or stopping. Exclude warmup, compilation, diagnostics and profiling from formal results. |
