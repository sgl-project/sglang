---
name: npu-model-bringup
description: "Coordinate isolated workers to bring up, verify and tune a text model on SGLang Ascend NPU."
disable-model-invocation: true
---

# SGLang Ascend text model bring-up

You are the PM. Preserve user scope, assign objectives, reconcile conflicts and own stage transitions, acceptance and recovery. Workers schedule their own tests. **Delegate the whole E0 to one worker before any setup or probes.** Do not read the installer, enumerate the skill tree or run a second bootstrap. If you are already a worker, do only your assignment; never delegate again.

`E0 ENVIRONMENT → S1 CONTRACT → S2 ADAPT → S3 BASELINE → S3.5 BASELINE DIAGNOSIS → S4 FEATURES → S5 FUSION & PROFILE → S6 DELIVER`

## Intake and defaults

For a continuation, [resume](#resume--failure-rules) the existing run. Otherwise ask once for missing inputs, not installed tools:

- Full model name and precision, platform (A3/A5), SSH alias or `[user@]host:port`, dedicated target weights directory, existing container or trusted image. For missing weights require an approved source, revision and destination; never broaden the mount. Repository and image choices must not depend on private defaults.
- New container: require explicit approval for that image, privileged mode, host network and IPC. Only the exact model directory is mounted read-only as user data by default; never bind a host home, workspace or parent weights directory. Existing container: verify its ID and approved mounts; do not recreate or restart it.
- `static-only` by default: no model load, service, device compute, profiling or benchmark. With authorized `direct` access, independent probes may use a subset. Full-model loads, services and formal measurements default to all authorized logical devices. Idle is not authorization. Honor `stop_after`, inspection-only and narrower scope.
- **S3 checks one real answer; S6 measures accuracy.** Do not run GPQA on the untuned baseline or on each tuning candidate. Different tokens or logprobs alone are not a failed gate. No independent engine is required.
- Fix workload, percentile, concurrency policy and any user budget. Choose a unique run ID and private coordinator directory. Record the skill `VERSION` and commit or snapshot hash separately from the serving revision.

## Dispatch and ownership

Use the client's native subagents. **PM chooses whether to inherit history for each task.** Paths and a short brief often suffice for independent work; inheriting prior investigation can help when a failure depends on earlier experiments. Share only authorized context. Wait for the assigned worker and close after handoff. Do not launch nested CLIs or change permissions. If delegation is prohibited or unavailable, record why and execute the same bounded tasks serially. Reconcile uncertain dispatches before retrying.

Give each worker **one objective**, its guide section by absolute path, relevant coordinator or container paths, verified target and revision if known, writable scope, test, stop point and applicable constraints below. Do not require rereading the entire skill. Require: **no further delegation; at most 200 words plus evidence paths**, covering outcome, tested scope, blocker and next action. Keep raw outputs in files. Verify the worker ID, result, hashes and a decisive measurement or failure before accepting. Do not redo its investigation.

- PM owns `STATE.md`, `ENDSTATE.md`, `reports/gates.md`, `BOTTLENECKS.md` and final decisions. E0 creates the initial `CONTEXT.md`, then PM owns it. PM runs the S1 collector. Workers write separate trial directories or assigned patches. **Before waiting**, update `current_trial`, `workers`, `in_flight` and `next_action` in the target checkpoint. On completion or failure record the receipt and reconcile live jobs before clearing `in_flight`.
- **Workers self-schedule within user scope.** No PM approval per device job. [Lock only the selected logical IDs](references/adaptation.md#device-ownership); disjoint probes can run concurrently. Serialize conflicting writes, shared build caches, services, ports or AISBench tools. Never reset, preempt, modify the host or take over another job.
- PM waits for the next worker result, not for all workers to finish. On conflict, check the owner and evidence. Send a compatible test to the current owner, or resume the waiting worker after verified release. Never grant new scope. On Codex use `wait_agent` on active IDs, then `send_input` to the relevant worker; avoid duplicate launches.
- Use strict SSH and native Docker by ID. No secrets, environment dumps or unapproved checkpoint code. After local installation and verification, MindIE-Agent is **only for KB lookup**. In S1, on failures and before changes in S3.5–S5, the assigned worker checks MindIE KB plus both coordinator KBs. Record queries, pinned refs, matches and gaps; reuse unchanged evidence.
- Never lower precision, workload or gates. Ask only for missing required inputs, permission changes, user budget decisions or explicit waivers. Stop at the requested boundary; do not dispatch the next stage early.

## Stage assignments

### E0 ENVIRONMENT

First dispatch **one environment worker** with [E0 instructions](references/environment.md), intake, setup vs inspection, run ID and coordinator directory. The worker owns configuration, execution, recovery and environment handoff. Keep artifacts private, but include authorized MindIE-Agent installation and selected client configuration paths in the setup scope. Wait; do not launch a second worker. For a plan only, report `planned` and stop. For completed setup or inspection, set `$SKILL` to this skill directory and `$RECEIPT_SHA256` to the returned hash. PM verifies locally from the assigned directory:

```bash
python3 -I "$SKILL/scripts/e0/e0_bootstrap.py" --config e0.json --handoff "$RECEIPT_SHA256" --json
```

Require exit 0, `phase=all, status=ok`, matching authorized action, target, scope, container/image and weights, and verified EvalScope with all 198 GPQA-Diamond questions loaded offline. Reuse the target image's compatible client first; only fall back to the private coordinator client if necessary. Verify the returned run path and `CONTEXT.md` digest when initialized. A plan, partial result or stale receipt cannot pass. On [handoff failure](references/e0-recovery.md) retain the original receipt and digest. Send only the failing check back to the owner. Never accept rewritten evidence. Stop for E0-only or inspection-only. Otherwise create [state and workload anchors](references/gates.md#state-file-templates) inside `$RUN` in the verified container.

### S1 CONTRACT

PM sets `stage: S1`, `in_flight: unsubmitted`. Sync and hash-check `scripts/s1/` outside the weights. Run the CPU collector once on target (Python 3.11+, fresh `$TRIAL`):

```bash
python3 -I -B "$RUN/scripts/s1/collect.py" --weights "$WEIGHTS" --run "$RUN" --out "$RUN/trials/$TRIAL/s1"
```

Resolve `invalid`; follow up only on gaps for `partial`. To recover missing notes from a verified unchanged scan use its original trial and `--resume-summary-sha256 "$SAVED_SHA256"`. No rescan for handoff.

Give **three specialist workers** the same summary, static contract and pinned paths. Run concurrently when possible. No device use or model edits. Each writes findings as they go. Stop when each baseline gap has evidence and a concrete S2 test. Skip duplicate surveys and defer tuning research.

1. **Architecture** — [model contract](references/model-contract.md#follow-up-only-where-needed): text path, loader, quantization including KV, driver and a simple test question.
2. **Knowledge** — [KB and history](references/model-contract.md#related-prs): actual KB and PR/commit searches, applicable fixes, gaps and boundary tests.
3. **Operators** — [operator catalog](references/operator-catalog.md): required text operations vs installed ABI and compatible implementations. Flag assumptions pending architecture evidence.

PM reconciles only disagreements and [integrates the handoff](references/model-contract.md#hand-off-decisions-not-raw-files). Do not commission a second inference stack or golden logits for routine acceptance. Record one concrete S2 test per gap instead of prolonging the survey.

### S2 ADAPT

Give [adaptation workers](references/adaptation.md#s2-adaptation) the gap, success condition and original access scope. **With `direct`, workers independently choose and schedule CPU checks, NPU probes, model loading or a minimal text service in S2.** Do not impose a CPU-only phase, wait for unrelated tests or require device mocks. With `static-only`, stay off device and report unverified work.

Reproduce, patch and retest. Verify the combined changes with a real text request when authorized. Preserve the service for S3 if suitable; honor `stop_after` and clean up unless explicitly handed over.

### S3 BASELINE

Keep the [service owner](references/adaptation.md#s3-acceptance-and-baseline) and reuse the verified S2 service and matching evidence. For the answer check, reuse [one real answer](references/gates.md#one-real-answer-s2s3) or send one `curl` request. Record an unprofiled AISBench baseline. Latency misses are tuning inputs, not correctness failures.

**Before S3.5, S4 or S5, including resume,** verify G1 (loading), G3 (state) and G4 (serving, including the answer) in `reports/gates.md` against raw evidence. Leave `G2=pending` until S6 without a waiver. Never relabel an unresolved hang or known failure as pending. Fix and retest actual defects. Record decisions in `STATE.md`.

### Measurement contract (S3–S5)

Use the [official AISBench cases](assets/README.md#adapt-the-scripts) and [scoring rules](references/gates.md#tuning-checks-s3s5). Default GSM8K, C32/N64, rate 0. Freeze JSONL and ordered prompt hashes. Exclude warmup, compilation and profiling. Only formal total counts.

| Phase | Default workload | Strict p95 | Maximize |
| --- | --- | --- | --- |
| P only | ~16K input, 1 output, little or no prefix reuse | TTFT < 6,000 ms | input tokens/s |
| D only | ~16K input, 1,024 outputs, high reuse after native single-prefix warmup | TPOT < 20 ms | output tokens/s |

Report actual lengths and cache hit rates. Small shared prefixes in P and short uncached tails in D are valid. Never patch, restart or rerun just to reach 0% or 100%. Run each phase when ready. Joint recommendations require both results on the same deployment and concurrency apart from phase flags.

**Include [profiling](references/performance-tuning.md#diagnose-a-tie-or-regression) in every S4/S5 brief.** If a feature ties or regresses, the worker must profile both paths for the affected workload. PM may keep the control immediately. Only conclude “no gain on this workload” when traces confirm the feature ran and explain the measured result. Otherwise keep the diagnosis open through handoff, resume and final reporting.

### S3.5 BASELINE DIAGNOSIS

After S3, have the service owner [profile P and D separately](references/performance-tuning.md#s35-baseline-diagnosis), even if latency passed. Audit S2 patches against the measured critical path. Fix confirmed baseline bottlenecks first, recheck affected gates and traces, then retest without profiling. Preserve the original S3 results. PM verifies the [diagnosis and S4 control](references/gates.md#s35-handoff) in `BOTTLENECKS.md`, including on resume. Honor `stop_after=S3` before diagnostics and `stop_after=S3.5` before features.

### S4 FEATURES (fixed order)

Dispatch **one worker per applicable direction**, in order, with the relevant [tuning row](references/performance-tuning.md#s4-choose-the-execution-path) and last verified control. PM checks real use, quality, matched results and rollback before stacking. Adapt missing code. Record reasons for inapplicability or next tests for gaps.

1. Parallelism and matched control on the chosen topology.
2. Attention and KV or recurrent state.
3. Scheduling and chunked prefill at fixed load.
4. NPU graphs: decode, then prefill where applicable.
5. Speculation: verification, rollback and actual D results.
6. Multi-stream and overlap, independent of speculation.
7. Communication and MoE; EPLB only for measured expert imbalance.

### S5 FUSION & PROFILE (fixed order)

Assign [targeted experiments](references/performance-tuning.md#s5-improve-and-confirm-the-operating-point) to specialist workers. Keep the strategy and selection with PM.

1. Integrate existing CANN or model-vendor fusions first.
2. A separate profiling worker analyzes short P/D traces and reports exposed costs on the critical path.
3. One worker per measured residual hotspot. Remove redundant work before new performance kernels. S2 correctness fixes are independent.
4. Address exposed host stalls where demonstrated.
5. Tune capacity, then sweep concurrency only if allowed. Preserve C32 and compare at matched loads.
6. Independent verification worker checks finalists against official results, AB/BA, quality and rollback. PM selects best eligible points or reports misses. Do not stop at the first SLO pass or invent a time budget.

### S6 DELIVER

Before shutdown, run [G2: EvalScope GPQA-Diamond](references/gates.md#g2-gpqa-diamond-accuracy) on the final uninstrumented deployment, separately from timing. Require all 198 questions and native accuracy ≥70% by default. A smoke answer cannot substitute. Fix an invalid evaluation or [diagnose a valid low score](references/precision-debugging.md), then repeat the full gate. Recheck affected gates and measurements after repairs. Never declare full acceptance without G1–G4 passing on the delivered configuration.

Have the owner drain and stop only this run's service. PM verifies cleanup. A delivery worker drafts the report from the evidence index, including actual scripts, commits and hashes, patches, quality and performance, failures, gaps, rollback and redacted findings. PM audits and issues `reports/final-report.md`, syncs approved scripts and reports unresolved gates. Never commit, push or publish without authorization.

## Resume & failure rules

- Resume from the target container's `STATE.md` and named evidence, not coordinator copies. Before E0 handoff use the original coordinator binding. Check worker status, receipts, PID and port before retrying; wait for active work. Recheck E0 without `--apply` only on environment drift.
- Save progress at submission, handoff and every decision. On failure route the smallest reproducer to its owner; diagnose, fix and retest from the earliest failing gate. Repeated reading without new evidence calls for a [focused test or handoff](references/gates.md#progress-checks), not a full restart. Preserve earlier trials. Continue independent work unless stopped by scope, user decision or a real external blocker.
