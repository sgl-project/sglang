# Run record templates

Keep records on the coordinator. E0 seeds the context, PM owns shared records after handoff, and trial owners write their own metadata. Keep the original layout on resume. Link unchanged evidence. Each retry needs its own trial with the change, result and remaining question. Skip duplicate narratives.

## Paths and revisions

- **Coordinator.** `$SKILL` is the absolute path to the installed skill. Keep E0 files, shared state, assignments, drafts, analysis and reports in `$RUN`. Each attempt uses `$LOCAL_TRIAL=$RUN/trials/<trial-id>` for `meta.json`, scripts, patches and results. Unqualified artifact paths are local.
- **Target container.** Keep device locks in `$REMOTE_RUN=<work_root>/<run_id>` and execution copies in `$REMOTE_TRIAL=$REMOTE_RUN/trials/<trial-id>`. Stage only necessary scripts, patches and runtime inputs. Do not maintain a remote copy of agent state.
- **Run identity.** Record the run ID, skill `VERSION` and commit or snapshot digest separately from the actual serving revision. Record user overrides for workloads, percentiles, concurrency, budget and `stop_after`.

## Artifact transfer

1. Create the assigned local trial first. For a remote job, confirm the E0 target, full container ID, mounts, execution directory and deployed revision. Prepare changes locally against that revision. Transfer only named inputs over verified SSH and `docker exec -i`. Compare SHA256, check `git apply --check` before applying a patch and verify the resulting diff. Preserve unrelated changes.
2. Return the actual producer exit, logs, results and gate evidence to the local trial, including on failure. Stream named regular files without a TTY into fresh private staging, reject links and traversal, and compare hashes before accepting them. Do not transfer weights, credentials or data outside the approved scope. If interrupted, reconcile the job and retry only the missing transfer.
3. Analyze oversized traces or dumps in place when necessary. Keep the analysis, relevant excerpts and an index of the container ID, absolute paths, sizes and digests locally. Retain originals. Record missing or restricted evidence explicitly. Do not accept a result that cannot be checked. Verify local retention or authorized export before disposing of any container.

## `STATE.md`

PM initializes this after E0 handoff. The initial values below are ready for the S1 collector. Keep one line per field. Record any authorized scope changes in `waivers`. During overlapping work, `stage` tracks the approved execution stage. List unfinished supporting work separately under `workers`. Record each live job under `in_flight` until reconciled.

Allowed stages are `E0|S1|S2|S3|S3.5|S4|S5|S6|blocked`. Status is `in_progress`, `waiting_user`, `blocked` or `done`. Before E0 handoff use the coordinator binding. After submission record job ID, PID and receipt in `in_flight`, or `unknown` until reconciled. Record terminal and cleanup evidence before clearing it.

```markdown
# Bring-up state
- run_id: <run_id>
- stage: S1
- status: in_progress
- updated_at: <ISO8601>
- model: <full model name>
- target: <alias> / container <container> / weight <path>
- npu_access_mode: <copy npu_mode from the E0 host evidence>
- stop_after: <stage or ->
- gates: G1=pending, G2=pending, G3=pending, G4=pending
- current_trial: -
- workers: <role, worker ID or inline reason, absolute local trial, assigned files, status>
- in_flight: unsubmitted
- last_evidence: <confirmed or falsified fact, path:line or hash>
- phase_pairs: P=<control, candidate, window audit, verdict>; D=<control, candidate, window audit, verdict>; <next action>
- open_diagnoses: <item, phase, control trial, BOTTLENECKS.md entry, owner, next test and any external prerequisite, or none>
- next_action: <one concrete next step>
- blockers: <list with evidence paths>
- waivers: <none | user-confirmed scope changes>
```

## `CONTEXT.md`

The environment worker links the original coordinator receipt. Leave later-stage fields pending until verified.

```markdown
# Shared anchors
- e0_receipt: <coordinator path to E0_RESULT.json> sha256=<digest>
- machine: <IP> (hostname=<hostname>, host_tz=<tz>, container_tz=<tz>)
- container: <name> id=<full container ID> image_id=<digest> image_labels=<...> mounts=<...>
- repo: <target runtime path> commit=<sha> dirty=<yes/no> dirty_diff_sha=<...>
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
- npu_access_mode: <copy npu_mode from the E0 host evidence>
- scripts: <local trial path> sha256=<...> deployed_path=<target copy when applicable>
- accuracy: <E0 runtime, EvalScope CLI/version, GPQA-Diamond directory/revision/SHA256, 198 samples>
- kb_refs: [id@rev, ...] (conditions matched: apply|reference)
- run_dir: <absolute coordinator path to $RUN>
- remote_run: <container-local work_root>/<run_id>
- host_mounts: <only user-authorized mounts, e.g. weights ro>
```

## `ENDSTATE.md`

PM records the agreed measurement contract and G2 settings in S1. Fill in actual workload digests and serving settings before each comparison.

```markdown
# Locked end-state contract
- P: <workload, TTFT limit, input throughput objective, initial serve and bench trials, concurrency search or explicit user limit>
- D: <workload, TPOT limit, output throughput objective, initial serve and bench trials, concurrency search or explicit user limit>
- comparison_groups: <per phase and load, device set, precision, ordered input digest, request count, concurrency and rate>
- launch_options: <initial topology and permitted variants per phase, locked constraints>
- g2: <E0 EvalScope version and dataset digest, locked G2 settings and threshold>
- generation: <served ID, template, locked generation settings, budget check and smoke evidence>
```

## `BOTTLENECKS.md`

PM starts this at S3.5. Keep a short whole-model summary above the evidence entries. Update it when the retained configuration or priorities change. Link existing trials and fill only applicable fields. Observations alone need no candidate, prediction or experiment.

```markdown
# Whole-model status
- P: <retained launch and benchmark trial IDs and hashes, tested C/N, best eligible input rate with its average TTFT, or closest measured point and gap>
- D: <retained launch and benchmark trial IDs and hashes, tested C/N, best eligible output rate with its average TPOT, or closest measured point and gap>
- Per deployment: <topology and features, correctness and stability evidence, memory headroom, reasons to continue, change direction or stop>
- Residual costs: <phase, call, shape, exposed cost, evidence, conditions for reassessment and disposition on the selected deployment>
```

For each implementation or launch change keep the original prediction and one entry per affected phase. In [STATE.md](#statemd) link `phase_pairs` and `open_diagnoses` to that entry. A residual cost is a lead for reassessment, separate from unresolved work.

```markdown
# <item> / <P or D> / <owner>
- Priority: <recoverable time at served shapes, frequency, risk and reason for choosing this change>
- Prediction before change: <control A, exposed cost per unit, proposed change B, expected trace and metric deltas, guardrails>
- Comparison: <A/B trial IDs, workload hash, actual shapes and work, formal windows, throughput and average latency, drift or uncertainty>
- Capture: <per arm, mode, sanitized command, exit, coverage, stop and parse per recipient, evidence index or gap>
- Traces: <official tool and references to A/B ranks, streams and intervals, actual calls and fallback, any tooling approval>
- Critical path: <first divergent producer → waiting consumer, deployed file:line, time saved, added, hidden and unexplained per unit>
- Diagnosis: <alternative causes, one test, expected signal and observation, what remains possible>
- Repair: <diff and loaded artifact digests, checks, repeat trace, clean retest vs B and A, or controlled evidence of a limit>
- Decision: <met | limited | open | blocked, reason, next test or resumption condition>
- Deployment: <retained trial, rollback and live ownership, next exposed cost>
```

## trial `meta.json`

Write `$LOCAL_TRIAL/meta.json` on the coordinator before starting. Use local paths relative to that trial for `script_path` and `outputs`. Set `remote_trial` only for jobs staged on the target. Keep the exit code null until the producer exits. Record only outputs that exist.

Use existing job timestamps to summarize time from run start to first full launch, first correct answer and first valid result for each of P and D in the final report. Note retry gaps, invalid windows and external waits separately. Mark missing times unknown. No new monitor or time limit is needed.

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
  "script_path": "<trial-relative script path>",
  "remote_trial": null,
  "script_sha256": "<sha256>",
  "params": {},
  "workload_digest": "<digest>",
  "exit_code": null,
  "outputs": ["serve/startup.log", "profiles/", "results/"]
}
```
