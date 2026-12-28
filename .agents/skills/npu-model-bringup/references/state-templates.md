# Run record templates

Keep all records on the coordinator. E0 seeds the context, PM owns shared records after handoff, and trial owners write their own metadata. On resume, open the existing records in their original location. Do not silently migrate a live run.

## Artifact transfer

1. Create the assigned local trial first. For a remote job, confirm the E0 target, full container ID, mounts, execution directory and deployed revision. Prepare changes locally against that revision. Transfer only named inputs over verified SSH and `docker exec -i`. Compare SHA256, check `git apply --check` before applying a patch and verify the resulting diff. Preserve unrelated changes.
2. Return the actual producer exit, logs, results and gate evidence to the local trial, including on failure. Stream named regular files without a TTY into fresh private staging, reject links and traversal, and compare hashes before accepting them. Do not transfer weights, credentials or data outside the approved scope. If interrupted, reconcile the job and retry only the missing transfer.
3. Analyze oversized traces or dumps in place when necessary. Keep the analysis, relevant excerpts and an index of the container ID, absolute paths, sizes and digests locally. Retain originals. Record missing or restricted evidence explicitly. Do not accept a result that cannot be checked. Verify local retention or authorized export before disposing of any container.

## `STATE.md`

PM initializes this after E0 handoff. Use one line per field. The initial values below are ready for the S1 collector. Record any authorized scope changes in `waivers`.

Allowed stages are `E0|S1|S2|S3|S3.5|S4|S5|S6|blocked`. Status is `in_progress`, `waiting_user`, `blocked` or `done`. Before E0 handoff use the coordinator binding. After submission record job ID, PID and receipt in `in_flight`, or `unknown` until reconciled. Record terminal and cleanup evidence before clearing it.

```markdown
# Bring-up state
- run_id: <run_id>
- stage: S1
- status: in_progress
- updated_at: <ISO8601>
- model: <full model name>
- target: <alias> / container <container> / weight <path>
- npu_access_mode: <direct|static-only>
- stop_after: <stage or ->
- gates: G1=pending, G2=pending, G3=pending, G4=pending
- current_trial: -
- workers: <role, worker ID or inline reason, absolute local trial, assigned files, status>
- in_flight: unsubmitted
- last_evidence: <confirmed or falsified fact, path:line or hash>
- phase_pairs: P=<baseline, candidate>; D=<baseline, candidate>; <deferred dependency + next probe>
- open_diagnoses: <feature, phase, BOTTLENECKS.md entry, owner, next test and any external prerequisite, or none>
- next_action: <one concrete next step>
- blockers: <list with evidence paths>
- waivers: <none | user-confirmed scope changes>
```

## `CONTEXT.md`

The [environment worker](environment.md#handoff) links the original coordinator receipt. Leave later-stage fields pending until verified.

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
- npu_access_mode: <direct | static-only>
- scripts: <local trial path> sha256=<...> deployed_path=<target copy when applicable>
- accuracy: <E0 runtime, EvalScope CLI/version, GPQA-Diamond directory/revision/SHA256, 198 samples>
- kb_refs: [id@rev, ...] (conditions matched: apply|reference)
- run_dir: <absolute coordinator path to $RUN>
- remote_run: <container-local work_root>/<run_id>
- host_mounts: <only user-authorized mounts, e.g. weights ro>
```

## `ENDSTATE.md`

PM records the agreed [measurement contract](gates.md#tuning-checks-s3s5) and [G2 settings](gates.md#g2-gpqa-diamond-accuracy) in S1. Fill in actual workload digests and serving settings before each comparison.

```markdown
# Locked end-state contract
- workload: <agreed P and D workload, concurrency policy and frozen input digests>
- slo: <strict phase-specific latency targets and throughput objectives from the measurement contract>
- topology_candidate: tp=<...> dp=<...> ep=<...> pp=<...> quant=<...>
- concurrency: <initial, fixed or sweep, requests per comparison group>
- g2: <E0 EvalScope version and dataset digest, locked G2 settings and threshold>
- generation: <served ID, template, locked generation settings, budget check and smoke evidence>
```

## `BOTTLENECKS.md`

PM starts this at [S3.5](performance-tuning.md#s35-baseline-diagnosis). Keep P and D evidence separate.

```markdown
# Profiling evidence for <baseline or feature> in <P or D>
- Prediction before change: <control cost and source, expected trace change, phase metric and expected gain or testable direction, guardrails>
- Candidate ranking: <priority by exposed cost, risk and implementation effort>
- Comparison: <control and candidate revisions, coupled changes, workload, actual shapes, unprofiled results and gap to prediction>
- Capture: <per-arm phase, profiler mode and settings, local evidence index, coverage gaps, stop and parse status across recipients>
- Traces: <SGLang capture command, Ascend analysis tool and report paths, rank, stream, time range, active calls and fallback counts; evidence for any tooling exception>
- Critical path: <caller and dependency, time saved and added per unit of work excluding overlap>
- Diagnosis: <hypothesis, single change, predicted vs observed effect, confirmed cause or falsified explanation>
- Repair: <code or launch-script diff and digest, affected gates, repeat trace and unprofiled results, or evidence of a workload limit>
- Decision: <met, limited, open or blocked; measured gain, retained config and rollback; owner and next experiment if unfinished>
```

## trial `meta.json`

Write `$LOCAL_TRIAL/meta.json` on the coordinator before starting. Use local paths relative to that trial for `script_path` and `outputs`. Set `remote_trial` only for jobs staged on the target. Keep the exit code null until the producer exits. Record only outputs that exist.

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
