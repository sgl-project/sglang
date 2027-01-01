# SGLang native profiling and Ascend trace verification

Choose the capture method for the deployed server, authentication and workload. Use official Ascend tools to analyze the trace. Keep profiling separate from uninstrumented timing.

## Native profiling

The service owner uses **one** native entry point per window. On every target check the imported server path and revision, effective profiler mode, port, locks and available space. Provide `SGLANG_ADMIN_API_KEY` securely to the server before launch and to the authorized client. Never print it or include it in argv, logs or evidence.

Use a fresh `$REMOTE_TRIAL/profiles/P` or `$REMOTE_TRIAL/profiles/D` visible to the server. Run the matching AISBench case in a separate traffic shell. Neither profiler generates requests. Match the workload and concurrency of that phase’s current control. Exclude all diagnostic traffic from formal timing.

- **P** — Finish compilation and warmup first. Trigger just before a short burst or during representative chunks. Check new vs cached tokens against the unprofiled run. Replaying frozen prompts can raise reuse.
- **D** — Keep native prefix warmup. Trigger during sustained decode in the next pass, before drain. Confirm active rows and reuse with counters or repeated `Decode batch` logs. A fixed delay or stage filter alone can catch warmup.

Check the deployed server's effective `SGLANG_PROFILE_V2` before selecting a request. Allow subsequent eligible batches on **every** recipient. If the window could run out of traffic, prefer supported manual capture or a verified alternative.

### Fixed forward steps in the serving environment

For the default profiler, use a trial copy of `$SKILL/assets/profile/profile.sh` when the client and server share the SGLang environment and output path. Check the deployed `python3 -m sglang.profiler --help` and loopback URL. This CLI first fetches `/server_info` without a header. If a regular API key protects it, even with an admin key set, use [HTTP](#direct-http-control) for profiling and authenticate the information request separately. Keep authentication enabled. Use HTTP for V2 to select one stage.

Keep the script under `$LOCAL_TRIAL/scripts/<full-model-name>/profile/` and stage the verified copy. From the staged model directory in the container, set `PHASE=P` or `PHASE=D` and run at the trigger.

```bash
case ${PHASE:-} in P|D) ;; *) exit 2 ;; esac
export SGLANG_TORCH_PROFILER_DIR="${REMOTE_TRIAL:?}/profiles/$PHASE"
bash profile/profile.sh
```

The script runs `exec python3 -m sglang.profiler` with `--num-steps 5`. The CLI prints a timestamped directory and a waiting message before POST. Confirm actual start and stop in server logs. The CLI exit alone cannot establish completion. Skip `/stop_profile` and [verify](#verify-and-analyze).

### Direct HTTP control

In a dedicated Bash shell, set the verified loopback or tunnel `PORT`, absolute server-side `REMOTE_TRIAL`, `PHASE=P` or `D` and one row below. For coordinator-side HTTP requests use `evidence.local.python` as `E0_PYTHON`; leave it unset on the target to use `python3`. The client cannot switch the server implementation. Ascend maps `GPU` to NPU.

| Server | Example selection | Start and stop |
| --- | --- | --- |
| Default | `IMPL=default MODE=auto STEPS=5` | Start immediately. Count all forward batches. `PHASE` only labels the directory. |
| Default | `IMPL=default MODE=manual` | Start immediately. Stop explicitly after the event. |
| V2 | `IMPL=v2 MODE=auto STEPS=5` | Arm only the selected stage. No manual start or stop. |

Prepare the body before traffic. `output_dir` overrides the server default. On the default implementation `profile_by_stage` can arm both stages even if `profile_stages` names only one. Leave both fields out.

```bash
set +x
set -eo pipefail
umask 077
: "${SGLANG_ADMIN_API_KEY:?}" "${PORT:?}" "${REMOTE_TRIAL:?}"
[[ $REMOTE_TRIAL = /* && $PORT =~ ^[0-9]+$ && ${PHASE:-} =~ ^(P|D)$ ]] || exit 2
url="http://127.0.0.1:$PORT"
out="$REMOTE_TRIAL/profiles/$PHASE"
body=$(MSYS2_ARG_CONV_EXCL='*' "${E0_PYTHON:-python3}" -I - "$out" "${IMPL:?}/${MODE:?}" "$PHASE" "${STEPS:-5}" <<'PY'
import json, sys
out, mode, phase, steps = sys.argv[1:]
req = dict(output_dir=out, activities=["CPU", "GPU"],
           record_shapes=True, with_stack=False, merge_profiles=False)
if mode not in ("default/manual", "default/auto", "v2/auto"):
    sys.exit("Check IMPL and MODE. V2 requires auto.")
if mode != "default/manual":
    if not steps.isdecimal() or int(steps) < 1:
        sys.exit("STEPS must be a positive integer")
    req["num_steps"] = int(steps)
if mode == "v2/auto":
    req.update(profile_by_stage=True, profile_stages=["prefill" if phase == "P" else "decode"])
print(json.dumps(req))
PY
)
```

At the trigger, start once. Check the response and server logs.

```bash
printf 'Authorization: Bearer %s\n' "$SGLANG_ADMIN_API_KEY" |
    curl -qfsS --noproxy '*' -H @- -H 'Content-Type: application/json' \
        --data "$body" "$url/start_profile"
```

**Manual only.** End a confirmed capture you started in the same shell at the window boundary, even if traffic failed.

```bash
if [[ $IMPL == default && $MODE == manual ]]; then
    printf 'Authorization: Bearer %s\n' "$SGLANG_ADMIN_API_KEY" |
        curl -qfsS --noproxy '*' -H @- -X POST "$url/stop_profile"
fi
```

Check the deployed stop predicate before a short run. With `num_steps=5` and continuous target batches, the default counter here stops **before batch 6**. V2's `_StageBasedTrigger` starts at zero and tests `> target_count` before each subsequent forward, so it stops **before batch 7**. A stage change can end V2 early. IDLE advances neither its counters nor closure. Check the mapping for mixed or speculative batches. Count complete forwards in the trace.

If traffic ends early, check every recipient for a pending trigger or active capture. Keep diagnostics separate. If safe, supply enough matching diagnostic traffic to finish an automatic window. Never send `/stop_profile` to V2. If closure cannot be verified, preserve the attempt and reconcile ownership. Drain and restart only the owned service when authorized, or report the blocker. Recheck health, effective configuration, warmup and cache state before reuse.

### Verify and analyze

1. **Reconcile capture.** An HTTP 200 or one exported rank cannot confirm global cleanup. Check start, stop and export status for every worker that received the request, including idle replicas. If the reply is lost or the window is uncertain, check the original process, capture state and export directory before retrying. Do not trigger twice. Keep formal timing on hold until no capture is armed or active, interfering export and analysis have cleared, and service health and reference conditions are restored.
2. **Find the output.** Follow server logs on each worker host or container. Inspect individual `*_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json` files. Merges may be incomplete. For background parsing check `sglang_analysis.json` for `state=succeeded` and inspect `sglang_analysis.log` on failure. Native parsing needs no such files. Reparse only a copy.
3. **Validate coverage.** Match PID, device, rank, stream and interval to the launch. Correlate complete target steps with NPU events. Check the slow rank and relevant peers. Compare batch shapes, sequence lengths, reuse and effective work per rank with unprofiled evidence. Exclude warmup, drain and partial steps. Limit claims to supported coverage. Keep gaps open and retry only affected windows in fresh trials.
4. **Return evidence.** Analyze large exports on the target with compatible official tools such as msprof-analyze. Use MindStudio Insight for `trace_view.json` and inspect available `kernel_details.csv`, `operator_details.csv` and `step_trace_time.csv`. Save the sanitized command, exits, logs, coverage, conclusions, supporting numbers and raw file index (container ID, absolute paths, sizes and digests) under `$LOCAL_TRIAL/profiles/`. Use `llm-torch-profiler-analysis` only as a reference after checking format support. Its CUDA examples and accuracy checks do not define this workflow.

If replay is uncertain, verify it as described below. Otherwise return findings and coverage gaps to the owner.

If blocked, record the sanitized command, version, error or missing evidence. Fix authentication, configuration and export issues first. If native capture is unsupported, use the installed Ascend `msprof` workflow for the owned job. Do not inject scheduler hooks or build custom collectors, load generators or database analyzers. If official tools cannot answer a specific question, report the gap and obtain explicit user approval before minimal supplemental instrumentation. Continue independent work.

### Verify served replay

1. Check the deployed parser first. For integer lists use separate arguments (e.g. `--cuda-graph-bs-decode 4 8`), choosing sizes from actual batches. Compare `/server_info`, **captured** buckets and served batch logs by phase. Alignment can filter requested sizes. Separate deliberate eager prefill from decode fallback. Startup logs alone cannot prove replay.
2. Reuse G3 evidence. For missing coverage use supported replay logs on a diagnostic copy. Match actual per-rank rows to padded bucket, idle participation and fallback. Correlate with official NPU events for performance attribution. Breakable graphs can include eager work between segments.
3. Trace ambiguous dispatch through `ModelRunner._forward_raw` and `NPUCudaGraphBackend.replay` where applicable. Test only the unresolved transition. Remove debug logging before formal timing. Reuse prior checks only where the served path still matches.
