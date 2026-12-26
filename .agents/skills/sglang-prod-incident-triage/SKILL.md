---
name: sglang-prod-incident-triage
description: Replay-first incident triage for serving regressions, stalls, crashes, bad outputs, PD/EP/HiCache.
---

# SGLang Serving Debug

Turn a live serving problem into a replayable debug path before diving into
low-level tooling. Follow one loop: collect a baseline bundle -> save the
failing request or crash dump -> replay on a clean target -> switch to a
focused tool only after the boundary is clear. Do not start with profiling.

Delegate to focused skills instead of re-implementing them:
- `debug-cuda-crash`: replay + coredump points to a CUDA crash path
- `debug-distributed-hang`: collective or TP/PP/DP/EP rank-divergence hang
- `llm-torch-profiler-analysis`: issue already narrowed to compute-side kernels

## When To Use It

- `/health` or `/health_generate` is unhealthy
- latency or throughput regressed under serving load, or queue size grows while health looks green
- one request class times out/hangs, or the server crashes only after some requests
- outputs changed after a deploy, topology change, or weight switch
- one older commit is known-good and a newer commit is known-bad

## Workflow

### 1. Collect a baseline bundle

If a live server is reachable, collect and summarize a read-only bundle first
(pass `--token "$SGLANG_BEARER_TOKEN"` if the server is protected):

```bash
python3 scripts/incident_artifact_tool.py collect-bundle \
  --base-url http://127.0.0.1:30000 \
  --outdir /tmp/incident_bundle

python3 scripts/incident_artifact_tool.py summarize-bundle \
  /tmp/incident_bundle
```

The bundle captures `/health`, `/health_generate`, `/model_info`,
`/server_info`, `/v1/loads` (`include=all` and `core,queues,disagg,spec`),
`/metrics`, and `/hicache/storage-backend` (best-effort) to read health vs.
active health, topology/flags, queue/token pressure, and Prometheus TTFT/E2E/
queue heuristics. If captured while idle, recollect under traffic or move to
dump + replay. If no live server is reachable, start from the best existing
artifact (crash dump, request dump, logs, CUDA coredump, OTel trace, or torch
profile).

### 2. Save the failing request

Read [references/decision-tree.md](references/decision-tree.md) if the problem
class (down/unhealthy, latency/throughput regression, wrong output, intermittent
timeout/hang) is still unclear. Preserve the trigger payload before switching
to low-level tools:
- crash path: `--crash-dump-folder`
- non-crash path: request dump (`sglang.srt.managers.configure_logging`) or the
  exact trigger request

### 3. Replay on a clean target

Read [references/endpoints-and-signals.md](references/endpoints-and-signals.md)
for bundle/endpoint interpretation and
[references/replay-trace-profile.md](references/replay-trace-profile.md) for
exact dump, replay, coredump, trace, and bisect commands.

Standard order:
1. collect baseline bundle
2. capture request dump or crash dump (summarize crash dumps first via
   `scripts/incident_artifact_tool.py summarize-dump`)
3. restart a clean debug target with `sglang serve` if needed
4. replay the same traffic (`scripts/playground/replay_request_dump.py`, or
   `scripts/replay_trusted_request_dump.py` if `safe_pickle_load` blocks a
   trusted local dump)
5. collect replay-time logs and dumps

### 4. Go deeper only after replay

Choose the next lane based on what replay shows (full command blocks live in
[references/replay-trace-profile.md](references/replay-trace-profile.md);
worked examples live in [references/case-studies.md](references/case-studies.md)):

- **CUDA crash**: restart the same build with `SGLANG_CUDA_COREDUMP=1`,
  `SGLANG_CUDA_COREDUMP_DIR=/tmp/sglang_cuda_coredumps`, and `sglang serve ...
  --crash-dump-folder ...`, replay, inspect the coredump in `cuda-gdb`, then
  hand off to `debug-cuda-crash`.
- **OTel trace**: when request-stage timing, router vs. worker attribution, or
  PD prefill/decode transfer is unclear (launch `sglang serve --enable-trace
  --otlp-traces-endpoint ...`; adjust live via `/set_trace_level?level=1|2|3`).
- **Torch profile**: only when replay reproduces the problem, metrics/loads do
  not explain it, and ownership is compute-side; switch to
  `llm-torch-profiler-analysis`.
- **Distributed hang**: save the trigger request, replay on a clean target,
  collect replay-time bundle and stacks, then switch to
  `debug-distributed-hang`.
- **Commit regression**: build a deterministic (prefer replay-backed) harness
  returning `0` on good and non-zero on bad, isolate the commit with
  `git bisect start <bad> <good>` + `git bisect run <harness>`, then resume
  here.

### 5. Switch tools when the boundary is clear

Once the fault class is established, hand off without repeating collection:
- `llm-torch-profiler-analysis` for kernel and overlap attribution
- `debug-distributed-hang` for collective or rank-divergence hangs
- `debug-cuda-crash` for CUDA crash reproduction and kernel API logging

Do not switch tools before collecting the first bundle unless decisive logs or
dumps already exist.

## References & Scripts

- [references/decision-tree.md](references/decision-tree.md): problem classes, tool switch points, return shape
- [references/endpoints-and-signals.md](references/endpoints-and-signals.md): endpoint behavior, auth notes, field reading
- [references/replay-trace-profile.md](references/replay-trace-profile.md): request/crash dump, replay, CUDA coredump, OTel trace, profiler gate, bisect commands
- [references/case-studies.md](references/case-studies.md): replay-first CUDA crash, TTFT spike, and distributed-hang examples
- [scripts/incident_artifact_tool.py](scripts/incident_artifact_tool.py): collect/summarize live bundle and summarize trusted dumps
- [scripts/replay_trusted_request_dump.py](scripts/replay_trusted_request_dump.py): replay trusted dumps blocked by `safe_pickle_load`

## Output Contract

Return: problem class, what was checked (include live bundle path if
collected), strongest signal so far, current best guess, what was ruled out,
why replay/trace/profiling was chosen (if bundle + dump were insufficient),
next step, and production risk.
