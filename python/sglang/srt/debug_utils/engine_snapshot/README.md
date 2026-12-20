# Engine snapshot and replay

Debug one text generation forward on the same GPU with the same SGLang checkout,
weights and environment. The recorder supports a standard NHD MHA/GQA KV pool,
radix prefix hits, and ordinary scheduler overlap. Each step is independent.
Synchronous recording changes timing and can hide races.

## Record

```bash
sglang serve --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --enable-engine-snapshot --engine-snapshot-dir /tmp/sglang-debug \
    --engine-snapshot-steps 4
```

Send your workload. The scheduler logs a private `run-*` directory. Each run
keeps its own last four steps by default. Before forward, the worker commits
the input batch, sampling state, original slot mappings and unique prefix KV.
At dispatch the runner writes the actual eager or graph path and shape key.
After sampling the worker publishes the pre-sampling logits and output IDs.
An interrupted step can therefore have no dispatch record or reference.

`--engine-snapshot-steps` limits the number of retained steps. Independently,
`--engine-snapshot-kv-interval` (default 10) limits how many consecutive
decode steps share a full KV checkpoint. Every step records its own inputs.
Each later step stores the entire KV tail since the checkpoint and a hard
link to the checkpoint's state file as `base.safetensors`. For example, if
only steps 106–109 remain, all four can still read the KV saved at step 100.
Replaying step 109 does not run steps 100–108.

Reuse assumes that existing prefix slots are immutable. Prefill, a change
in requests or slot mappings, or a break in one-token appends starts a new
checkpoint. Set the interval to 1 to investigate unexpected writes to old
KV slots or to record on a filesystem without hard links.

Keep the directory private. It contains token IDs, request IDs, KV, logits and
model settings. SGLang's known credential fields are omitted. Review any
custom options for secrets. Only replay your own trusted snapshots because
the saved configuration controls model loading. Recording can require
substantial host memory, disk space and synchronization time.

## Replay

Stop the server to release GPU memory. Set `RUN` to the directory from the log.
Use the numeric suffix of a `step-*` directory for `--step`.

```bash
RUN=/tmp/sglang-debug/run-REPLACE_ME
MODULE=sglang.srt.debug_utils.engine_snapshot.replay
python -m "$MODULE" --snapshot-dir "$RUN" --repeat 2 --report results.json
python -m "$MODULE" --snapshot-dir "$RUN" --step 42 --force-eager --dump-layers 0 1
cuda-gdb --args python -m "$MODULE" --snapshot-dir "$RUN" --step 42
```

Replay initializes the native scheduler once without running its event loop.
It resolves the recorded input arguments, checks the resolved settings and
restores the batch and KV before each execution. The default requires the
recorded dispatch path and bucket when available. A mismatch exits with an
error. A step with no server output reports `NO_REFERENCE`. Logits use
`--atol` and `--rtol` (both default to `1e-5`). Greedy and seeded tokens
must also match exactly.

Replay on the recorded path first, including under cuda-gdb. CUDA graph
replay bypasses Python forward hooks, so `--dump-layers` requires
`--force-eager`. This skips prefill and decode graph capture at startup.
Eager replay still compares against the original server outputs, so a
mismatch can reflect numerical differences between execution paths.

This first version excludes speculative decoding, distributed execution,
hybrid pools, two-batch overlap and stateful sampling. Unsupported batches
such as logprob requests are skipped with a warning. Recording a step does
not save the scheduler queue or the original stream timing.

## Tests

From the repository root with SGLang installed from this checkout, run

```bash
python test/registered/unit/debug_utils/test_engine_snapshot.py
python test/manual/debug_utils/test_engine_snapshot_gpu.py
```

The second command needs one CUDA GPU. It starts and stops a server for each
case and replays each retained step twice. Set `SGLANG_SNAPSHOT_TEST_MODEL`
to use a local standard MHA/GQA checkpoint.

### Worker recovery and recording overhead

On one idle CUDA GPU, run both checks or select `--case recovery` or
`--case overhead`. The same model override applies.

```bash
python test/manual/debug_utils/run_engine_snapshot_checks.py --report checks.json
```

- **Recovery** sends SIGKILL to the test scheduler after it writes the second
  decode graph's route and before the graph runs. Watchdog errors are expected.
  The script replays only the interrupted step twice, checks the graph bucket
  and expects `NO_REFERENCE`. This exercises worker death before kernel launch.
- **Overhead** runs `server_traffic` with recording off and then on. Each run
  warms up four requests, flushes the cache and measures the same 32 seeded
  prompts at concurrency 4 (128 input and 32 output tokens each). The report
  includes output tokens/s, mean TTFT, TPOT and end-to-end latency in ms.
  `mean_step_bytes` covers the last four steps. `retained_bytes` includes
  those steps and `engine.json`. Neither measures cumulative disk writes.

Set `TMPDIR` to choose the filesystem for the temporary snapshots. The
script removes them on exit and keeps the requested JSON report.
