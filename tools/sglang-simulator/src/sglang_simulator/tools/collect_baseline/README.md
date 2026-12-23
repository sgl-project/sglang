# Collect a baseline

Install the simulator package in an environment with the matching SGLang version
and its serving dependencies. From a source checkout, use
`pip install ./tools/sglang-simulator`; a wheel installation provides the same
command, which can run from any directory:

```bash
export SGLANG_ADMIN_API_KEY=<key>
sglang-simulator-collect \
  --collection-output-dir /tmp/baseline-001 \
  --model-path /path/to/model \
  --collection-timing cuda-event --host 127.0.0.1 --port 30000
```

Other flags are standard SGLang server arguments. The output directory must be
new or empty. After warmup, collect a request with:

```bash
curl -f -X POST http://127.0.0.1:30000/start_profile -H 'Content-Type: application/json' \
  -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}" -d '{}'
curl -f http://127.0.0.1:30000/generate -H 'Content-Type: application/json' \
  -d '{"text":"Hello","sampling_params":{"max_new_tokens":16,"ignore_eos":true}}'
curl -f -X POST http://127.0.0.1:30000/stop_profile -H 'Content-Type: application/json' \
  -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}" -d '{}'
```

Replace the generate call with your benchmark; wait for all requests before stop.
These endpoints control collection instead of the PyTorch profiler. Hooks reuse
the simulator infrastructure without patching SGLang source. Records stay in
memory until `stop_profile`; use a fresh output directory/server for each run.

Each scheduler writes three JSONL files (`TP0` shown):

| File | Contents |
| --- | --- |
| `TP0.request.jsonl` | Request ID, Unix arrival time in milliseconds, input/output lengths, disjoint device/host/disk cache-hit lengths. |
| `TP0.raw_request.jsonl` | Arrival/queue times in seconds, completion flag, token IDs, output length and token emission latencies in seconds. |
| `TP0.schedule_batch.jsonl` | Forward mode, per-request extend/past-KV lengths, `timing_source` and `iter_latency` in seconds. |

DP/PP/EP ranks are appended when their parallel size exceeds one. For attention
DP, the representative TP worker in each attention replica also carries an
`-ADP<rank>` suffix (for example `TP2-ADP1-EP2`). Cache counts
come from SGLang's first scheduled chunk. The first token latency starts at server
arrival; subsequent entries measure time between output-producing steps.
`client_created_time` in sampling `custom_params`, when supplied in Unix seconds,
is preferred as the normalized arrival timestamp.

The default `--collection-timing cuda-event` supports CUDA text generation
with PP=1 and overlap scheduling. Two timing events bracket the outer worker's
`forward_batch_generation` on the current forward stream. This includes speculative
work on that stream, stream waits and launch gaps inside the call. It excludes
scheduler preparation, result copying after the worker returns, and independent
work on other streams. Each step keeps its own event pair. After native result
processing, the collector queries completed events in order without an extra
device synchronization. A stop with events still pending can be retried after drain.

The `cuda_event_worker_forward` duration comes directly from the event pair.
Start and end timestamps are approximate, anchored to `perf_counter` at the
first event submission. Decode lengths are sampled after FutureMap resolution.
When lengths reside only on the device, a nonblocking copy to pinned memory
precedes the start event. Metadata capture and event recording still have a cost.
Use `--collection-skip-token-ids` to keep lengths and timings while leaving
the raw token ID arrays empty.

For legacy measurements, PP, or other devices, pass
`--collection-timing synchronized --disable-overlap-schedule`.
This records `synchronized_run_batch` using host time with device barriers
around `Scheduler.run_batch`. Keep the two timing sources in separate datasets.

For [independent calibration](../train_ml_time_predictor/README.md#independent-prefill-and-decode-calibration),
keep each role and run in a separate directory. Decode request entries include
the native `decode_batch_idx` and any nonzero `retraction_count`. These fields
identify uninterrupted verification steps even with overlapped scheduling.

Attention-DP schedule records include the native forward `step_id`, `attn_dp_size`
and `attn_dp_rank`, including idle batches. To model [CUDA Graph padding](../train_ml_time_predictor/README.md#cuda-graph-buckets),
read the relevant buckets from `/server_info` before stopping the GPU server.

Pipeline-parallel (`--pp-size > 1`)
schedule records include `pp_rank` and `pp_size` and write one file per stage
(for example `TP0-PP0.schedule_batch.jsonl` and `TP0-PP1.schedule_batch.jsonl`).
All schedule records also include `prefill_count` (matching the simulator's
`ForwardBatch` prefill-row split for mixed and single-token EXTEND batches).
Features are captured before execution. Health probes are excluded from request traces and
steps containing any health probe are excluded from training data.

### Collecting for pipeline parallelism (`--pp-size > 1`)

Pass the target `--pp-size`, `--tp-size`, and `--ep-size` directly to
`sglang-simulator-collect` (and `--nnodes` / `--node-rank` / `--dist-init-addr`
for multi-node GPU runs, with `--collection-output-dir` pointing to an empty
directory on each node):

```bash
export SGLANG_ADMIN_API_KEY=<key>
sglang-simulator-collect \
  --collection-output-dir /tmp/baseline-pp2 \
  --model-path /path/to/model \
  --pp-size 2 --tp-size 4 --ep-size 4 --collection-timing synchronized \
  --disable-overlap-schedule --host 127.0.0.1 --port 30000
```

After `/start_profile` → benchmark → `/stop_profile`, each stage writes its own
`TP0-PP<rank>*.schedule_batch.jsonl`. When collecting across multiple nodes,
gather the stage JSONL files into one directory (or train each stage from its
node's output directory using `--pp-rank`).

Read files after a successful stop response. Export never overwrites existing
files and retains records on failure; remove any logged partial files before
retrying. Raw traces include token IDs: review them before sharing. Continue with
[the training guide](../train_ml_time_predictor/README.md).

For a minimal GPU smoke test with a small dummy model and four requests, run:

```bash
python3 -m pytest -q tools/sglang-simulator/test/test_baseline_collection_sglang.py
```

## Collect one PD role without a peer

Use a dedicated worker. The client warms it up, flushes the cache and controls
profiling for the whole server. Keep the target model, topology, graph buckets,
attention backend, KV dtype and speculation settings in the Bash array
`SERVING_ARGS`. Export the same admin key in both shells. Start one of the
following collectors, using a fresh directory for each run.

```bash
sglang-simulator-collect "${SERVING_ARGS[@]}" --collection-output-dir "$DATA" \
  --collection-timing cuda-event --collection-skip-token-ids \
  --disaggregation-mode decode --disaggregation-transfer-backend fake \
  --disable-radix-cache

sglang-simulator-collect "${SERVING_ARGS[@]}" --collection-output-dir "$DATA" \
  --collection-timing cuda-event --collection-skip-token-ids \
  --disaggregation-mode prefill --disaggregation-transfer-backend mooncake \
  --collection-fake-prefill-cache --enable-cache-report
```

SGLang 1.0 needs a bootstrap service on Prefill. Mooncake provides the service
and each request selects the fake sender via `FAKE_BOOTSTRAP_HOST`. The opt-in
collector hook allows locally computed text KV to enter the Prefill radix
cache. Leave it off for cold-only measurements. Never enable insertion on
Decode with fake KV.

Run the client in the matching SGLang environment. Set `CONTEXT` to a safe
total sequence limit and `VOCAB` to the size of a valid contiguous input ID
range starting at zero. Use a different output path from the collector.

```bash
python -m sglang_simulator.tools.collect_baseline.fake_pd \
  --url "$URL" --context "$CONTEXT" --vocab-size "$VOCAB" \
  --out "$PLAN_DIR" --collector-dir "$DATA" \
  --max-batch 32 --rounds 48 --outputs 128 512 1024
```

* Use `--plan-only` to query limits and save a plan without sending requests.
  Replay it with `--plan /path/to/plan.jsonl` and the same vocabulary.
  Each JSONL line is a concurrent wave. Waves drain before the next starts.
  `length` includes any primed prefix. `delay_ms` is relative to the wave
  start. The seed controls prompt IDs. A Decode example follows.

  ```json
  [{"rank":0,"length":8192,"output":512,"seed":3},{"rank":1,"length":1024,"output":256,"delay_ms":25}]
  ```

* For Decode, collect both mixed waves and a separate `--steady` sweep.
  The latter varies local batch at high KV occupancy with equal output budgets.
  Set `--capacity` to lower the per-rank token budget for constrained pools.
  Reduce the batch or output range for small contexts. Check observed rank
  counts, peak rank KV sums and graph buckets after scheduling. A planned wave
  does not guarantee a synchronized batch. Keep all steps of a wave in the
  same train or test partition. Use different seeds for independent runs.
* For Prefill, use `output: 1` and optionally a page-aligned `prefix` shorter
  than the input. Priming requests also appear in the profile. Join
  `requests.jsonl` response IDs against collector request records and check
  `device_cache_hit_length` for the measured requests. Eviction can change it.
* Archive `profile.json`, the plan, response ledger, launch arguments and
  speculation environment with all rank traces. Train on measured forward
  latency, taking the maximum across synchronized ranks. Fake handoff lacks
  the real prompt KV values and transport costs. Do not derive a production
  acceptance histogram, TTFT or TPOT from this client.

### Verify the scheduled workload

Pass `--collector-dir "$DATA"` to `fake_pd` when the client can read the
worker's collection output. Use the client-visible path to the directory
containing the rank files. Keep it separate from `--out`. The directory may
be created by the worker when profiling stops. Omit the option to run without
checking collector files. `--plan-only` never profiles or audits.

The client checks prompt and completion lengths on each response. A speculative
forward may compute extra tokens, so the completion length is the one visible
to the client. Use `--temperature` to change the default greedy sampling.

After a successful `stop_profile`, the optional audit joins measured response
IDs in `requests.jsonl` to `*.request.jsonl` records. It reads ADP-tagged
representatives or TP0 without attention DP. It checks wave order, request
coverage, rank, input length and any requested device prefix length, including
an explicit zero. Priming requests are separate from measured responses.

Inspect `audit` in `$PLAN_DIR/profile.json` before training. A successful
audit includes `passed: true`, the measured request count and the number
of primed requests when nonzero. Missing or duplicate requests, malformed
records and mismatches produce a nonzero exit and `passed: false` with
counters or an error message. The plan and response ledger remain available
for diagnosis. An absent audit field means no audit completed. For example,
a response length mismatch stops the workload before the audit runs.

A successful collection with one primed request and one cold request writes
the following section in `profile.json`.

```json
{"audit": {"passed": true, "requests": 2, "primed": 1}}
```

Check `wrong_rank`, `wrong_input`, `wrong_prefix` and `missing_or_duplicate`
when present. For example, a positive `wrong_prefix` count can indicate
eviction between priming and scheduling. A missing directory, malformed
export or duplicate collector ID produces an `error` message. Calibration
reads step files independently and does not require an audit report.
