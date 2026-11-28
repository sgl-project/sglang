## Run synthetic multi-turn benchmark

```
# SGLang server with radix cache disabled
python -m sglang.launch_server --model-path Qwen/Qwen2.5-14B-Instruct --port 30000 --disable-radix-cache

# SGLang server with radix cache on and first-come-first-serve policy
python -m sglang.launch_server --model-path Qwen/Qwen2.5-14B-Instruct --port 30000 --schedule-policy fcfs

# The default SGLang server with radix cache on and long-prefix-match policy
python -m sglang.launch_server --model-path Qwen/Qwen2.5-14B-Instruct --port 30000

# SGLang server with hierarchical radix cache enabled
python -m sglang.launch_server --model-path Qwen/Qwen2.5-14B-Instruct --port 30000 --enable-hierarchical-cache

```

```
python bench_multiturn.py --model-path Qwen/Qwen2.5-14B-Instruct
```

Note: The performance gain of hierarchical caching depends on the ratio of reusable tokens to GPU memory capacity. The more tokens to be reused, the larger the model, and the more constrained the GPU memory size, the greater the benefit one can expect from hierarchical caching.


# Benchmark with more datasets
## Download Dataset
```bash
./download.sh {sharegpt|ultragpt|loogle|nextqa|all}
```
This script will automatically download the required dataset to the current working directory

## Multiturn Benchmark
### Supported Datasets
- sharegpt
- ultrachat
- loogle
### Example Usage:
```bash
python3 bench_serving.py --model mistralai/Mistral-7B-Instruct-v0.3 --backend sglang \
--dataset-path longdep_qa.json --dataset-name loogle --request-rate 10 --num-prompts 10  \
--port 8001 --enable-multiturn --disable-shuffle
```
This uses `mistralai/Mistral-7B-Instruct-v0.3` model with `sglang` as backend. The dataset
is `longdep_qa.json`. We send `10 conversations` with `10 req/s` to port 8001. We enable
multiturn chat without shuffling the order of conversations (i.e. following the original
order in the dataset file).

### Note:
The requests of multiple conversations are sent in a round robin fashion.
For example, if we have 3 conversations A, B, C whose rounds are `[2, 3, 4]` correspondingly,
multiturn chat will send the requests to the backend in the following order: `[A1, B1, C1, A2, B2, C2, B3, C3, C4]`
This has implications on the cache reuse patterns: the cache reuse distance is the largest
under this request pattern (which means a prefix-aware local scheduler in the backend can
yield the most benefit compared to a FIFO scheduler)

## Shared Prefix Benchmark
### Supported Datasets
- loogle
### Example Usage:
```bash
python3 bench_serving.py --model mistralai/Mistral-7B-Instruct-v0.3 --backend sglang \
--dataset-path longdep_qa.json --dataset-name loogle --request-rate 10 --num-prompts 10  \
--port 8001 --enable-shared-prefix --disable-shuffle
```
### Note:
Shared Prefix benchmark sends the questions for the same prompt together. For example,
if we have 3 shared prefix A, B, C, which have [2, 3, 4] questions correspondingly,
the shared prefix benchmark will send the requests to the
backend in the following order: `[A+Q1, A+Q2, B+Q1, B+Q2, B+Q3, C+Q1, C+Q2, C+Q3]`.


## Multi Modality Benchmark (WIP)
### Supported Datasets:
- nextqa
### Example Usage:
```bash
Server:
python3 -m sglang.launch_server --model-path lmms-lab/LLaVA-NeXT-Video-7B  --tp 2 --dp 1 --port 8001 \
--host 0.0.0.0 --mem-fraction-static 0.9 --tokenizer-path llava-hf/llava-1.5-7b-hf \
--json-model-override-args "{\"architectures\": [\"LlavaVidForCausalLM\"], \"model_type\":\"llava\", \"mm_spatial_pool_stride\":2}"

Client:
python3 bench_serving.py --model lmms-lab/LLaVA-NeXT-Video-7B --backend sglang  --dataset-path \
NExTVideo  --dataset-name nextqa --request-rate 10 --num-prompts 1 --disable-shuffle --port 8001 \ --enable-multiturn --max-frames 16 --tokenizer llava-hf/llava-1.5-7b-hf --fixed-output-len 2048
```
Note: for the server args, `tokenizer-path`, overriding architecture are necessary.

## Supported Backend
- sglang (oai)
- vllm (oai)
- lmdeploy (oai)

## Durable-session DSV4.1 comparison

`bench_durable_session.py` launches each configuration independently with the
same DSV4.1 model, seed, TP/EP size, two client requests per burst, File HiCache
settings, and speculative decoding disabled. The default GPU pool limit is
8,192 tokens. Prepare an isolated checkout or export of the fixed baseline
with its `python/sglang` and `rust` sources before running the comparison.
Use a fresh, short output path because the ledger listens on a Unix socket
under that path.

```bash
base=$(mktemp -d /tmp/sgl-base.XXXXXX)
git archive "$BASE_REVISION" python/sglang rust | tar -x -C "$base"
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
  python benchmark/hicache/bench_durable_session.py \
    --base-python "$base/python" --output /tmp/sgl-durable-run1 \
    --model "$MODEL_PATH" --identity "$MODEL_IDENTITY" \
    --writer-gpus 0,1 --reader-gpus 2,3 --prompt 1024 --samples 24
```

The baseline and disabled-feature control send full history to `/generate`.
The two durable configurations send only the suffix. Each configuration gets
identical tokens and generation limits. The cross-worker case removes mutable
File manifests while preserving immutable objects. The cold case removes its
objects, and the checkpoint-miss case corrupts private state. The script
checks exact output and durable history, and confirms the reader cache flush
with idle KV accounting enabled by default.

Use `--modes base` for baseline-only repeats. `--short` and `--long` set
same-worker gaps in seconds measured after the later seed acknowledgement in
a pair. `summary.json` reports the observed gap, first streamed token, first
scheduled forward, replayed tokens, TPOT, active-burst output throughput, and
the commit RPC distribution. Raw per-request results and scheduler logs are
under each configuration directory. In P/D mode, the response's cache count
includes Prefill reuse and any additional Decode reuse. The reported
`replay_tokens` subtracts that combined count from the prompt length. When
the workers have separate cache contents, sum `#new-token` from the Prefill
worker's batch log over the requests of interest to measure Prefill compute.
`--dummy` selects synthetic weights for
smoke tests. Use real weights and the deployment's local File filesystem for
acceptance measurements. Each worker's GPU list determines the TP/EP size.
The writer and reader phases run sequentially and can reuse the same devices.
For large checkpoints, use `--startup-timeout` for weight loading and startup
warmup in seconds,
`--checkpoint-timeout` for the publication wait, and `--checkpoint-max-bytes`
for the aggregate ledger checkpoint budget. `--context-length`,
`--max-total-tokens`, `--chunked-prefill-size`, and `--mem-fraction-static`
set the same limits on all runs.

For the same-host native Mooncake P/D matrix, add `--prefill-gpus` with the
same number of devices as each Decode group. Prefill and its Decode peer
need disjoint devices. `--writer-gpus` and `--reader-gpus` select the initial
and post-restart Decode devices. Both workers restart between these phases.
File HiCache runs on Prefill. Add `--decode-l3` to use the same File settings
and namespace on Decode. The baseline and disabled-feature control
submit the same full prompt to both workers in a native bootstrap room. The
durable modes submit a suffix to Decode, which coordinates Prefill over the
durable endpoint. The benchmark checks cache flushes on both roles and saves
their logs. `ready_ms` reports time to the first scheduled forward on Decode
in P/D mode. `DURABLE_BENCH_PORT` sets the Decode HTTP port. Prefill HTTP and
bootstrap use the next two ports by default and can be set with
`--prefill-port` and `--bootstrap-port`.

For example, the following configuration uses four H20s per role with
per-node host Engram placement. Run it on a host with sufficient free memory
for both workers and the requested context and pool sizes. Size the output
filesystem for the checkpoint budget and the separate native File HiCache.
Use the same placement in the baseline repeats and comparison.
The benchmark freezes garbage collection on every worker after its warmup
request finishes and before collecting timings.
For a comparison using `SGLANG_TOPK_V2_MODE=2`, use a fixed base that also
orders the FP32 Prefill selection by token position. The benchmark records the
top-k mode in the run configuration and native cache namespace.

Use `--decoder-swa-bounded-replay` to explicitly enable decoder SWA bounded
replay on every worker, or `--no-decoder-swa-bounded-replay` to retain every
Prefill row. Use the same setting for the baseline repeats and the comparison.
Explicit settings are recorded in the run configuration and native cache
namespace.

```bash
MC_FORCE_TCP=1 MOONCAKE_PROTOCOL=tcp \
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
  python benchmark/hicache/bench_durable_session.py \
    --base-python "$base/python" --output /local/sgl-durable-pd \
    --model "$MODEL_PATH" --identity "$MODEL_IDENTITY" \
    --prefill-gpus 0,1,2,3 --writer-gpus 4,5,6,7 --reader-gpus 4,5,6,7 --decode-l3 \
    --engram-config '{"placement":"cpu","replication":"per_node"}' \
    --prompt 16384 --samples 24 --context-length 32768 --max-total-tokens 36864 \
    --startup-timeout 3600 --request-timeout 300 --checkpoint-timeout 120 \
    --checkpoint-max-bytes 274877906944
```

To keep the ledger on a reliable local volume and use a separate volume for
native File L3, pass a fresh `--file-storage-root /path/to/cache-run`. The
benchmark keeps the ledger, private boundary state, and logs under `--output`.
Use the same File device for the baseline repeats and the comparison. The
audit checks the device identity while allowing separate run directories.

Add `--capacity-only` to the same command to check the local checkpoint and
GPU groups before starting either worker. It prints JSON with the raw GPU and
host checkpoint payload per replica and free device memory for Prefill and
both Decode phases. The estimate excludes MTP weights because this benchmark
disables speculative decoding and counts the Engram embedding tables as
host payload when placement is `cpu`. Allow additional memory for uneven
sharding, repacked weights, KV, HiCache, and runtime allocations. This check
reads the safetensors index and relevant shard headers and exits without
creating the output directory. Use GPU UUIDs to identify specific devices.

Save the fixed base revision and run `--modes base` at least twice with the
same configuration. Capture `--capacity-only` on the same host and freeze the
measured timing range before running the full matrix.

```bash
python benchmark/hicache/audit_durable_session.py \
  --revision base-revision.txt --capacity baseline-capacity.json \
  freeze /local/base-a /local/base-b > frozen-baseline.json
python benchmark/hicache/audit_durable_session.py \
  --revision base-revision.txt --capacity comparison-capacity.json \
  compare frozen-baseline.json /local/comparison > comparison-audit.json
```

The audit checks the model, GPU UUIDs, workload options, and exact input and
output token sequences across all modes. It reports fixed-base and disabled
measurements outside the range of the baseline repeats, along with the facts
and checkpoint summaries. Use the repeat timings to interpret variation on the
target host.

The matched-mode report compares Base with Disabled and Facts, and Facts with
Checkpoint. First-token and runnable time deltas use request groups with
identical resume inputs. TPOT, throughput, and the net active time after the
seed cost use groups whose full input and output tokens match. The report
includes the number of groups and requests supporting each measurement.

When both sources include a shared prerequisite patch, pass that file as
`--base-patch` to both audits. Its SHA-256 becomes part of the frozen baseline.

Add `--transfer-timings` for diagnostic runs. It reports successful native
bundle payload bytes, private state reads and writes, publisher D2H wait,
rank-local pinned snapshot peak, and time from H2D submission to event
observation. These timings include host-side overhead, and the instrumentation
adds logging. `--drain-after-run` uses a one-second collection grace period and
checks that closing the benchmark sessions releases their facts and private
File state. Ordinary L3 objects follow the File backend's retention policy.
The Checkpoint arm waits for a complete tensor-parallel descriptor group at
the prompt boundary. The session inspection endpoint reports group membership
using the ledger's compatibility checks.

For a separate native P/D crash drill, repeat the P/D command with a fresh
output directory and `--modes facts checkpoint --crash-restart --drain-after-run`.
The benchmark holds one HTTP response after its SQLite commit, then sends
SIGKILL to the benchmark's Prefill, Decode, and ledger process groups. It
restarts the workers and ledger, retries the same idempotency key, and
checks the original receipt, output tokens, event sequence, and tool event.
It also checks that the retry starts zero Prefill handoffs and that the
cache-loss scenarios can append to other committed sessions. Each mode
records crash evidence in `result.json` under `crash_recovery`. Use a
separate run without `--crash-restart` for latency comparisons.

For TP2 or larger, add `--rank-state-miss` to remove one private SWA object
on TP rank 0 in the `checkpoint_miss` case. The benchmark locates the object
from a complete ledger manifest, removes it after the writer workers exit,
and verifies the other ranks' state files are present. The request must
replay with zero cached tokens. The result records the targeted component,
rank, and path under `missing_rank_state`. The default `checkpoint_miss`
case corrupts private SWA state across ranks.

Run `--modes checkpoint --publication-crash --drain-after-run` in a fresh
P/D output directory to test two checkpoint publication boundaries. The
benchmark pauses one native File bundle after writing its objects and
staging its manifest, just before the atomic rename. It pauses a second
session after the native manifest and private SWA objects exist, just before the ledger
associates the checkpoint. Both turns must acknowledge before the benchmark
kills its Prefill, Decode, and ledger process groups. After restart the
benchmark verifies zero-cache replay and exact histories, then checks
File staging cleanup, ledger GC of the private orphans, and capacity-driven
File LRU reclamation of the native objects. The evidence is under
`publication_crash` in the checkpoint mode's `result.json`.
