# SGLang Simulator

SGLang Simulator reuses SGLang's scheduler and cache implementation while
replacing model forward execution with a latency predictor. It supports
timestamped trace replay, synthetic workloads, hierarchical cache simulation,
and serving-compatible metrics without loading model weights.

See the [SGLang Simulator advanced-feature guide](../../docs/docs/advanced_features/sglang_simulator.mdx)
for the user-facing setup and serving workflow.

## Compatibility

SGLang Simulator tracks the current SGLang `main` branch and maintains compatibility
with recent SGLang releases. The current integration is validated with `v0.5.16`,
`v0.5.17`, `v0.5.18`, and `main`. Compatibility code uses API and capability
checks instead of branching on version numbers.

## Requirements

- A compatible SGLang checkout. The simulator uses the SGLang source from the
  same monorepo checkout.
- A local model directory containing model configuration files. Tokenizer files
  are also required unless tokenizer initialization is disabled.
- Predictor data for AISimulate, ML, or replay mode.

Use an official SGLang image matching the checkout when validating GPU and
runtime compatibility.

## Installation

From the SGLang repository:

```bash
pip install -e tools/sglang-simulator
```

The simulator does not install or pin a second `sglang` package. Run it from a
checkout whose `python/sglang` package is available on `PYTHONPATH`, or from a
matching official SGLang image.

### Estimator SDK

Install the AISimulate estimator SDK in a compatible environment:

```bash
pip install -e "tools/sglang-simulator[aisimulate]"
```

The extra pins `aisimulate==0.13.0`. The official wheels require Python
3.11–3.13 and cover Linux x86_64/aarch64 and macOS arm64. This release exposes
the modern `aisimulate.sdk` namespace.

AISimulate 0.13.0 requires NumPy>=2.1,<3, replacing the NumPy 1.26.4 pin
used by standalone AIConfigurator 0.10.0. Use an environment compatible with
both the SDK and your SGLang runtime. If your existing runtime requires
NumPy 1.x, prepare a separate compatible environment.

For a new environment, install the SGLang runtime and its dependencies from
the same checkout before installing the estimator extra above. The extra
installs the simulator and estimator SDK, not the SGLang runtime dependencies;
adding source directories to `PYTHONPATH` does not install those dependencies.
No old-package uninstall is needed in a fresh environment.

Use the `aisimulate` predictor name for the existing static op-level path,
including phase scale factors.
The shared memory-estimation path also uses this SDK for ML/replay predictors.

#### Migrating from AIConfigurator

To upgrade an existing compatible environment, activate that environment and
remove the standalone distributions before installing the pinned SDK extra,
as required by the AISimulate 0.13.0 migration instructions:

```bash
python3 -m pip uninstall -y aiconfigurator aiconfigurator-core
python3 -m pip install -e "tools/sglang-simulator[aisimulate]"
```

Replace each AIConfigurator artifact with its AISimulate counterpart:

| Old (AIConfigurator) | New (AISimulate) |
| --- | --- |
| Install extra `[aic]` | Install extra `[aisimulate]` |
| Predictor name `"aiconfigurator"` | Predictor name `"aisimulate"` |
| `sglang_simulator.time_predictor.aiconfigurator` | `sglang_simulator.time_predictor.aisimulate` |
| `AIConfiguratorTimePredictor` | `AISimulateTimePredictor` |
| `examples/sim_configs/aic_sol.json` | `examples/sim_configs/aisimulate_sol.json` |
| `examples/sim_configs/aic_silicon.json` | `examples/sim_configs/aisimulate_silicon.json` |

There is no compatibility layer: a simulator configuration that still uses the
`"aiconfigurator"` predictor name fails with an explicit error naming the
replacement. Update the configuration instead of relying on a fallback.

The migration keeps the SGLang-side parameter construction, uneven-batch
compensation, and phase scale factors. It does not promise unchanged numerical
results between AIConfigurator and AISimulate performance databases; re-baseline
against your own measurements.

The supplied SOL/SILICON examples select backend data version `0.5.10`; this
is a performance-database slot, not the version of the SGLang checkout running
the simulator.

## Quick start

The maintained tests define the supported first-version scope:

- [`test/test_simulation_sglang_runner.py`](test/test_simulation_sglang_runner.py):
  direct Python use of the repository-level
  [`SGLangBenchmarkRunner`](../../benchmark/simulator/bench_runner.py), including
  paged decode and device, host, and storage cache hits;
- [`test/test_simulation_sglang_serving.py`](test/test_simulation_sglang_serving.py):
  BLOCKING HTTP serving with Replay for independent DP and multi-node attention DP;
- [`test/test_simulation_pp.py`](test/test_simulation_pp.py):
  pipeline parallelism (`--pp-size`) with intra-stage TP/EP folding, per-stage
  predictors, and BLOCKING / OFFLINE serving;
- [`test/test_simulation_offline_blocking.py`](test/test_simulation_offline_blocking.py):
  request pacing and token counts in `OFFLINE` and `BLOCKING` modes, plus
  timestamped trace replay through the OFFLINE HTTP server;
- [`test/test_simulation_cache_hit_ratio.py`](test/test_simulation_cache_hit_ratio.py):
  per-request and aggregate prefix-cache hits across repeated ShareGPT runs
  on the in-process OFFLINE runner;
- [`test/test_aisimulate_predictor.py`](test/test_aisimulate_predictor.py):
  batch and attention-DP step latency with Replay, ML, and the AISimulate SDK
  in SOL and SILICON modes, including uneven and idle ranks.
- [`test/test_simulation_pd_e2e.py`](test/test_simulation_pd_e2e.py):
  BLOCKING serving through `sgl-router`, plus OFFLINE 1P1D, 2P1D, 1P2D,
  2P2D and 1P3D runs through the repository-level
  [`PDDisaggBenchmarkRunner`](../../benchmark/simulator/pd_bench_runner.py).

From `tools/sglang-simulator`:

```bash
python3 -m pytest -q test/test_simulation_sglang_runner.py
python3 -m pytest -q test/test_simulation_sglang_serving.py
```

Read these tests as the minimal maintained examples for constructing a dataset,
running a benchmark, starting a simulator server, sending programmatic, ShareGPT,
or timestamped traffic, comparing execution modes, and collecting request,
latency, throughput, and prefix-cache metrics.

The serving and offline-blocking tests use the AISimulate example
configurations `aisimulate_sol` and `aisimulate_silicon`, which pin the
`0.5.10` backend slot that the AISimulate performance databases publish. With
no estimator SDK installed, the SDK-dependent cases fail at server startup;
it is not skipped. The CPU CI workflow runs the full suite in a single
AISimulate environment with the real SDK installed.

## Serving mode

Choose a fresh output directory and export it in the server terminal before
starting the server (`SGLANG_USE_CPU_ENGINE=1` can be omitted when `sglang-cpu`
is installed):

```bash
export SGLANG_USE_CPU_ENGINE=1
export CUDA_VISIBLE_DEVICES=""
export SGLANG_SIMULATOR_OUTPUT_MODE=OFFLINE
export SIMULATOR_OUTPUT_DIR=/tmp/sglang-simulator-serving-001
test ! -e "$SIMULATOR_OUTPUT_DIR"
export SGLANG_SIMULATOR_OUTPUT_DIR="$SIMULATOR_OUTPUT_DIR"
export SGLANG_ADMIN_API_KEY=<key>

python3 -m sglang_simulator.simulation.sglang.launch_server \
  --model-path /absolute/path/to/model \
  --sim-config-path /absolute/path/to/simulator.json \
  --port 30000
```

In the benchmark terminal, export the same output directory and admin key before sending
timestamped traffic with the simulator-aware benchmark adapter:

```bash
cd /path/to/sglang
export SIMULATOR_OUTPUT_DIR=/tmp/sglang-simulator-serving-001
export SGLANG_SIMULATOR_OUTPUT_DIR="$SIMULATOR_OUTPUT_DIR"
export SGLANG_ADMIN_API_KEY=<key>

python3 benchmark/simulator/server_traffic.py \
  --simulator-mode offline \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model /absolute/path/to/model \
  --dataset-name autobench \
  --dataset-path /absolute/path/to/trace.jsonl \
  --use-trace-timestamps \
  --num-prompts 100 \
  --profile \
  --output-file "$SIMULATOR_OUTPUT_DIR/benchmark.json"
```

The server and benchmark are separate processes, so exporting
`SGLANG_SIMULATOR_OUTPUT_DIR` in the server terminal does not configure the
benchmark terminal. The benchmark adapter reads `metrics.json` from this path
after profiling and uses those server-side logical-time metrics for its serving
table and output file. If the benchmark points at another directory, it may show
unrelated stale metrics or client wall-clock values. Use the same fresh path in
both terminals for every run.

Pass deployment parallelism as ordinary SGLang options, for example
`--tp-size 4 --ep-size 4`, or use the native `--config deployment.yaml`.
Python callers can pass the same fields to `SGLangSimulationEngine` or pass
a `ServerArgs` to `SGLangBenchmarkRunner`, which selects the implementation
from `SGLANG_SIMULATOR_OUTPUT_MODE`. To select wall-clock benchmarking directly,
import `SGLangBlockingBenchmarkRunner` from `benchmark.simulator.bench_runner`.
Single-replica TP/EP uses one
scheduler process. The runner constructs the checkpoint architecture on the
meta device with the target rank's group sizes and quantization. The native
pool configurator budgets against the simulated accelerator, accounts for
rank-local parameter and buffer storage, and constructs the native KV layout.
Requests, page allocation, and cache eviction operate on normal scheduler state.

Multiple replicas require `SGLANG_SIMULATOR_OUTPUT_MODE=BLOCKING`. Set `--dp-size` for
independent replicas or `--attn-dp-size` for attention replicas within TP.
For four devices with two attention replicas and four expert shards, pass
`--tp-size 4 --attn-dp-size 2 --ep-size 4`. Each replica runs its own
request queue and prefix cache. ModelRunner creates a Gloo group of the attention-TP/CP leaders. At each
forward they gather their local batches at attention-DP rank 0. Only this process
loads the predictor. The runner calls `predict_step(batches)` with a tuple of local
`ScheduleBatch` objects in attention-DP rank order, including idle ranks. With one
rank, the tuple contains just the local batch. The root
broadcasts the duration to every worker in the enclosing TP group. The step
waits for the latest input transfer and preceding forward across those workers.
Grouped ML bundles use global MoE work and per-rank attention features. Replay and
rank-local ML bundles use the largest local estimate. AISimulate passes one scheduled-request
descriptor per rank to the SDK's `estimate_forward_pass_time_ms`, including
empty ranks and each request's extend and past-KV lengths. For attention DP,
omit `predictor.workload_distribution` to use the SDK's native distribution.
CPU simulation normally uses one scheduler per attention replica per PP stage
in each DP instance. The simulator uses deployment ranks for model and KV
sizing. If folded workers cannot be split evenly across hosts, the launcher
keeps the original TP width. Gloo coordinates the
workers. On hosts with fewer NUMA nodes than workers, set
`SGLANG_CPU_OMP_THREADS_BIND` to one CPU core range per worker, separated by
`|`, and pass `--max-total-tokens`.

For Attention DP across two NTP-synchronized hosts, start the simulator on both
with `SGLANG_SIMULATOR_OUTPUT_MODE=BLOCKING` and the same model and simulator
configuration. For two deployed TP ranks per host and two attention replicas
(one simulator worker per host after folding), pass
`--tp-size 4 --attn-dp-size 2 --nnodes 2 --dist-init-addr <node-0-ip>:50000`
on both hosts. Add `--node-rank 0` on the first and `--node-rank 1` on the second.
Use `--host 0.0.0.0 --port 30000` to make the HTTP endpoint accessible and point
the serving benchmark at `http://<node-0-ip>:30000`. Workers use system wall
time for shared forward deadlines and assume each host already runs NTP.

### Pipeline parallelism (`--pp-size > 1`)

Pipeline parallelism (`--pp-size > 1`) is supported in both `BLOCKING` and
`OFFLINE` modes, including intra-stage TP/EP folding (e.g.
`--pp-size 2 --tp-size 4 --ep-size 4` runs two native PP scheduler processes
while budgeting weights and KV cache against the full TP/EP topology) and
multi-node PP when `pp_size % nnodes == 0`. Non-last stages exchange
lightweight causal timing metadata through native `PPProxyTensors` with zero
activation tensor payloads. With Attention DP, a step uses the decode-specific
hop cost only when every active replica is decoding. A step with any prefill
work uses the prefill hop cost. Within that phase the simulator passes the
batch with the most new tokens to the communication predictor.

End-to-end PP workflow (collect on GPU → train per-stage ML predictor → simulate on CPU):

1. **Collect per-stage traces** on real GPUs with
   [`sglang-simulator-collect`](src/sglang_simulator/tools/collect_baseline/README.md)
   using the target `--pp-size` / `--tp-size` / `--ep-size` (single-node or
   multi-node). Each stage writes `TP0-PP<rank>*.schedule_batch.jsonl` with
   `pp_rank`, `pp_size`, and `prefill_count`.
2. **Train per-stage predictors** with
   [`sglang-simulator-train`](src/sglang_simulator/tools/train_ml_time_predictor/README.md):
   ```bash
   for rank in 0 1; do
     sglang-simulator-train \
       --data-root /path/to/baseline-pp2 \
       --pp-rank "$rank" \
       --forward-modes 1 2 3 \
       --feature-schema v2 \
       --loss l2 \
       --out-dir "/path/to/predictor-pp${rank}"
   done
   ```
   Configure `stage_database_paths` (or role-specific
   `prefill_stage_database_paths` / `decode_stage_database_paths`) alongside
   `pp_comm_ms` / `decode_pp_comm_ms` in `sim_config.json`. Alternatively, a
   single `database_path` (or `aisimulate`) splits latency proportionally across
   stages via native `get_pp_indices` / `SGLANG_PP_LAYER_PARTITION` or explicit
   `stage_weights`.
3. **Run PP simulation on a single CPU host** — even when simulating a
   multi-node GPU PP deployment (e.g. 2 nodes × 8 GPUs with
   `--pp-size 2 --tp-size 8`), omit `--nnodes` on the CPU simulator and supply
   the cross-node inter-stage latency via `pp_comm_ms` / `decode_pp_comm_ms`:
   ```bash
   CUDA_VISIBLE_DEVICES="" SGLANG_USE_CPU_ENGINE=1 \
   SGLANG_SIMULATOR_CONFIG_PATH=/path/to/sim_config.json \
   SGLANG_SIMULATOR_OUTPUT_MODE=BLOCKING \
   python3 -m sglang_simulator.simulation.sglang.launch_server \
     --model-path /path/to/model \
     --sim-config-path /path/to/sim_config.json \
     --pp-size 2 --tp-size 4 --ep-size 4 \
     --host 127.0.0.1 --port 30000 \
     --max-total-tokens <from /server_info> \
     --page-size <from /server_info> \
     --kv-cache-dtype <from /server_info> \
     --disable-overlap-schedule
   ```
   Use `SGLANG_SIMULATOR_OUTPUT_MODE=OFFLINE` with `SGLANG_SIMULATOR_OUTPUT_DIR`
   and `benchmark/simulator/server_traffic.py --simulator-mode offline` to export
   per-step `stage_latencies` and `pp_comm_latency` in `iteration.jsonl`.

When comparing a CPU simulation with a CUDA deployment, copy the resolved
KV dtype, page size and placement settings from the real server's
`/server_info`. In particular, pass `--ple-offload-embedding` when the Qwen
server enables it. The simulator then excludes the host embedding shard
from its estimate of resident GPU weights.

ModelRunner predicts a duration from each forward's extend and past-KV lengths.
The native overlap loop can submit another forward while an earlier result is
pending. Each result retains its own completion time. Use
`--disable-overlap-schedule` to select the serial scheduler.

Other server options are normal SGLang command-line arguments. For direct Python
integration, see
[`test_simulation_sglang_runner.py`](test/test_simulation_sglang_runner.py); for the
process/HTTP path, see
[`test_simulation_sglang_serving.py`](test/test_simulation_sglang_serving.py).

## Simulation modes

| Mode | Behavior |
|---|---|
| `OFFLINE` | Advances the simulator's logical clock without sleeping. |
| `BLOCKING` | Sleeps for predicted forward and visible L2-to-L1 load latency. |

In `BLOCKING`, point your usual serving client at the simulator. For example,
run `python -m sglang.benchmark.server_traffic` (`sglang.benchmark.serving` in releases
before the rename) with the same arguments used for a real server. The client measures TTFT, inter-token latency, throughput and end-to-end
duration. The simulator keeps no request or iteration history. Profiling, an
admin key and a shared output directory are unnecessary for these measurements.

In `OFFLINE`, use the simulator benchmark adapter and point its
`SGLANG_SIMULATOR_OUTPUT_DIR` at the server's output directory. The serving
table and benchmark file then use the logical-time measurements from `metrics.json`.

## Configuration

A minimal simulator configuration looks like this:

```json
{
  "platform": {
    "accelerator": {"name": "h20_sxm"},
    "disk_read_bandwidth_gb": 8,
    "disk_write_bandwidth_gb": 8,
    "memory_read_bandwidth_gb": 64,
    "memory_write_bandwidth_gb": 64,
    "num_device_per_node": 1
  },
  "predictor": {
    "name": "replay",
    "database_path": "/absolute/path/to/replay_table.json"
  },
  "scheduler": {
    "data_type": "BF16",
    "kv_cache_data_type": "BF16",
    "backend_name": "sglang"
  }
}
```

- `platform` describes the simulated accelerator and storage bandwidth.
- `predictor` selects forward-latency prediction. For debugging, use
  `"predictor": {"name": "linear", "base_ms": 10.0, "per_token_ms": 0.0}`.
  Both coefficients are optional. The predictor adds the base to the per-token
  cost of scheduled tokens on each nonempty rank and takes the maximum across ranks.
- `scheduler` supplies predictor backend metadata and simulator timing options.
  Set TP and EP through the native SGLang options `--tp-size` and `--ep-size`.
  The simulator rejects parallel sizes in this JSON section, including the old
  `cp_size`. It supports single-node TP/EP and, in BLOCKING mode, DP including attention DP.
  Multi-node execution requires attention DP or a PP width divisible by the
  node count. MoE DP and DWDP remain unsupported. Use native `--attn-cp-size`
  and `--dcp-size` for context parallelism. Folded workers use the deployment
  DCP width when building model weights and sizing KV rows. Request limits
  are computed from physical rows. Only the CPU allocator receives the
  logical token capacity. Hybrid SWA pools keep their native limits. The
  simulator does not execute DCP collectives.
  The ML regressor uses batch features. Select a bundle trained for the
  deployment topology when changing these widths.

### Output length and speculative decoding

Add either of these optional top-level fields to the simulator JSON:

```json
{
  "output_length": {"distribution": "constant", "value": 128},
  "spec_correct_drafts_histogram": [0.18, 0.20, 0.30]
}
```

`output_length` samples a generation budget once per request. The policy clips the
draw to the effective request length limit minus the prompt length. For example,
a 4,096-token window with a 3,900-token prompt allows at most 196 output tokens.
The scheduler ignores EOS and applies its usual KV admission limits. Omitting
the field preserves the request budget. PD prefill keeps its handoff budget.
Supported distributions are:

| Distribution | Parameters | Output tokens |
| --- | --- | --- |
| `constant` | Positive integer `value` | `value` before clipping |
| `poisson` | Positive `mean` | Poisson draw, at least one |
| `lognormal_mixture` | Equal-length arrays `weights`, `mu`, `sigma` | Choose a component by probability, draw in natural log space, round to at least one |

In `spec_correct_drafts_histogram`, entry `k` is the weight for a verify step
with `k` correct drafts. The simulator normalizes these weights into 1,000
slots by largest remainder. You can use a native
`meta_info.spec_correct_drafts_histogram` as the weights.
Each row draws independently and emits one additional bonus token. For
example, `[0, 0, 1]` produces three tokens per full decode round. Both
policies use `--random-seed` when supplied and zero otherwise.
To model variation between requests, supply equal-frequency profiles, e.g.
`"spec_correct_drafts_histogram": {"request_profiles": [[8, 1, 1], [1, 1, 8]]}`.
Each scheduler shuffles the profiles, assigns each once per cycle, and uses
the same profile for every verify round of a request. Each profile has the
same width and its own 1,000 slots. To model per-request length-dependent
acceptance (a fixed initial phase with a different acceptance histogram before
reaching steady state), pair `"histogram"` or `"request_profiles"` with
`"initial_steps"` and `"initial_histogram"` of the same width; each request
samples `"initial_histogram"` for its first `initial_steps` verify steps
before switching to the steady distribution. To
calibrate, sort measured requests by
their mean number of correct drafts, split them into equal-sized groups, and sum
the per-request verify histograms in each group. For fake-PD benchmarks,
validate on separate prompts with the same warm-up sequence and client
concurrency used for calibration.

The last round is capped by the remaining budget. Only committed tokens advance
the request's KV positions. The replay or ML predictor receives the full
verify width and the preceding KV length. The width defaults to the array
length. Set `--speculative-num-draft-tokens` to model a wider verify pass,
including its bonus token. Linear NEXTN/EAGLE settings with top-k 1 and DFLASH
block verification are supported. With pipeline parallelism, the ingress leader samples the output budget
once and forwards it with the request. For each verify step the first stage
samples one correct-draft count per request. Each stage reserves the KV slots
it can provide, and the final counts travel back with the output so every
stage commits the same tokens. PP uses the native non-overlap schedule.
To match a five-draft NEXTN deployment explicitly, pass
`--speculative-algorithm NEXTN --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6`
along with the six `spec_correct_drafts_histogram` weights in the simulator config.
Use timings from the modeled draft-and-verify deployment for
replay or ML prediction. AISimulate uses the draft depth as its `nextn`
setting to estimate the cost of each verify round.

OFFLINE profiles record each decode row's correct draft count in
`iteration.jsonl` and timestamp tokens from the same round together.
Python `/generate` returns native speculative decoding statistics in the final response's
`meta_info` when the request ran a verify round, including `spec_verify_ct`,
`spec_num_correct_drafts`, and `spec_correct_drafts_histogram`.
Grammar-constrained, beam-search and logprob rows keep single-token progress.
When KV space is tight or a recurrent-state checkpoint is due, a round may
commit fewer drafts.

This simulator setting models a linear draft chain in the ordinary worker.
It follows the configured overlap schedule and disables mixed prefill/decode batches.
The mock worker does not load draft weights. Configure the KV pool to match
the measured deployment. Without `spec_correct_drafts_histogram`, decode retains the existing
one-token behavior.

### Prefix-cache accuracy

The native memory planner estimates KV capacity from the target accelerator's
HBM capacity, rank-local model storage, and MoE expert location maps. To compare
eviction and host-cache hits with a deployment, read `max_total_num_tokens`
from its `/server_info`, pass that value to the simulator's `--max-total-tokens`,
and verify that the simulator reports the same capacity. Set the host-to-device
cache size ratio with the native `--hicache-ratio` option.

Supported predictors:

| Predictor | Purpose |
|---|---|
| `aisimulate` | Operator and module performance-database estimation. |
| `ml` | A trained sklearn-compatible batch or grouped-step latency model. |
| `replay` | Exact or nearest-neighbor batch-composition replay. |

Relative predictor paths are resolved from the simulator configuration location.
Environment variables in paths use `${NAME}` syntax.

## Collect baselines and train an ML predictor

Use [collect_baseline](src/sglang_simulator/tools/collect_baseline/README.md) to capture request traces
and synchronized batch steps from a real SGLang server. Then use
[train_ml_time_predictor](src/sglang_simulator/tools/train_ml_time_predictor/README.md) to train a
batch or grouped-step latency model. Installing the package provides `sglang-simulator-collect`
and `sglang-simulator-train`, including a small collected training example.
For [attention DP](src/sglang_simulator/tools/train_ml_time_predictor/README.md#attention-dp),
collect both balanced and uneven rank loads. The trainer writes `latency_model_dp.pkl`.

## Prefill-decode disaggregation

### BLOCKING serving with sgl-router

From `tools/sglang-simulator`, launch separate Prefill and Decode HTTP workers.
Set `MODEL` to a local model directory. Use the same tokenizer and model ID on
both workers.

```bash
export SGLANG_USE_CPU_ENGINE=1 CUDA_VISIBLE_DEVICES=""
export SGLANG_SIMULATOR_OUTPUT_MODE=BLOCKING
export SGLANG_SIMULATOR_CONFIG_PATH="$PWD/examples/sim_configs/replay.json"

python -m sglang_simulator.simulation.sglang.launch_server \
  --model-path "$MODEL" --port 30001 --disaggregation-mode prefill \
  --disaggregation-bootstrap-port 8998 &
python -m sglang_simulator.simulation.sglang.launch_server \
  --model-path "$MODEL" --port 30002 --disaggregation-mode decode &
```

Install the Router with `pip install sgl-router`. Start it in front of the workers
and point a normal serving client at its HTTP port.

```bash
sgl-router --model-id "$MODEL" --tokenizer-path "$MODEL/tokenizer.json" \
  --host 127.0.0.1 --port 30000 \
  --worker-urls http://127.0.0.1:30001 http://127.0.0.1:30002
```

The Router discovers roles and bootstrap ports from each worker's `/server_info`.
List all worker URLs for multiple instances. Give each Prefill on a host its own
bootstrap port, reachable from both workers. A single-node Decode coordinates
its ranks over local IPC. A multi-node Decode uses its own
`--disaggregation-bootstrap-port` on the host in `--dist-init-addr`.
For each routed request the
workers use its bootstrap room to signal Decode allocation and Prefill completion.
Only control messages cross the network. The client receives tokens from Decode
after Prefill and the simulated KV sends complete.

With `kv_transfer_config`, each native KV send incurs the configured latency
and bandwidth cost for its page count plus any sampled excursion. Sends within
a request run serially and can overlap later prefill chunks. While moving data,
concurrent requests share their Prefill's outgoing bandwidth and their Decode's
incoming bandwidth. Each transfer runs at the smaller of its two shares, updated
as transfers start or finish. The fixed per-send latency consumes no bandwidth.
Transfers with disjoint endpoints proceed independently. With an empty transfer
config, BLOCKING still waits for Prefill to finish.

### OFFLINE two-pass benchmark

[`PDDisaggBenchmarkRunner`](../../benchmark/simulator/pd_bench_runner.py) runs
one workload on one or more prefill instances and one or more decode instances
in the same process. All instances go through SGLang's disaggregation queues,
but no KV cache moves between them: the prefill sender and the decode receiver
are SGLang's fake implementations, and the transfer time is modelled in between.

```python
import os

os.environ["SGLANG_SIMULATOR_CONFIG_PATH"] = "/absolute/path/to/simulator.json"

from sglang_simulator.simulation.benchmark import BenchmarkConfig
from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner
from sglang.srt.server_args import ServerArgs

common = dict(model_path="/path/to/model", load_format="dummy",
              chunked_prefill_size=8192, page_size=256)
runner = PDDisaggBenchmarkRunner(
    ServerArgs(**common, disaggregation_mode="prefill",
               disaggregation_transfer_backend="mooncake"),
    ServerArgs(**common, disaggregation_mode="decode"),
    output_dir="/tmp/sglang-simulator-pd",
)
try:
    # `dataset` is any simulator dataset, such as a timestamped trace.
    metrics = runner.benchmark(
        BenchmarkConfig(ignore_request_timestamp=False), dataset
    )
finally:
    runner.shutdown()
```

For several instances, pass a list of `ServerArgs` per role and optionally a
`PDRouter`. Both roles support two built-in Python placement policies.
`round_robin` (the Prefill default) cycles through instances in pool order,
starting at index zero each round. `power_of_two` (the Decode default) samples
two distinct instances and picks the one with fewer in-flight requests, choosing
the first sample on a tie. A single-instance pool always selects index zero.
Other policy names and policy arguments raise `ValueError`.

The policies live in `sglang_simulator.simulation.benchmark.routing_policy`.
Both roles use the `sgl-router`-style `Policy.select(workers, ctx)` interface.
It returns a candidate worker, or `None` for an empty pool. Each worker exposes
its pool index, URL and active request count. The context carries the request
and, during Decode selection, the selected Prefill URL.

```python
from benchmark.simulator.pd_bench_runner import PDRouter

runner = PDDisaggBenchmarkRunner(
    [ServerArgs(**common, disaggregation_mode="prefill",
                disaggregation_transfer_backend="mooncake",
                disaggregation_bootstrap_port=8998 + i) for i in range(2)],
    [ServerArgs(**common, disaggregation_mode="decode") for _ in range(2)],
    router=PDRouter(prefill_policy="round_robin", decode_policy="power_of_two"),
)
```

`end_times` accepts `{rid: seconds}` or
`{rid: {"prefill": prefill_done, "decode": decode_done}}`, which releases each
role's load separately. Without completion times, the runner simulates the
workload twice by default (`routing_rounds=2`) and estimates in-flight requests
from the previous round. The simulator rejects `routing_prefix` and
`routing_engine_loads`. Power-of-two sampling uses Python's `random` module.
The runner's `seed` controls bootstrap IDs and `kv_transfer_config.seed`
controls KV excursions. Use recorded placement for measurement-matched runs.

`RecordedPDRouter` replays a mapping from request ID to `(prefill_index,
decode_index)` in one pass. Missing IDs, duplicate requests and out-of-pool
indices raise `ValueError`.

```python
from benchmark.simulator.pd_bench_runner import RecordedPDRouter

router = RecordedPDRouter({"pd-0": (0, 0), "pd-1": (1, 2)})
runner = PDDisaggBenchmarkRunner(prefill_args, decode_args, router=router)
```

The benchmark supplies position-based IDs (`pd-0`, `pd-1`, ...) when request IDs
are absent, avoiding collisions with explicit IDs. It does not modify the input
dataset. Supply unique, stable IDs in `extra_args["rid"]` when replaying externally
recorded placement.

The run has two passes with a transfer step between them:

1. The prefill pass replays the workload's timestamps, or arrivals generated
   once from `request_rate` when `ignore_request_timestamp` is set. Each prefill
   instance runs its own requests, concurrently with the others, and records
   when each EXTEND chunk of a request finishes.
2. The runner turns those chunks into the KV sends SGLang makes: one send per
   chunk after the decode bootstrap completes, page-aligned except for the last.
   A prefill prefix hit already on the device is sent on its own when its batch
   starts, ahead of the forward, as SGLang does by default. A send moves whole
   pages, so a partial last page is charged as a full one. Sends of one request
   are serial. As in SGLang's Mooncake backend, each prefill instance shards
   its sends over `transfer_queues` queues by bootstrap room, and each queue
   sends one wave at a time. Queues moving data out of one prefill instance, or
   into one decode instance, share its bandwidth. Queue admission compares only
   each request's next eligible wave, which becomes eligible after its
   predecessor finishes. Cross-request order can therefore differ from strict
   production enqueue FIFO; this is a timing-model approximation, not a replay
   of the worker queue.
3. The decode pass always starts each request at the end of its own prefill and holds
   it in the transfer queue until the part of the transfer that prefill did not
   hide has elapsed.

`metrics` reports client-visible TTFT and TPOT across both passes, plus lists of
per-instance metrics under `prefill` and `decode`; the prefill metrics include
the `kv_layout` (page size, KV bytes per token per rank, chunked prefill size)
the waves were built from. Each request statistic also carries
`prefill_instance`, `decode_instance`, `kv_xfer_send_s` (summed send time),
`kv_xfer_visible_s` (the wait decode observed), `kv_xfer_n_waves`, and
`kv_xfer_wave_tokens`. Exported request times stay on the workload's timeline;
aggregate duration and throughput are measured from the first arrival.
`prefill_rebased` counts requests passed to Decode with a Prefill end time;
`paired_requests` requires records from both stages. The result reports
`missing_prefill_request_ids` and `missing_decode_request_ids` separately.
Requests without a Prefill end time are not sent to Decode. A failed or cancelled
pass cancels and drains sibling instance and request tasks before returning the
original exception, so they cannot continue into a later benchmark.

Requirements:

- The two-pass benchmark requires `SGLANG_SIMULATOR_OUTPUT_MODE=OFFLINE` (the default).
  The paired runner replays workload timestamps and modelled KV deadlines.
  To benchmark a standalone Decode server with a live client, use
  `SGLANG_SIMULATOR_OUTPUT_MODE=BLOCKING`, `--disaggregation-mode decode`
  and `--disaggregation-transfer-backend fake`. Send each request with
  `bootstrap_host="2.2.2.2"` and a unique `bootstrap_room`. SGLang's fake
  receiver completes the handoff locally, including with Attention DP.
- Prefill `ServerArgs` keep a valid production transfer backend so upstream
  argument checks still apply. The simulator entry point swaps in simulated
  managers, senders and receivers inside the simulation process only and never
  initializes a Mooncake engine, so CPU PD simulation needs neither Mooncake nor
  GPU drivers.
- In BLOCKING mode the attention TP leader on PP stage zero owns the room
  handshake. When transfer timing is enabled, Prefill stages compare local
  KV bytes per page once during manager initialization. The link model uses
  the largest stage payload for each wave, assuming equal page counts,
  simultaneous readiness and independent links of equal bandwidth. Staggered
  release times and shared bandwidth across PP stages are outside this model.
- Only the default `disaggregation_decode_allocation_policy="early"` is
  supported; deferred allocation and bootstrap notification of
  `prefill_complete` are not modelled and raise an error.
- The decode instance always uses the `fake` backend, so decode radix cache is
  unavailable and the whole prompt is transferred.

Configure the transfer model with `kv_transfer_config` in the simulator
configuration:

```json
"kv_transfer_config": {
  "network": "EXAMPLE",
  "network_profiles": {"EXAMPLE": {"alpha_us": 100, "bandwidth_gbps": 10}},
  "seed": 0
}
```

A send costs `alpha + bytes / bandwidth` plus a sampled excursion.

| Key | Meaning |
|---|---|
| `network` | Profile name looked up in `network_profiles`; see below. Explicit keys below override it. |
| `network_profiles` | Path to a JSON file of profiles by name, or the mapping itself. A relative path is tried from the working directory, then from the configuration file's directory and its parents. Required with `network`. |
| `alpha_us` | Per-send fixed cost. Default `0`. |
| `bandwidth_gbps` | Effective bandwidth of one rank's share of a send. Default: the accelerator's nominal inter-node bandwidth. |
| `bootstrap_alpha_s` | Time after arrival at which the decode bootstrap completes. Nothing is sent before it: earlier chunks are merged into the next send, and a prefill that finishes first waits for it. Default `0`, for a bootstrap that completes before a request's first batch. |
| `excursion` | Delays above the alpha-beta line, in the profile format below. |
| `max_inflight_waves` | Sends of different requests that may overlap in one transfer queue. Default `1`, as a Mooncake queue sends one chunk at a time. |
| `transfer_queues` | Transfer queues per prefill instance (SGLang's `SGLANG_DISAGGREGATION_QUEUE_SIZE`). A request uses the queue Mooncake picks from its bootstrap room (a SplitMix64 hash modulo `transfer_queues`), so the requests of one decode instance spread over all queues. Default `4`. |
| `visible_scale` | Scales only the wait decode observes; send times are unchanged. Default `1.0`. |
| `chunked_prefill` | `false` sends each request in one wave. |
| `seed` | Seed for excursion sampling, derived per request so runs are reproducible. |

Without `kv_transfer_config`, decode starts as soon as prefill finishes. An
unknown network or an invalid value raises an error.

No fitted profiles are bundled, because they describe the hardware, model
and parallelism they were measured on. The values above are made up, not an
accuracy calibration. Supply your own profile mapping or JSON file and predictor
bundles trained for your deployment. A profile file maps each network name to:

| Key | Meaning |
|---|---|
| `alpha_us` | Fixed cost of one send, in microseconds. |
| `bandwidth_gbps` | Effective bandwidth of one rank's share of a send, in GB/s. |
| `excursion.bands` | Delay distributions by send size. A send uses the first band, by ascending `max_bytes` (bytes per rank), that it is smaller than; a band without `max_bytes` has no limit. With `probability`, the send is delayed by a draw from `magnitude_s`, a `{seconds: weight}` distribution. |
| `excursion.later_wave_exc_scale` | Scales the delay of every wave after a request's first. Default `1`. |

To fit a profile, record the bytes per rank and the elapsed time of every KV
send on the deployment you simulate; a send takes as long as its slowest rank.

1. Send prompts of several fixed lengths one at a time, and fit
   `elapsed = alpha + bytes / bandwidth` to the median send time of each size.
2. Replay a representative trace and take each send's excursion, its elapsed
   time above that line. Per size band, `probability` is the share of sends
   whose excursion exceeds a small threshold, and `magnitude_s` is the
   histogram of those excursions.
3. Set `later_wave_exc_scale` to the mean excursion of later waves divided by
   that of first waves.

For a DeepSeek-V4 model, the simulator sums the registered PD KV bytes per page
on the prefill rank and divides by its page size in tokens.
Other models keep the size derived from the model config.

The `ml` predictor makes two independent choices. By instance role, a prefill
instance loads `prefill_database_path` when it is set, and every other instance
loads `database_path`. When a bundle has separate regressors, decode batches
use `decode`, including multi-token verification. Prefill and mixed batches
use `prefill`. The `prefill_scale_factor` and
`decode_scale_factor` scale the two phases, as they do for `aisimulate`.
Set `scheduler.ignore_cpu_overhead` to `true` to keep the simulator's own host
time off the simulated clock. It requires the default `OFFLINE` simulation mode;
`BLOCKING` times forwards on the wall clock and rejects it.
OFFLINE excludes feature construction and predictor execution from its logical clock. BLOCKING
starts the device deadline at forward submission and sleeps only for the
remaining time. A prediction that overruns that deadline can still delay
client-visible completion.

## Workload formats

The Autobench trace format uses timestamps in milliseconds:

```json
{"prompt":[1,2,3],"prompt_len":3,"output_len":1,"timestamp":200}
```

Random and ShareGPT workloads are also supported by the runner API and serving
benchmark paths.

## Check calibration before a simulation sweep

Use a held-out replay that was not used to fit the predictor. Save one fixed
simulator prediction and independent repeats on the target cluster with
`--output-details --tag deployment-workload-seed --output-file FILE`. Both
commands append one JSONL record per benchmark run.

For example, with both servers running, use the same random workload on
both sides. Set `MODEL`, `TOKENIZER`, `CLUSTER_URL`, `SIMULATOR_URL` and
`RUN_TAG` for your deployment. Start with empty result files. Run the
measurement command once per independent repeat, restoring the same cache
and warmup conditions between runs. Run the simulation command only once.

```bash
workload=(--backend sglang --model "$MODEL" --tokenizer "$TOKENIZER"
    --dataset-name random --seed 123 --tokenize-prompt --num-prompts 3
    --dataset-path tools/sglang-simulator/examples/workloads/sharegpt-example.json
    --random-input-len 4096 --random-output-len 32 --random-range-ratio 1
    --warmup-requests 0 --request-rate inf --output-details --tag "$RUN_TAG")
python3 -m sglang.benchmark.server_traffic "${workload[@]}" \
    --base-url "$CLUSTER_URL" --output-file cluster.jsonl
python3 benchmark/simulator/server_traffic.py --simulator-mode offline \
    "${workload[@]}" --base-url "$SIMULATOR_URL" --output-file offline.jsonl
```

Follow the fresh profile directory instructions above. Verify that the
adapter used logical time. If the adapter falls back to client timing,
discard the result. The JSONL format does not distinguish those clocks.

Match the target hardware profile, text requests, tokenization, arrival
schedule, seed and output lengths on both sides. Use a tag identifying the
deployment, workload and seed. The checker groups by tag, dataset, request rate and
concurrency. It also requires matching backends, ordered input and output
lengths, token totals, workload IDs and no request errors.

With `--output-details`, the serving benchmark derives `workload_id` from
the ordered prompts or token IDs, requested output lengths, trace timestamps
and routing keys. Same-length prompts can have different prefix reuse, so
older reports without an ID must be regenerated. Multi-turn, image and
non-JSON workloads are outside this check. The ID is computed after timing.
It doesn't verify hardware, tokenizer settings, cache state or clock choice.
Keep the raw files local as they may include generated text.

For example, if your budget allows 10% relative error on mean TTFT and 5%
on output throughput, run:

```bash
sglang-simulator-check-calibration --measured cluster.jsonl --simulated offline.jsonl \
    --limit mean_ttft_ms=0.10 --limit output_throughput=0.05 --confidence 0.95
```

The Python entry point is `sglang_simulator.tools.calibration.check_calibration`.
Pass iterables of decoded rows as `measured` and `simulated`, and a `limits`
mapping. Other supported metrics are request throughput and mean, median,
p90, p95 or p99 of TTFT, TPOT and end-to-end latency in milliseconds.
Use streaming runs for TTFT and multi-token outputs for TPOT. Missing,
nonpositive or unsupported metrics are not measurements.

A sample is a full measured run. The checker compares the prediction to
the median of the run-level metric, including for percentiles. It uses a
two-sided binomial order-statistic interval for that median, with Bonferroni
correction across all bucket/metric pairs. This assumes independent repeated
runs under stable conditions. It treats the forecast as fixed and does not
estimate simulator variability. Signed error is (prediction - reference) /
reference. The request-weighted mean absolute relative error counts each
workload's requests once, regardless of how often it was measured.

The CLI prints JSON. Exit 0 requires every error interval to fit within its
budget. A wholly out-of-budget interval fails the sweep (exit 1), even if
the weighted summary looks good. Otherwise a boundary overlap or too few
repeats is inconclusive (exit 3). Invalid or unmatched input exits 2.
At 95% confidence a single comparison requires at least six independent
measurements for a finite two-sided interval. Do not duplicate runs to
meet this requirement. Choose the buckets, metrics, budgets and number of
independent repeats before inspecting results. Do not add measurements
until the gate passes. With two metrics and two buckets, 95% simultaneous
coverage requires at least eight runs per bucket for finite intervals.

## Validation

Run the CPU compatibility and unit tests from the repository root, with the
`python/sglang` package importable from the same checkout (see Installation)
and one estimator extra installed:

```bash
pip install -e "tools/sglang-simulator[aisimulate]"
pip install pytest
python3 -m pytest -q tools/sglang-simulator/test/test_simulation_sglang_runner.py
python3 -m pytest -q tools/sglang-simulator/test/test_simulation_sglang_serving.py
python3 -m pytest -q tools/sglang-simulator/test/test_simulation_cache_hit_ratio.py
python3 -m pytest -q tools/sglang-simulator/test/test_simulation_offline_blocking.py
python3 -m pytest -q tools/sglang-simulator/test/test_aisimulate_predictor.py
```

Run each file as a separate pytest command because the runner test installs
process-global simulator hooks and state. PD unit contracts are grouped in one
module, with actual scheduler handoff checked separately by all five E2E cases:

```bash
python3 -m pytest -q tools/sglang-simulator/test/test_pd_bench_runner.py
python3 -m pytest -v tools/sglang-simulator/test/test_simulation_pd_e2e.py
```

Keep the existing offline/blocking compatibility suite enabled as well. These
software-contract tests do not establish timing accuracy for other deployments
or equivalence to the complete production Router.

Run repository checks before submitting:

```bash
git ls-files -z tools/sglang-simulator | \
  xargs -0 env SKIP=no-commit-to-branch pre-commit run --files
```

Runtime changes should also be validated in a matching official SGLang image
with both `OFFLINE` and `BLOCKING` modes. Predictor changes should report
step-level error, and scheduler or cache changes should compare request latency,
throughput, and prefix-cache reuse against measured traces.
