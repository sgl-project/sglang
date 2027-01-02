# SGLang Simulator examples

The example assets are organized by purpose:

- `sim_configs/`: standalone AISimulate SOL, AISimulate SILICON, ML, and replay simulator configs;
- `assets/`: the small illustrative ML model, replay table, and test tokenizer;
- `workloads/`: ShareGPT and timestamped simulator/Autobench workload examples;

The ML model is an illustrative constant-latency sklearn model, not a calibrated
hardware predictor. Rebuild it and the tokenizer with:

```bash
python3 examples/build_example_assets.py
```

Only load pickle/joblib assets from sources you trust.

For maintained direct-run and serving examples, see
[`test_simulation_sglang_runner.py`](../test/test_simulation_sglang_runner.py) and
[`test_simulation_sglang_serving.py`](../test/test_simulation_sglang_serving.py).

Start a server with any example config:

```bash
export SGLANG_ADMIN_API_KEY=<key>
python3 -m sglang_simulator.simulation.sglang.launch_server \
  --model-path /path/to/model \
  --sim-config-path examples/sim_configs/aisimulate_sol.json \
  --port 30000
```

Run a ShareGPT workload with at least four output tokens so decode and TPOT are
measured:

```bash
cd /path/to/sglang
python3 benchmark/simulator/server_traffic.py \
  --simulator-mode=offline \
  --backend=sglang \
  --base-url=http://127.0.0.1:30000 \
  --model=/path/to/model \
  --tokenizer=/path/to/model \
  --dataset-name=sharegpt \
  --dataset-path=examples/workloads/sharegpt-example.json \
  --sharegpt-output-len=4 \
  --num-prompts=3 \
  --profile
```

The timestamp trace uses the simulator-owned Autobench JSONL contract. Its
`timestamp` values are request-arrival times in milliseconds.

## Compare OFFLINE serving costs

Replay the same text-only prompts (with the same tokenizer), arrivals and
output lengths into separate OFFLINE directories. From the repository root,
compare the resulting deployments using only the Python standard library.

```bash
python3 tools/sglang-simulator/examples/compare_cost.py \
  --run /tmp/baseline 12 2 --run /tmp/candidate 15 2 \
  --ttft-ms 500 --tpot-ms 50 --target-goodput 80 \
  --capacity-fraction 0.8 --hours 720
```

Each `--run` gives a directory, the **whole deployment's** hourly cost in a
common currency, and its instance count. The example rates are hypothetical.
For hardware total cost of ownership (TCO), include amortized hardware,
energy, networking and operations in each hourly rate, or use the equivalent
rental cost. Do not charge for the same resource twice.

- Run cost uses logical `duration` from `metrics.json`, including idle time.
  The two token costs divide that spend by millions of logical input plus
  output tokens (including cached input), or by millions of output tokens.
- A request meets the service level objective (SLO) if its time to first
  token and mean subsequent token gap in `request.jsonl` both meet the
  inclusive limits. Single-token responses only need to meet the first
  limit. All requests contribute to cost, including misses and retries.
- Optionally pass `--successful-tasks 30 32` for externally evaluated counts
  in run order. Count each task once across retries. The simulator cannot
  infer task success from request completion. Missing or zero successes give
  a null cost per successful task.
- Goodput is qualifying requests per simulated second. To estimate capacity,
  divide target goodput by the budgeted fraction of observed goodput and
  round up to **whole deployments**. Multiply by instance count for capacity
  or by hourly cost and hours for projected fleet cost. This assumes a
  representative saturated replay and linear scaling across independent
  copies. Use this fraction to reserve headroom. It does not measure GPU utilization.
- For a KV cache comparison, vary only cache settings and their cost. Check
  `prefix_cache_reused_ratio` to see how much of the prompt was reused.
  Each candidate reports two break-even amounts per deployment per hour.
  For equal cost per SLO request, multiply the baseline rate by the ratio of
  candidate to baseline goodput and subtract the candidate rate. For equal
  fleet cost, use the ratio of baseline to candidate **deployment counts**
  instead. Negative values indicate the discount needed. Zero goodput leaves
  costs per qualifying request, sizing and affected break-even amounts null.

For example, if goodput doubles at the rates above, the candidate can cost
another 9 per hour at equal cost per SLO request (12 × 2 − 15). If one
deployment of either configuration meets demand, the candidate needs a
discount of 3 per hour to match the baseline fleet cost (12 × 1 − 15).

Use fresh, complete profiles from a single OFFLINE deployment per directory.
The script cross-checks counts and duration, then requires identical multisets
of input token fingerprints, input/output lengths and relative arrival times.
The simulator records the fingerprint of each tokenized input as SHA-256,
without adding raw prompt tokens to the profile. Request IDs, completion order
and cache-hit results may differ. Requests with the same arrival timestamp
are compared as a multiset. The report includes a workload SHA-256 for auditing.
Older profiles without fingerprints must be regenerated, not assumed comparable.
Use the same tokenizer and sampling settings, and do not use multimodal inputs
or custom queue-start overrides for these comparisons. Do not use individual
prefill or decode stage directories as end-to-end profiles.
