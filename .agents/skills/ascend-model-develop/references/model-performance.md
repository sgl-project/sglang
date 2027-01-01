# Measure model performance on Ascend

Start from a correct [model baseline](model-bringup.md). Define the load and
objective, such as output tok/s at a p99 TTFT limit, TPOT, peak memory or a
specific regression. Separate prefill, decode and mixed serving. Hold the
model, topology, input distribution, arrival process, sampling, warmup and
cache policy fixed across baseline and candidate.

For an AgentX trace, use [the replay client](agentx.md) directly. For a supplied
profile, skip load generation and go to "Find the critical path" below.

## Controlled comparison

For a small check on the dedicated local [Day 0 server](model-bringup.md),
set `MODEL` to the same checkpoint, `SHAREGPT` to a valid local ShareGPT JSON
file containing at least 32 usable prompts and `RESULT` to a fresh JSONL path
per run. The
[random sampler](../../../../python/sglang/benchmark/datasets/random.py)
can download data if the file is missing or invalid.

```bash
python -m sglang.benchmark.server_traffic \
  --backend sglang --base-url http://127.0.0.1:30000 --model "${MODEL:?set MODEL}" \
  --dataset-name random --dataset-path "${SHAREGPT:?set SHAREGPT}" --seed 1 \
  --random-input-len 1024 --random-output-len 128 --random-range-ratio 1 \
  --tokenize-prompt --num-prompts 32 --max-concurrency 4 \
  --warmup-requests 4 --output-file "${RESULT:?set RESULT}"
```

Expect 32 successful requests. Check actual token counts, retries and cache
hits. For a workload with latency targets, add e.g. `--goodput ttft:500 tpot:50`
with the actual limits in milliseconds. [Request goodput](../../../../python/sglang/benchmark/goodput.py)
counts successful requests meeting both limits per second. Replaying
the same prompts can warm the prefix cache. Match the initial cache state across runs.
[server_traffic](../../../../python/sglang/benchmark/server_traffic.py)
flushes the SGLang cache after warmup in CI or with `--flush-cache`. Use the [performance guide](../../../../docs/docs/hardware-platforms/ascend-npus/evaluation/performance_testing.mdx)
to scale to a representative workload and sample count before reporting tails.

## Find the critical path

Collect a separate bounded [NPU profile](../../../../docs/docs/hardware-platforms/ascend-npus/optimization/profiling.mdx).
For example, on a dedicated server configured for admin access, supply the
admin key securely to the client via `SGLANG_ADMIN_API_KEY` and add
`--profile --profile-steps 8` to a diagnostic run. Verify the capture includes
the relevant ranks, phase and device events. The default CPU/GPU activities
map to CPU/NPU via the torch_npu patch. Check the trace on the server,
including the output directory when client and worker use different hosts.
Preserve logs and clean up only processes started for the task.

| Observation | Next experiment |
| --- | --- |
| Host gaps or many short launches | Correlate dispatch with synchronization and [graph replay or fallback](../../ascend-feature-development/references/graph-workflow.md). Compare a captured bucket and its edge. |
| Compute or memory traffic dominates | Check shapes, layout conversions and HBM traffic. Benchmark one [operator change](../../ascend-kernel-develop/SKILL.md) with the caller's inputs. |
| Long collective waits | Align HCCL events across ranks. Compare arrival skew and transfer duration, then check which consumer actually waits. |
| Prefill stalls decode | Inspect queue time, batch mix and KV pressure. Vary chunking or concurrency independently under the same arrival pattern. |
| Memory growth | Compare live allocations after completion and cancellation. Use [OOM triage](model-debug.md) to distinguish capacity from retention. |

Test one hypothesis at a time. Check correctness again and repeat unprofiled
measurements. Report success counts, latency percentiles with units, throughput,
memory and run variation. Overlapping kernel durations cannot be summed into
wall time. Verify any microbenchmark gain at serving level.
