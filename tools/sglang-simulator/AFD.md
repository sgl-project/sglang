# AFD simulation

## Motivation

Simulate SGLang Attention–FFN disaggregation (AFD) on CPU directly on `main`
with zero edits to `python/sglang/srt/` or `launch_server.py`: lower
SGLang-specific multi-stage (`S >= 1`) AFD topologies (`f-side` and `direct`
routing, NIC contention, microbatch overlap, multi-model structures) into an
integer-nanosecond discrete event graph priced via cached live `aisimulate`
queries (`afd/pricing.py`) or explicit Schema1 cost ledgers, exposed natively
through `AFDTimePredictor` (`time_predictor/afd.py`) and standard `sim_config`
files (`examples/sim_configs/aisimulate_afd_silicon.json`).

## Specification

| Item | Current support |
| :--- | :--- |
| Model | Supported HF architecture families (`model_families.json`, configured via explicit `model_config` / `config.json`): `Qwen3MoeForCausalLM` (F-side & Direct), `GlmMoeDsaForCausalLM` / `Glm4MoeForCausalLM` (first-K dense prefix + A-side overlapped shared experts + optional per-layer `indexer_types`), and `DeepseekV4ForCausalLM` (MLA/DSA `compress_ratios`, `mhc_pre`/`mhc_post`, hash-routed prefix, shared experts) |
| Compute | `trtllm_mha`, `fa3`, `triton`, and `trtllm_dsa` attention backends; BF16 and FP8 compute/KV recipes resolved from `model_config` (`torch_dtype` / `quantization_config`) and optional deployment overrides (`gemm_recipe`, `ffn_recipe`, `kv_cache_dtype`, `ffn_hardware`) with fail-closed rejection of unsupported dtypes/quantizations; optional `lm_hidden_prepare` pre-gather cost key |
| F-side routing | Arbitrary `A` / `F` / `S >= 1` layouts driven by explicit `native_config` where `A >= F` and `A % F == 0`; route on F after gathering inputs, prefetching next-stage `A->F` receive for `S >= 2` |
| Direct routing | Arbitrary `A` / `F` / `S >= 1` layouts driven by explicit `native_config` and `model_config`, with parameterized `(alpha, beta)` transport costs and `shared_endpoint_nic` / `independent_links` NIC contention policies |
| Pricing | Cached live `aisimulate` pricing (`LiveAICPricer`) for standard MHA/GQA models across `trtllm_mha`/`fa3`/`triton` (`GenerationAttention`, `ContextAttention`, `GEMM`, `MoE`), explicit Schema1 cost ledgers (`exact`, `interpolation`, `formula`, or synthetic `fixture`; `world == 1` collectives allow `0 ns`), or synthetic `fixture_duration_ns` for offline CI |
| Serving integration | Single-process native `AFDTimePredictor` (`time_predictor/afd.py`) activated by adding a top-level `"afd"` block to a standard `aisimulate` `sim_config.json` (same convention as PD's `"kv_transfer_config"`), launched via ordinary `launch_server` in OFFLINE logical time; supports homogeneous steady decode, nonuniform-KV decode, arbitrary batch sizes, variable-length prefill, and chunked-prefill mixed batches |
| Unified output | Shared `step_summary` schema (`step_ms`, `per_device_tgs`, `critical_path`, `event_count`, `source_control`; opt-in `events`) emitted inline in native `iteration.jsonl["afd"]` alongside `request.jsonl` and `metrics.json` |

Missing costs or unsupported configurations fail loudly with no silent fallback.

| Boundary | Status |
| :--- | :--- |
| Live pricing scope | `LiveAICPricer` prices standard MHA/GQA models (`Qwen3MoeForCausalLM`) via public `aisimulate`; whole-attention MLA/DSA families (`GlmMoeDsaForCausalLM`, `DeepseekV4ForCausalLM`) use explicit Schema1 cost ledgers via `simulate()` |
| Unsupported | Auto negotiation, cross-iteration overlap, `qwen3_moe` + `trtllm_dsa`, BLOCKING mode, and combining AFD serving with PP/DP/CP/PD on the A process |
| Not validated | Capacity admission, numerical model output, dynamic HTTP serving accuracy (`service_accuracy_verified=False`), and multi-node NIC contention on public multi-GPU deployments |

## How it works

```mermaid
flowchart LR
    Cfg["sim_config.json (aisimulate + top-level afd)"] --> Pred["AFDTimePredictor (Single-Process Native Predictor)"]
    Pred --> Price["LiveAICPricer (Cached aisimulate) or Schema1 CostTable"]
    Pred --> Adapter["VirtualAFDAdapter (F-side / Direct, S >= 1)"]
    Price --> Coord["EventCoordinator (Integer-ns DAG + Resource Queues)"]
    Adapter --> Coord
    Coord --> Out["Native metrics.json + request.jsonl + iteration.jsonl (inline afd summary)"]
```

## Quick start

Install the simulator from the repository root (`[aisimulate]` enables live
operator pricing):

```bash
python3 -m pip install -e "tools/sglang-simulator[aisimulate]"
```

### 1. Native OFFLINE HTTP serving (standard `launch_server`)

Start from `examples/sim_configs/aisimulate_afd_silicon.json` (identical to
`aisimulate_silicon.json` plus a top-level `"afd"` topology block; add
`"fixture_duration_ns": 10000` under `"predictor"` for synthetic CPU runs
without `aisimulate`):

```bash
export CUDA_VISIBLE_DEVICES="" SGLANG_USE_CPU_ENGINE=1
export SGLANG_SIMULATOR_OUTPUT_MODE=OFFLINE
export SGLANG_SIMULATOR_OUTPUT_DIR=/tmp/afd-serving-out
python3 -m sglang_simulator.simulation.sglang.launch_server \
  --model-path /path/to/model --tokenizer-path /path/to/tokenizer \
  --sim-config-path tools/sglang-simulator/examples/sim_configs/aisimulate_afd_silicon.json \
  --port 30000 --disable-overlap-schedule
```

Drive traffic with `benchmark/simulator/server_traffic.py --simulator-mode offline`
and inspect `/tmp/afd-serving-out/{metrics.json,request.jsonl,iteration.jsonl}`
(each iteration record carries the inline `"afd"` `step_summary` with
`critical_path`; set `"write_events": true` under `"predictor"` to include full
event arrays).

### 2. Programmatic single-step steady-decode evaluation (Python API)

```python
import json
from pathlib import Path
from sglang_simulator.afd.modeling import create_adapter
from sglang_simulator.afd.pricing import LiveAICPricer
from sglang_simulator.afd.runner import simulate, step_summary

model_cfg = json.loads(Path("/path/to/model/config.json").read_text())
adapter = create_adapter("afd", routing="direct")
deployment = adapter.template_config(
    batch_size=128, effective_kv=8192, ffn_ranks=8, attention_ranks=8,
    stages=2, attention_backend="fa3", model_config=model_cfg,
)
pricer = LiveAICPricer.from_system("h200_sxm", backend_version="0.5.14")
result = simulate(pricer.build_cost_document(deployment, adapter), adapter=adapter)
print(json.dumps(step_summary(result), indent=2))
```

### 3. Run the CPU tests

```bash
PYTHONPATH=tools/sglang-simulator/src python3 -m pytest -q \
  tools/sglang-simulator/test/test_afd.py \
  tools/sglang-simulator/test/test_optional_aisimulate.py
```

## Reference benchmarks

**Minimal 1A1F/S2 showcase (Qwen3-30B-A3B BF16, 2×H20, FA3):**

| Effective KV / Batch | Measured (tok/s/GPU) | Simulated (tok/s/GPU) | Zero-fit Error | Measured Crit-Path | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 8,704 (mid) / 102<br>8,545 (nsys) / 102 | 853.52 (59.75 ms) | 823.11 (61.96 ms)<br>836.70 (60.95 ms) | −3.56%<br>−1.97% | 98.37% | Matches nsys trace (A-side FA3 52.40 ms / A compute 56.88 ms vs. simulated `fa3_decode` 57.19 ms; F hidden) |

> **Validation scope:** On this 1A1F/S2 operating point, `fa3_decode` accounts
> for 93.8% of the critical path (57.19 / 60.95 ms), F-side execution is hidden,
> and single-rank (`world == 1`) collectives are 0 ns. It validates single-node
> Attention lookup and `S=2` event-graph execution; multi-node NIC contention
> (`shared_endpoint_nic`) and multi-rank collective accuracy on public multi-GPU
> deployments remain to be validated in follow-up benchmarks.

To reproduce the 1A1F/S2 deployment graph on CPU, call `adapter.template_config`
with `batch_size=102`, `effective_kv=8704`, `ffn_ranks=1`, `attention_ranks=1`,
`stages=2`, `attention_backend="fa3"`, and the Qwen3-30B-A3B BF16 `config.json`,
populate the Schema1 cost document with `h20_sxm` operator latencies (`world == 1`
collectives = `0 ns`), and run `simulate(cost_doc, adapter=adapter)`.
