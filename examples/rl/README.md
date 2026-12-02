# RL weight synchronization examples

These runnable examples adapt the workflow in [vLLM examples/rl](https://github.com/vllm-project/vllm/tree/main/examples/rl) to SGLang's native APIs. They demonstrate the rollout/weight-update boundary used by RL trainers, not a complete PPO/GRPO algorithm or a reward-learning benchmark.

| Entry point | GPU layout | Weight transport |
| --- | --- | --- |
| `rlhf_http_nccl.py` | TP inference workers on visible GPUs `0..TP-1`, HF on GPU `TP` | NCCL broadcast, HTTP metadata |
| `rlhf_http_ipc.py` | HF and TP=1 inference share visible GPU 0 | CUDA IPC handles, HTTP metadata |

Use a current SGLang community image (`lmsysorg/sglang`) with PyTorch, Transformers and requests. The server and trainer must use the same Python environment. Run from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/rlhf_http_nccl.py --report nccl-report.json
CUDA_VISIBLE_DEVICES=0 python examples/rl/rlhf_http_ipc.py --report ipc-report.json
# Tensor-parallel inference:
CUDA_VISIBLE_DEVICES=0,1,2 python examples/rl/rlhf_http_nccl.py --tp 2 --report nccl-tp2-report.json
```

The default model is `Qwen/Qwen2.5-0.5B-Instruct`. Use `--model /path/to/checkpoint` for offline use. The scripts choose an available HTTP port; override with `--port`. `--timeout` bounds startup, HTTP requests and NCCL rendezvous/collectives. Ports are allocated optimistically, so a concurrent process can still claim one before the server binds.

Each example starts its own loopback-only server with dummy BF16 weights, generates, loads HF weights, pauses generation with `retract`, transfers deduplicated named parameters, flushes stale KV caches, and resumes generation. Recent SGLang versions additionally bracket the transfer with `begin_weight_update`/`end_weight_update`. On transfer failure the owned server is terminated; partially updated weights are never resumed. IPC tensors stay alive until the synchronous HTTP update finishes. NCCL's HTTP receive and trainer broadcast run concurrently to avoid collective deadlocks.

Verification compares every generated greedy token ID after synchronization with
an independent SGLang reload of the original safetensors checkpoint. A mismatch
fails the run. The report also includes independent HF greedy forward passes and
`matches_hf`; this diagnostic can differ because of BF16 kernels (even near-tied
tokens can change). `matches_disk_reference` is the same-backend acceptance check.
Before/after readable text alone is not proof of correct synchronization. This
implementation uses unquantized BF16, no speculative decoding, and single-node
transfer. IPC is TP=1 only. A single prompt is a smoke test, not exhaustive proof
that every parameter was transferred correctly.

An ephemeral API/admin key protects the locally owned server. IPC deserialization must only accept trusted trainer data. Servers and process groups owned by the example are cleaned up. The examples do not attach to an existing serving process.

The source inspiration is Apache-2.0 licensed vLLM; this implementation uses SGLang APIs directly and does not import vLLM.

## Additional workflows

See [COVERAGE.md](COVERAGE.md) for the complete pinned vLLM reference inventory,
implementation differences, and remaining backend gaps. Examples are not all
complete merely because their filenames exist.

```bash
# Local, offline Engine examples:
python examples/rl/skip_loading_weights_in_engine_init.py --model /path/to/checkpoint
python examples/rl/pause_resume/pause_resume_offline.py --model /path/to/checkpoint
python examples/rl/pause_resume/data_parallel_pause_resume.py --model /path/to/checkpoint --dp 2
python examples/rl/batch_invariance/reproducibility_offline.py --model /path/to/checkpoint
# An owned HTTP server, asynchronous rollout, then a weight update:
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/rlhf_async_new_apis.py --model /path/to/checkpoint
# Two trainer processes, each sends a disjoint parameter set, with TP1 inference:
CUDA_VISIBLE_DEVICES=0,1,2 python examples/rl/rlhf_nccl_multi_source.py --model /path/to/checkpoint
```

The runtime examples use deterministic inference for batch invariance and dummy
reload checks. Batch invariance tests fixed-seed top-p sampling across singleton,
batched, and reversed-order requests. Pause tests use `in_place`, deliberately
leave requests active, check that tokens stop after transport drains, and verify
that every routed DP rank completes after resume. The DP example uses the Python
Engine; it is not an external HTTP client like the vLLM reference.

Standalone trainers never import SGLang (an import hook enforces this). They talk
to an externally managed, trusted, loopback SGLang server. Set `SGLANG_API_KEY`
in the trainer environment to match the server's API/admin authentication. For
plain IPC, inference TP1 and trainer must share GPU0 with identical visible-device
mappings. For NCCL, set `--device` to a separate trainer GPU and `--tp` to the
inference world size. For example:

```bash
python examples/rl/rlhf_http_ipc_no_sglang.py --checkpoint /path/to/checkpoint --url http://127.0.0.1:30000
python examples/rl/rlhf_http_nccl_no_sglang.py --checkpoint /path/to/checkpoint --device 2 --tp 2
# Two FSDP trainer ranks on visible GPUs 1,2; external inference on GPU0:
torchrun --standalone --nproc-per-node=2 examples/rl/rlhf_nccl_fsdp_ep.py --checkpoint /path/to/checkpoint --device 1 --tp 1
# Two FSDP ranks colocated with a TP2 external server, same visible GPUs 0,1:
torchrun --standalone --nproc-per-node=2 examples/rl/rlhf_ipc_fsdp_ep.py --checkpoint /path/to/checkpoint --device 0 --tp 2
```

FSDP materializes full tensors collectively; NCCL sends from rank zero, whereas
IPC gathers one handle per inference rank and keeps every tensor alive through
HTTP completion. `checkpoint_source.py` also expands fused MoE expert tensors
into checkpoint names. EP correctness needs an actual MoE checkpoint and matching
EP inference configuration. Dense Qwen2.5 tests cannot establish EP correctness.
FSDP examples assume a Transformers model exposing `model.layers` and use full
checkpoint loads before sharding; they are not memory-optimal production trainers.
Neither FSDP path implements M2N or sharded-RDT semantics.

Standalone JSON reports establish transport completion only; the owned-server
validation harness additionally compares generated token IDs with disk-loaded
weights. Failed transfers leave the externally managed server paused; discard or
reload its weights before serving again. Do not retry the last source of a failed
multi-source update in isolation.

## DeepSeek-V2-Lite-Chat MoE validation

The pinned SGLang 0.5.23 runtime has also been tested with a local BF16
DeepSeek-V2-Lite-Chat checkpoint and `--tp 2 --ep 2` on A100 80GB GPUs:

- Deterministic routed-expert capture: three prompts, identical repeated outputs
  and routes, 26 MoE layers, six distinct experts per token/layer, IDs 0..63.
- HF -> NCCL, two-rank FSDP2 -> NCCL, and two-rank FSDP2 -> IPC: all 16 generated
  greedy token IDs matched both the same-backend disk reload and HF reference.
- All 5291 converted checkpoint parameter names and shapes matched the original
  safetensors headers. FSDP trainer reports confirm world size two.

Use `--deterministic` for the HTTP harness with TP>1. SGLang pins
`NCCL_ALGO=allreduce:tree` and both NCCL channel counts in deterministic mode;
trainer ranks MUST use matching values before creating any NCCL communicator.
The owned-server harness propagates the installed runtime's
`SGLANG_DETERMINISTIC_NCCL_NCHANNELS` setting. An independently launched trainer
must receive the same environment as its server. The first MoE run exposed a
channel-setting mismatch; matching these settings resolved the NCCL truncation
error. Routed-expert replay also required deterministic inference.

The HF producer converts fused experts to checkpoint names, makes tensors
contiguous, and sends individual parameters to bound receiver memory. External
FSDP tests release the extra HF reference model before launching trainer ranks
so colocated IPC does not hold three full model copies. These are smoke checks,
not training convergence tests or optimized transfer benchmarks.
