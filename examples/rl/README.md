# SGLang RL Examples

This directory demonstrates weight synchronization, generation pause and resume, batch reproducibility, and MoE routing checks for RL workflows. The examples load an existing checkpoint, transfer trainer parameters to SGLang, and validate the resulting behavior. They do not include reward computation, losses, optimizer steps, or a complete PPO/GRPO training loop.

For the design proposal and planned verl integration work, see the [RFC](RFC.md) and [roadmap](ROADMAP.md).

## Prerequisites

Run the following commands in Linux Bash from the **SGLang repository root**. You need NVIDIA GPUs, a working CUDA/NCCL installation, and compatible versions of SGLang, PyTorch, Transformers, safetensors, requests, and NumPy. The FSDP examples require PyTorch FSDP2 with `fully_shard` support.

The validated environment used `lmsysorg/sglang:v0.5.23-runtime`: Python 3.12.16, SGLang 0.5.23, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 5.19.0, and A100 80GB GPUs. Validation used the SGLang installation included in the image. Checking out this branch does not replace the SGLang package installed in your Python environment. Recheck internal API compatibility when changing versions.

Prepare complete local model directories containing the configuration, tokenizer, `*.safetensors` files, and shard index where applicable. Then set:

```bash
export MODEL=/path/to/Qwen2.5-7B-Instruct
export MOE_MODEL=/path/to/DeepSeek-V2-Lite-Chat
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p reports
```

All commands explicitly use local paths and require no model downloads. When using containers, mount checkpoints as read-only and the report directory as writable. `MODEL` and `MOE_MODEL` must point to paths visible to the processes that use them.

GPU indices refer to devices after `CUDA_VISIBLE_DEVICES` remapping. For example, with `CUDA_VISIBLE_DEVICES=4,5,6`, script GPU indices 0, 1, and 2 correspond to physical GPUs 4, 5, and 6. The GPU counts below describe the required topology; memory requirements depend on the model and colocated processes. Standard HTTP examples hold a complete BF16 model on the trainer GPU. The FSDP examples also load the complete model before sharding, so the final shard size does not describe peak startup memory.

## Example Index

| Example | Purpose | Server lifecycle | Example GPU layout |
| --- | --- | --- | --- |
| [rlhf_http_nccl.py](rlhf_http_nccl.py) | Transfer a complete model through NCCL | Starts and shuts down its own server | TP=1: inference on 0, trainer on 1 |
| [rlhf_http_ipc.py](rlhf_http_ipc.py) | Transfer weights through CUDA IPC between colocated processes | Starts and shuts down its own server | TP=1: inference and trainer share 0 |
| [rlhf_async_new_apis.py](rlhf_async_new_apis.py) | Pause, update, and resume during streaming generation | Starts and shuts down its own server | Default NCCL: inference on 0, trainer on 1 |
| [rlhf_http_nccl_no_sglang.py](rlhf_http_nccl_no_sglang.py) | Run an independent NCCL trainer without importing SGLang | Connects to an existing HTTP server | TP=1: inference on 0, trainer on 1 |
| [rlhf_http_ipc_no_sglang.py](rlhf_http_ipc_no_sglang.py) | Run an independent IPC trainer without importing SGLang | Connects to an existing HTTP server | TP=1: inference and trainer share 0 |
| [rlhf_nccl_multi_source.py](rlhf_nccl_multi_source.py) | Combine disjoint parameter sets from two sources in one update | Starts and shuts down its own server | TP=1: inference on 0, sources on 1 and 2 |
| [rlhf_nccl_fsdp_ep.py](rlhf_nccl_fsdp_ep.py) | Transfer FSDP2 parameters to a TP/EP inference server | Connects to an existing HTTP server | TP=2: inference on 0 and 1, trainers on 2 and 3 |
| [rlhf_ipc_fsdp_ep.py](rlhf_ipc_fsdp_ep.py) | Transfer FSDP2 parameters to a colocated TP/EP server | Connects to an existing HTTP server | TP=2: inference and trainers share 0 and 1 |
| [skip_loading_weights_in_engine_init.py](skip_loading_weights_in_engine_init.py) | Initialize with dummy weights, then load a checkpoint | Creates and shuts down an Engine | 1 GPU by default |
| [batch_invariance/reproducibility_offline.py](batch_invariance/reproducibility_offline.py) | Check sampling consistency across batch sizes and orders | Creates and shuts down an Engine | 1 GPU by default |
| [pause_resume/pause_resume_offline.py](pause_resume/pause_resume_offline.py) | Check pause and resume for one replica | Creates and shuts down an Engine | 1 GPU by default |
| [pause_resume/data_parallel_pause_resume.py](pause_resume/data_parallel_pause_resume.py) | Check pause and resume across DP replicas | Creates and shuts down an Engine | TP=1, DP=2: 2 GPUs |
| [routed_experts_e2e.py](routed_experts_e2e.py) | Check MoE expert IDs and repeatability | Creates and shuts down an Engine | DeepSeek example, TP=2, EP=2: 2 GPUs |

## 1. NCCL Weight Synchronization

Use this example when training and inference run on separate GPUs. HTTP carries parameter names, shapes, dtypes, and update control messages; NCCL transfers the tensors.

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/rlhf_http_nccl.py \
  --model "$MODEL" --tp 1 --deterministic \
  --report reports/http-nccl.json
```

The script starts an HTTP server with dummy weights and records its initial output. It loads the trainer model and creates an update communication group containing the trainer rank and all inference TP ranks. It then pauses generation, broadcasts parameters one at a time, completes the update, and resumes generation. With the same input, it compares the updated output against both a Hugging Face (HF) forward pass and SGLang output after reloading the same checkpoint from disk.

This requires `TP + 1` GPUs: the first `TP` GPUs serve inference, and GPU `TP` holds the trainer model. For MoE:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python examples/rl/rlhf_http_nccl.py \
  --model "$MOE_MODEL" --tp 2 --ep 2 --deterministic \
  --timeout 1200 --report reports/moe-http-nccl.json
```

The acceptance criterion is `matches_disk_reference: true`, which compares the complete `output_ids` sequences. `matches_hf` is an additional diagnostic: different BF16 kernels can produce different greedy tokens in HF and SGLang, so this field alone does not establish a transfer failure. `sync_seconds` includes update control overhead and is not a measurement of raw NCCL bandwidth.

## 2. CUDA IPC Weight Synchronization

Use this example when training and inference run in separate processes on the same GPU. The sender retains CUDA tensors, and the receiver accesses their memory through serialized IPC handles.

```bash
CUDA_VISIBLE_DEVICES=0 python examples/rl/rlhf_http_ipc.py \
  --model "$MODEL" --tp 1 --deterministic \
  --report reports/http-ipc.json
```

The workflow and numerical checks match the NCCL example, but weights are submitted through `/update_weights_from_tensor`. This entry point supports only `TP=1`. The trainer model, inference model, KV cache, and temporary tensors compete for GPU memory; having one visible GPU does not guarantee that the models fit together. IPC requires the same host and consistent GPU mappings. It cannot be used directly for cross-host transfers.

## 3. Asynchronous Weight Updates During Generation

This example exercises pause, weight update, and resume while an existing streaming request is still active.

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/rlhf_async_new_apis.py \
  --model "$MODEL" --deterministic \
  --report reports/async-update.json
```

The script starts a streaming request for 256 tokens. After receiving at least 5 tokens, it verifies that the request is still running, pauses generation in `retract` mode, synchronizes weights, and resumes. Retracted requests recompute the corresponding KV state when they resume.

The streaming request must finish with 256 tokens, and a **new request after the update** must satisfy `matches_disk_reference: true`. The report retains streaming responses in `async_rollout_events`. This check does not establish token-by-token equivalence between a stream spanning an update and any single fixed model version. RL integrations still need to track the policy version associated with each rollout. `--max-new-tokens` controls the reference output length, not the 256-token streaming request.

## 4. Standalone NCCL Trainer

`rlhf_http_nccl_no_sglang.py` connects to an existing server without starting or shutting it down. An import hook rejects `sglang` imports in the trainer process, which uses PyTorch, requests, and safetensors for synchronization. The inference server still requires SGLang.

First start a server with **TP=1, EP=1, on GPU 0**, following the external server setup below. In another terminal, run:

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/rlhf_http_nccl_no_sglang.py \
  --checkpoint "$MODEL" --url http://127.0.0.1:30000 \
  --tp 1 --device 1 --report reports/standalone-nccl.json
```

The trainer reads and sends parameters one safetensors shard at a time, then flushes the cache and resumes generation. The report should contain `transfer_completed: true`, `sglang_imported: false`, and a nonzero `parameter_count`.

This report confirms that the transfer workflow completed; it does not compare generated outputs. For numerical validation, use the complete workflow in Section 1 or the standalone trainer validation snippet below. NCCL rendezvous uses loopback, so this example requires the trainer and server to run on the same host with mutually reachable network endpoints. Changing `--url` to a remote address is not sufficient for multi-host operation.

## 5. Standalone IPC Trainer

This example also connects to an existing server and blocks SGLang imports in the trainer process. It supports colocated training and inference with separate Python environments on the same host.

Start an external server with **TP=1, EP=1, on GPU 0**, then run:

```bash
CUDA_VISIBLE_DEVICES=0 python examples/rl/rlhf_http_ipc_no_sglang.py \
  --checkpoint "$MODEL" --url http://127.0.0.1:30000 \
  --tp 1 --device 0 --report reports/standalone-ipc.json
```

Both the server and trainer use `CUDA_VISIBLE_DEVICES=0`. Parameters are submitted through `/update_weights_from_tensor`, and the trainer keeps source tensors alive until each request completes. This entry point supports only `TP=1`. Report fields and numerical validation requirements are the same as in Section 4.

## 6. NCCL Synchronization from Multiple Sources

This example combines parameters from independent sources into one complete model update. Two trainer subprocesses divide parameters by alternating indices in a deterministic ordering of checkpoint shards and parameter names. Each sends only its assigned parameters.

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python examples/rl/rlhf_nccl_multi_source.py \
  --model "$MODEL" --tp 1 --deterministic \
  --report reports/multi-source.json
```

This requires `TP + 2` GPUs, with the two sources on GPUs `TP` and `TP+1`. The sources run sequentially, each establishing a short-lived NCCL update group within a shared begin/end update session. They divide ownership of the parameter set; they do not average two complete models or write to the same parameter concurrently.

In addition to `multi-source.json`, the script writes `multi-source.json.trainer-0.json` and `multi-source.json.trainer-1.json`. The coordinator verifies that the two `parameter_names` sets are disjoint and that their union equals the expected parameter set. It then compares the updated output with the disk reference. Running only one source does not complete the update.

## 7. FSDP2 to TP/EP Inference through NCCL

This example materializes FSDP2 parameters and transfers them to SGLang. Every trainer rank participates in full-tensor all-gathers; only rank 0 broadcasts the resulting tensors to inference TP ranks through NCCL. `checkpoint_source.py` restores supported fused expert parameters to the per-expert names used by the checkpoint.

Start an external **DeepSeek-V2-Lite-Chat server with TP=2, EP=2, on GPUs 0 and 1**, following the setup below. Then run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=2 \
  examples/rl/rlhf_nccl_fsdp_ep.py \
  --checkpoint "$MOE_MODEL" --url http://127.0.0.1:30000 \
  --tp 2 --device 2 --timeout 1200 --report reports/fsdp-nccl.json
```

`--device 2` selects the first trainer rank's CUDA device; the two ranks use GPUs 2 and 3. `--tp 2` describes the inference TP size, while `torchrun` determines the trainer world size. Configure EP on the server; the trainer script does not accept `--ep`.

Expect `fsdp_world_size: 2`, `transfer_completed: true`, and `sglang_imported: false`. Also check the parameter inventory and generated outputs. Using a dense checkpoint with server EP=1 exercises the FSDP/NCCL path but does not validate MoE expert loading.

The implementation assumes a `model.model.layers` structure, loads the complete model before sharding, and materializes each full parameter for transfer. It demonstrates FSDP2 integration with the inference server without implementing direct mappings from training shards to inference shards.

## 8. FSDP2 to TP/EP Inference through CUDA IPC

This example colocates FSDP2 training and inference on the same GPUs. Each trainer rank materializes parameters on its own GPU. Rank 0 gathers IPC handles and submits one payload per inference TP rank in rank order. A barrier keeps source tensors alive until the receiver has finished accessing them.

Start an external **DeepSeek-V2-Lite-Chat server with TP=2, EP=2, on GPUs 0 and 1**, then run:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/rl/rlhf_ipc_fsdp_ep.py \
  --checkpoint "$MOE_MODEL" --url http://127.0.0.1:30000 \
  --tp 2 --device 0 --timeout 1200 --report reports/fsdp-ipc.json
```

This path requires **trainer world size to equal inference TP**, with identical GPU mappings in both environments. Both server and trainer use `CUDA_VISIBLE_DEVICES=0,1` in this example. Unlike the ordinary IPC entry points, this FSDP entry point supports the corresponding multi-GPU TP configuration.

Use the report checks from Section 7. Account for memory peaks during complete model loading and parameter all-gathers; colocation increases per-GPU memory use. EP is still configured only on the inference server.

### External Server Setup for Examples 4, 5, 7, and 8

Set the same model paths and authentication key in each server and trainer terminal. The trainer reads `SGLANG_API_KEY`; the commands below also pass it explicitly to the server's regular and administrative APIs:

```bash
export SGLANG_API_KEY='replace-with-your-local-test-key'
```

For a single-GPU dense server, leave this process running in the foreground:

```bash
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server \
  --model-path "$MODEL" --host 127.0.0.1 --port 30000 \
  --tp-size 1 --ep-size 1 --dtype bfloat16 --load-format dummy \
  --context-length 512 --mem-fraction-static 0.35 \
  --attention-backend triton --disable-cuda-graph \
  --enable-deterministic-inference \
  --api-key "$SGLANG_API_KEY" --admin-api-key "$SGLANG_API_KEY"
```

For the two-GPU MoE server, first apply these settings in **both the server and trainer terminals**. They keep NCCL settings consistent between deterministic TP inference and the weight update group:

```bash
export SGLANG_DETERMINISTIC_NCCL_NCHANNELS=8
export NCCL_ALGO=allreduce:tree
export NCCL_MIN_NCHANNELS=8
export NCCL_MAX_NCHANNELS=8
export NCCL_CUMEM_ENABLE=0
export NCCL_NVLS_ENABLE=0
```

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m sglang.launch_server \
  --model-path "$MOE_MODEL" --host 127.0.0.1 --port 30000 \
  --tp-size 2 --ep-size 2 --dtype bfloat16 --load-format dummy \
  --context-length 512 --mem-fraction-static 0.35 \
  --attention-backend triton --disable-cuda-graph \
  --enable-deterministic-inference \
  --api-key "$SGLANG_API_KEY" --admin-api-key "$SGLANG_API_KEY"
```

Start only one of these servers at a time. Wait for `/health` to succeed before running a trainer:

```bash
curl --fail -H "Authorization: Bearer $SGLANG_API_KEY" \
  http://127.0.0.1:30000/health
```

Use the same checkpoint on both sides, with compatible model architecture and dtype, and make the trainer's `--tp` match the server's TP size. Passing `--tp` to the trainer does not reconfigure a running server. Standalone trainers require `/begin_weight_update` and `/end_weight_update`; check `/openapi.json` when using an older server version.

The server remains running after a successful transfer. Shut it down from the terminal that started it when finished. A failed update can leave generation paused or weights partially updated. Fully reload the checkpoint or restart the server before serving requests again.

### Numerical Validation for Standalone Trainers

Standalone trainer reports do not compare output tokens. After a successful transfer, use this snippet to compare the updated model with a disk reload. Set `CHECKPOINT` to the model path used by the server; that path must also be visible to the server process.

```bash
export CHECKPOINT="$MOE_MODEL"  # Use "$MODEL" for the dense server.
python - <<'PY'
import json
import os
import requests
from transformers import AutoTokenizer

checkpoint = os.environ["CHECKPOINT"]
session = requests.Session()
session.trust_env = False
session.headers["Authorization"] = "Bearer " + os.environ["SGLANG_API_KEY"]
url = "http://127.0.0.1:30000"
tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
payload = {
    "input_ids": tokenizer.encode("The capital of France is"),
    "sampling_params": {"temperature": 0, "max_new_tokens": 16, "ignore_eos": True},
}

def post(path, body):
    response = session.post(url + path, json=body, timeout=1200)
    response.raise_for_status()
    result = response.json()
    if isinstance(result, dict) and result.get("success") is False:
        raise RuntimeError(result)
    return result

after = post("/generate", payload)
post("/update_weights_from_disk", {"model_path": checkpoint, "load_format": "safetensors"})
reference = post("/generate", payload)
result = {
    "after": after,
    "disk_reference": reference,
    "matches_disk_reference": after["output_ids"] == reference["output_ids"],
}
with open("reports/standalone-generation-check.json", "w") as output:
    json.dump(result, output, indent=2)
assert result["matches_disk_reference"], "Transferred weights differ from disk reference"
PY
```

This check reloads the original checkpoint into the server. Run it on a test server with no other requests. It is a smoke check for a fixed prompt, not proof of equivalence across all parameters, inputs, and sampling settings. Each invocation overwrites the same report; change the filename to retain results from multiple runs.

## 9. Skipping Weight Loading during Engine Initialization

Use this example for workflows that create an inference Engine before training weights become available.

```bash
CUDA_VISIBLE_DEVICES=0 python examples/rl/skip_loading_weights_in_engine_init.py \
  --model "$MODEL" --report reports/dummy-init.json
```

The Engine initializes with `load_format="dummy"` and generates outputs for three fixed prompts. It then loads real weights from the same checkpoint twice, generating outputs after each load. The check requires the dummy output to differ from the first real-weight output and both real-weight outputs to have identical tokens.

The report has `mode: "dummy"`, includes `before`, `after`, and `reference`, and records `passed: true` on success. Only the initial checkpoint weight read is skipped. Model configuration, tokenizer files, and inference memory are still required; dummy outputs do not represent the model's capabilities.

## 10. Reproducibility across Batch Sizes and Orders

This example checks whether the same requests produce identical sampled tokens under different batching arrangements.

```bash
CUDA_VISIBLE_DEVICES=0 python examples/rl/batch_invariance/reproducibility_offline.py \
  --model "$MODEL" --report reports/batch-invariance.json
```

For three fixed prompts, the script generates individually, in a single batch, and in a reversed batch. It restores the reversed results to the original order before comparison. Each request generates 16 tokens with `sampling_seed=42`, `temperature=0.8`, and `top_p=0.95`. Deterministic inference is enabled, and the radix cache is disabled.

Passing requires `singles == batch == reverse` and `passed: true`. This is a fixed-seed sampling check; it does not establish reproducibility across every model, device, kernel, or parallel configuration.

## 11. Pause and Resume for a Single Replica

This example checks that tokens stop advancing during a pause and that the same request completes after resuming.

```bash
CUDA_VISIBLE_DEVICES=0 python examples/rl/pause_resume/pause_resume_offline.py \
  --model "$MODEL" --pause-seconds 2 --report reports/pause-resume.json
```

The script starts a 256-token streaming request in an offline Engine. After receiving at least 5 tokens, it pauses in `in_place` mode. It allows 0.3 seconds for in-flight messages to drain, then checks that no new token events arrive during the requested pause interval. After resuming, the request must finish with 256 tokens and include token events recorded after the resume time.

The report includes `token_timestamps`, the measured `pause_seconds`, `all_ranks_resumed: true`, and `passed: true`. Timestamps come from a monotonic clock and describe event ordering, not wall-clock dates. This example does not update weights; see Section 3 for KV handling during weight updates.

## 12. Pause and Resume across Data-Parallel Replicas

This example checks that every DP replica receives pause and resume control. It uses the Python Engine rather than connecting to an external HTTP server.

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/pause_resume/data_parallel_pause_resume.py \
  --model "$MODEL" --tp 1 --dp 2 --pause-seconds 2 \
  --report reports/dp-pause-resume.json
```

Each DP rank receives an explicitly routed streaming request. The script waits until every rank has produced at least 5 tokens before pausing. For each rank, it checks that tokens stop advancing during the pause, resume afterward, and reach a final count of 256. The report follows Section 11, with one entry in `token_timestamps` per rank.

The default is `DP=2`. In the ordinary DP layout, each replica has its own TP group, requiring `DP * TP` GPUs. The command above uses two single-GPU replicas. This checks control behavior, not equality of generated content across ranks, and does not cover other layouts such as DP attention.

## 13. MoE Expert Routing Checks

This example checks the validity of expert IDs returned by SGLang and the repeatability of tokens and routes for identical inputs. It requires a real MoE checkpoint; dense models are rejected before Engine startup.

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/routed_experts_e2e.py \
  --model "$MOE_MODEL" --tp 2 --ep 2 --report reports/routed-experts.json
```

The script enables `enable_return_routed_experts` and deterministic inference, generates 16 tokens for each of three prompts, clears the cache, and repeats. It decodes `meta_info.routed_experts` from Base64 into an `int32` array. The arrays must be nonempty, expert IDs must be in `[0, num_experts)`, and both the expert arrays and `output_ids` must match across runs.

The report has `mode: "routed"`, retains both raw responses as `first` and `second`, and records `passed: true` on success. The model configuration must expose `num_experts` or `n_routed_experts`. The backend determines which tokens have captured routing information; do not assume a one-to-one mapping to all output tokens. The script checks validity and repeatability. It does not implement routing-based training or automatically check that each token's top-k expert IDs are distinct.

## Argument Reference

### Entry Points That Start an HTTP Server

These arguments apply to Sections 1, 2, 3, and 6, as well as the directly executable shared entry point `rlhf_http.py`.

| Argument | Default | Description |
| --- | --- | --- |
| `--model` | `Qwen/Qwen2.5-0.5B-Instruct` | Model path; explicitly supply a local directory for offline runs |
| `--transport` | Selected by entry point | `nccl` or `ipc`; use the entry point and default transport shown in each section |
| `--tp` / `--ep` | `1` / `1` | Inference parallel sizes; EP must be positive and divide TP |
| `--port` | `0` | Select a free loopback port, or use the supplied nonzero port |
| `--deterministic` | Disabled | Enable deterministic inference; also configure trainer NCCL settings when TP>1 |
| `--timeout` | `600` | Timeout in seconds for operations such as startup, HTTP requests, and managed trainer subprocesses; not a total run deadline |
| `--max-new-tokens` | `16` | Output length for new requests and reference generation; allowed range: 1-384 |
| `--report` | `rlhf-report.json` | Report path; its parent directory must exist |

For example, `python examples/rl/rlhf_http.py --transport nccl --model "$MODEL"` is equivalent to the standard NCCL entry point. Managed servers use BF16, a context length of 512, a static memory fraction of 0.35, Triton attention, and disabled CUDA graphs. Change the shared orchestration code to adjust these settings; the example CLI does not forward arbitrary server arguments.

### Trainer Entry Points for Existing Servers

These arguments apply to Sections 4, 5, 7, and 8. FSDP wrappers append `--fsdp` automatically.

| Argument | Default | Description |
| --- | --- | --- |
| `--checkpoint` | Required | Local safetensors checkpoint directory |
| `--url` | `http://127.0.0.1:30000` | Running SGLang HTTP server |
| `--tp` | `1` | Existing server's TP size |
| `--device` | `0` | Trainer GPU index, or the first trainer rank's GPU index for FSDP |
| `--timeout` | `600` | HTTP and distributed communication timeout in seconds |
| `--report` | `standalone-nccl.json` or `standalone-ipc.json` | Transfer report written by rank 0 |
| `--source-index` / `--source-count` | `0` / `1` | Parameter ownership for multiple sources; FSDP requires source-count=1 |
| `--fsdp` | Disabled | Internal flag requiring a torchrun environment |

These entry points do not accept `--model`, `--ep`, `--deterministic`, or `--max-new-tokens`. The standalone NCCL trainer uses private PyTorch process-group APIs and requires compatibility checks after PyTorch upgrades.

### Offline Engine Entry Points

These arguments apply to Sections 9-13.

| Argument | Default | Description |
| --- | --- | --- |
| `--model` | Required | Local model path |
| `--tp` / `--ep` | `1` / `1` | Inference TP/EP; EP must be positive and divide TP |
| `--dp` | `2` for DP pause, otherwise `1` | Number of data-parallel replicas |
| `--pause-seconds` | `2` | Pause check duration; must be positive and is unused by other modes |
| `--report` | `<mode>.json` | Mode is dummy, batch, pause, dp_pause, or routed |

The Engine uses BF16, a context length of 512, a static memory fraction of 0.35, and Triton attention, with CUDA graphs and the radix cache disabled. Deterministic inference is enabled for dummy, batch, and routed modes. Pause checks wait at most 60 seconds to reach the pause threshold and 120 seconds for requests to finish after resuming. These entry points have no `--timeout` argument.

## Reports and Troubleshooting

| Symptom | What to check |
| --- | --- |
| `matches_disk_reference: false` | Checkpoint identity, parameter names/shapes and coverage, TP/EP, and deterministic settings; retain after and disk_reference token IDs |
| Only `matches_hf: false` | Check whether the disk reference passes, then investigate BF16 differences between HF and the inference backend |
| HTTP 401/403 | Whether trainer `SGLANG_API_KEY` matches the server's administrative key |
| HTTP 404 for begin/end update | Server version and availability of the required management endpoints in `/openapi.json` |
| NCCL timeout or message size error | GPU allocation, rank/world size, server health, network reachability, and matching NCCL algorithms/channel counts for deterministic TP |
| IPC handle or device error | Same-host operation, identical GPU mappings, tensor lifetime, and equality of FSDP world size and inference TP |
| CUDA OOM | Colocated complete models, FSDP loading/all-gather peaks, and memory used by other processes |
| Request already finished when checking pause | Requests must remain active until pause is exercised; inspect generation speed and token event timing |
| No report produced | Argument parsing, model loading, or Engine startup may have failed before reporting; inspect exit status and logs |

Managed HTTP examples write reports after numerical checks; startup or transfer failures may leave no report. Once Engine examples enter their test phase, they write `passed` on exit and include `error` on failure. Standalone trainers write reports only after successful transfers. Do not run these examples with `python -O`, because some acceptance checks use Python `assert` statements.

## Validation Coverage

| Model | Validated paths | Observed results |
| --- | --- | --- |
| Qwen2.5-7B-Instruct | NCCL, IPC, asynchronous updates, standalone trainers, multiple sources, FSDP transfers, dummy initialization, batching, single-replica and DP pause | Smoke checks passed; transfer checks matched the SGLang disk-load reference, with differences in some HF token comparisons |
| DeepSeek-V2-Lite-Chat, TP=2, EP=2 | Standard NCCL, FSDP2 NCCL, FSDP2 IPC | All three paths matched HF and SGLang disk-reference outputs for 16 greedy tokens; 5291 checkpoint parameter names and shapes were checked |
| DeepSeek-V2-Lite-Chat, TP=2, EP=2 | Routed experts | Repeated runs matched output tokens and expert arrays, with expert IDs in the range 0-63 |

These results describe the GPU validation performed for the examples. They do not imply that every example has been run with MoE models, and they are not throughput benchmarks or evidence of training convergence.

## Shared Implementation Files

| File | Responsibility |
| --- | --- |
| [rlhf_http.py](rlhf_http.py) | Managed HTTP server, weight update orchestration, HF/disk references, reports, and process cleanup; also directly executable |
| [standalone_trainer.py](standalone_trainer.py) | Trainer for an external server, parameter ownership, FSDP2, and NCCL/IPC transfers; called by wrapper scripts |
| [checkpoint_source.py](checkpoint_source.py) | Materialize FSDP parameters and expand supported fused gate/up/down expert tensors into checkpoint names |
| [runtime_examples.py](runtime_examples.py) | Create an Engine and implement dummy, batch, pause, dp_pause, and routed modes; called by wrapper scripts |

When extending an example, identify whether the change belongs in server orchestration, trainer parameter sourcing, or Engine behavior, then update the corresponding shared implementation. Wrapper entry points select the mode; shared modules implement the checks.
