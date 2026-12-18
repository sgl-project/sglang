---
title: "Hy3"
metatags:
  description: "Deploy Hy3 model with SGLang on Ascend NPUs, including single-node deployment and speculative decoding."
---

## Introduction

Hy3 is a 295B-parameter Mixture-of-Experts (MoE) model with 21B active parameters and 3.8B MTP layer
parameters, developed by the Tencent Hy Team. It features 192 experts with top-8 activation per token, GQA attention
(64 heads, 8 KV heads, head dim 128), and a 256K context length. The model supports built-in reasoning via
`reasoning_effort`, tool calling, and multi-token prediction (MTP) for speculative decoding. Hy3 significantly
outperforms similar-size models and rivals flagship open-source models with 2–5× the parameters, with notable
improvements in agentic workflows, long-context tasks, and production reliability.

This document demonstrates the deployment of Hy3 on Ascend NPUs using SGLang, including single-node deployment and
speculative decoding.

## Supported features

| Feature                  | Example usage                                                                                                                          |
|--------------------------|----------------------------------------------------------------------------------------------------------------------------------------|
| Tensor Parallelism       | `--tp-size 16`                                                                                                                         |
| NPU Graph                | enabled by default; disable with `--disable-decode-cuda-graph --disable-prefill-cuda-graph`;<br/>control range via `--cuda-graph-bs-decode`; e.g. `--cuda-graph-bs-decode 4 8 16 20 24 28 32 36 40` |
| Speculative Decoding     | `--speculative-algorithm EAGLE \`<br/>`--speculative-num-steps 2 \`<br/>`--speculative-eagle-topk 1 \`<br/>`--speculative-num-draft-tokens 3` |
| Overlap Schedule         | `export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`                                                                                           |
| Reasoning Mode           | `extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}}` — deep chain-of-thought;<br/>`"reasoning_effort": "low"` — short thinking chain;<br/>`"reasoning_effort": "no_think"` — direct response, no thinking |
| Tool Calling             | `--tool-call-parser auto --reasoning-parser auto`                                                                                      |

<Note>
The values in the **Example usage** column are for illustration only. Adjust them according to your hardware, deployment
mode, and workload. For parameter details, see
[Parameter Reference](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning#parameter-reference).
</Note>

For feature compatibility and conflict information between features,
see [Feature Compatibility](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning#feature-compatibility).

## Prerequisites

### Environment

Before following this tutorial, complete the environment setup in the documents below:

- [Ascend NPU Quickstart](/docs/hardware-platforms/ascend-npus/getting-started/quick_start) — the fastest way to get started.
  It walks you through launching the official container image, starting the SGLang server, and sending a test request.
  Recommended if you are new to SGLang on Ascend.
- [SGLang Installation with NPU Support](/docs/hardware-platforms/ascend-npus/getting-started/installation) — the full installation guide.
  It covers the component version mapping (CANN, TorchNPU, Triton, kernels, etc.), building from source or from a
  Dockerfile, and recommended system settings (CPU power scheme, NUMA, swap). Use it when you need to install or customize
  the environment instead of using the official image.

### Model weights

<Warning>
Hy3 has 295B total parameters. If you need to download model weights, check the model size before downloading to reserve enough space.
</Warning>

- [Hy3](https://www.modelscope.cn/models/Tencent-Hunyuan/Hy3) (BF16, 597.60GB)

<Tip>
The BF16 variant (597.60GB) can be deployed on 16 × 64GB of device memory (`--tp-size 16`), which corresponds to one full
A3 Series node (8 cards × 2 dies each).
</Tip>

It is recommended to download the model weights to a shared directory accessible from within the container.

For the hardware specifications (memory per die and dies per card),
see [Ascend NPU Reference — Hardware](/docs/hardware-platforms/ascend-npus/reference/glossary#hardware).

## Installation

<Warning>
Ensure sufficient disk space before pulling images. The Docker image requires at least **30GB** of free space.
</Warning>

The dependencies required for the NPU runtime environment have been integrated into a Docker image and uploaded to the
online platform. You can directly pull it.

<Note>
Both **stable releases** and **daily builds** are available.
For details, see
[Docker image versions](/docs/hardware-platforms/ascend-npus/faq#8-docker-image-versions-stable-release-vs-daily-build).
</Note>

The command requires
[Ascend Docker Runtime](/docs/hardware-platforms/ascend-npus/getting-started/installation#install-ascend-docker-runtime)
on the host; it selects all NPUs of the node with `ASCEND_VISIBLE_DEVICES`.

```shell
# ============================================================
# Before running, update the following variables or use default values:
#   NAME: container name
# ============================================================

NAME=sglang-hy3

# pull image
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060

# create container
docker run -itd --shm-size=64g --name "$NAME" \
--privileged=true --net=host \
-e ASCEND_VISIBLE_DEVICES=0-15 \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /usr/local/sbin:/usr/local/sbin \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
--entrypoint=bash \
swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060

# enter container
docker exec -it "$NAME" bash
```

<Tip>
- If the model weights have already been downloaded to a shared directory, use `-v` to mount the model path into the
  container, for example: `-v /path/to/models:/models`.
- `--shm-size=64g` is recommended for 16-NPU deployments with large batch sizes.
</Tip>

## Online service deployment

### Single-node online deployment

Single-node deployment completes both prefill and decode within the same node (PD mixed mode). Hy3 with 295B
parameters requires all 16 dies on an A3 Series node (8 cards × 2 dies each, 64GB HBM per die).

Run the following script inside the container:

<Note>
The script keeps the 40-request limits and captures decode graphs up to batch size 40. If the server reports an
out-of-memory error during graph capture (for example, an `HcclAllreduce` allocation failure at `bs=40`), apply the
workaround in the [FAQ](#out-of-memory-error-during-graph-capture): cap
`--prefill-max-requests` and `--max-running-requests` at 20 and set `--cuda-graph-bs-decode 4 8 16 20`.
</Note>

```bash
# ============================================================
# Before running, update the following variable:
#   MODEL_PATH: path to the model weights directory
# ============================================================

# Performance tuning
export SGLANG_SET_CPU_AFFINITY=1
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

# CANN environment (adjust paths to match your installation)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# Ascend NPU settings
export ASCEND_USE_FIA=1
export STREAMS_PER_DEVICE=32
export HCCL_BUFFSIZE=3000
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo

# SGLang settings
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1

MODEL_PATH="/path/to/Hy3"

python3 -m sglang.launch_server \
    --model-path ${MODEL_PATH} \
    --attention-backend ascend \
    --reasoning-parser auto \
    --tool-call-parser auto \
    --device npu \
    --tp-size 16 \
    --host 0.0.0.0 \
    --port 9999 \
    --mem-fraction-static 0.84 \
    --dtype bfloat16 \
    --base-gpu-id 0 \
    --prefill-max-requests 40 \
    --max-running-requests 40 \
    --cuda-graph-bs-decode 4 8 16 20 24 28 32 36 40 \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 2 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 3
```

## Functional verification

The launch command runs the server in the foreground. Loading the weights and capturing graphs takes a few minutes.
Once the logs print `The server is fired up and ready to roll!`, open another terminal on the host (or run
`docker exec -it sglang-hy3 bash` to enter another container session; replace the container name if you
changed `NAME` during installation) and invoke the model:

```shell
curl http://127.0.0.1:9999/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

Expected result: an HTTP 200 response with the generated text containing "Paris".

For a direct response without a thinking chain, set `reasoning_effort` to `"no_think"` in `chat_template_kwargs`:

```shell
curl http://127.0.0.1:9999/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 64,
    "temperature": 0.9,
    "chat_template_kwargs": {"reasoning_effort": "no_think"}
  }'
```

To enable chain-of-thought reasoning for math or coding tasks, set `reasoning_effort` to `"high"` in
`chat_template_kwargs`:

```shell
curl http://127.0.0.1:9999/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Solve: if 3x + 7 = 22, what is x?"}],
    "max_tokens": 8192,
    "temperature": 0.9,
    "chat_template_kwargs": {"reasoning_effort": "high"}
  }'
```

The response will contain a `reasoning_content` field with the thinking process and a `content` field with the final
answer.

<Tip>
The commands on this page assume the default service address `127.0.0.1:9999` from the launch command above. If you
started the service with a different `--host` or `--port`, replace the address in these commands accordingly.
</Tip>

For more testing examples (Health Check, Generate, Chat Completions, and port usage guidance),
see [Testing the Service](/docs/hardware-platforms/ascend-npus/getting-started/installation#testing-the-service).

## Accuracy evaluation

A quick accuracy check on GSM8K with `sgl-eval`:

```shell
sgl-eval run gsm8k \
  --base-url http://127.0.0.1:9999/v1 \
  --num-examples 10 --max-tokens 16384
```

If the shell reports `sgl-eval: command not found`, install it with `pip install sgl-eval==0.1.3` and run the command
again. If you do not want to change the server's Python environment, install it in an isolated venv instead; see
[How to install sgl-eval in an isolated venv](/docs/hardware-platforms/ascend-npus/faq#10-how-to-install-sgl-eval-in-an-isolated-venv)
in the FAQ.

For accuracy evaluation methods and datasets, see [Accuracy Evaluation on Ascend NPU](/docs/hardware-platforms/ascend-npus/evaluation/accuracy_evaluation).

## Performance

A quick performance benchmark with random input/output lengths:

```shell
python -m sglang.benchmark.server_traffic \
    --dataset-name random \
    --backend sglang \
    --host 127.0.0.1 \
    --port 9999 \
    --max-concurrency 64 \
    --num-prompts 64 \
    --random-input-len 1000 \
    --random-output-len 100 \
    --random-range-ratio 1 \
    --seed 1
```

<Note>
`--backend sglang` targets `/generate`, so this measures raw text throughput without the chat template or reasoning parser. To benchmark the `/v1/chat/completions` path verified above, use `--backend sglang-oai-chat`.
</Note>

For performance data and benchmark commands, see [Performance Testing on Ascend NPU](/docs/hardware-platforms/ascend-npus/evaluation/performance_testing).

## Best practices

### Best practice configuration reference

Hy3 has no standalone best practice page yet. The [Single-node online deployment](#single-node-online-deployment) section above provides
the ready-to-use script for the supported PD mixed case.

For the full catalog of optimization features and their parameter and compatibility details,
see [Optimization on Ascend NPU](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning).

## Performance tuning

For the full list of supported features, see [Supported features](#supported-features). For detailed optimization
guidance, see [Optimization on Ascend NPU](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning).

### Reasoning mode selection

Hy3 supports three reasoning modes via `chat_template_kwargs`:

| `reasoning_effort` | Behavior                          | Recommended for                    |
|--------------------|-----------------------------------|------------------------------------|
| `no_think`         | No chain-of-thought, direct reply | Simple Q&A, low-latency tasks      |
| `low`              | Short thinking chain              | Moderate reasoning tasks           |
| `high`             | Full chain-of-thought             | Math, coding, complex reasoning    |

Use `no_think` for interactive or latency-sensitive applications to reduce output token count significantly.

## FAQ

For common environment, installation, and general parameter issues, please refer to the [Ascend NPU FAQ](/docs/hardware-platforms/ascend-npus/faq).
This section only covers model-specific issues.

### Out-of-memory error during graph capture

On an A3 Series node, each die has 64GB of HBM. With `--prefill-max-requests 40`, `--max-running-requests 40`,
and decode graphs captured up to batch size 40, graph capture can exhaust the available memory at the largest batch
size:

```output
Capture target verify NPU graph begin. backend=full, num_tokens_per_req=3, avail mem=6.14 GB
Capturing batches (bs=40 avail_mem=5.73 GB):   0%| ...
torch.OutOfMemoryError: ... current working operator name is HcclAllreduce.
[PID: 4237] ... Resource_Error_Insufficient_Device_Memory(EL0019): Failed to allocate 6292504576 bytes device memory
requested by the HCCL module.
```

In that case, cap both request limits and the decode-graph batch sizes at 20:

```shell
    --prefill-max-requests 20 \
    --max-running-requests 20 \
    --cuda-graph-bs-decode 4 8 16 20
```

Raise them again only after confirming the model still fits for your sequence lengths and concurrency.
