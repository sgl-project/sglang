---
title: "GLM-5.1"
metatags:
  description: "Deploy GLM-5.1 model with SGLang on Ascend NPUs, including single-node, multi-node PD mixed, and PD disaggregation modes."
---

## Introduction

GLM-5.1 is a Mixture-of-Experts (MoE) large language model developed by Z.ai, featuring 744B total parameters with 40B
active parameters. It uses 256 routed experts (top-8) plus one shared expert, with Multi-head Latent Attention (MLA)
and DeepSeek Sparse Attention (DSA), and a built-in Multi-Token Prediction (MTP) head for speculative decoding.
The model features built-in bilingual (Chinese-English) capabilities with a unified pre-training framework, excelling at
reasoning, math, code, and tool calling tasks. GLM-5.1 supports both Thinking mode (step-by-step reasoning) and Instruct
mode (direct response), with a native context window of approximately 200k tokens.

This document demonstrates the deployment of GLM-5.1 on Ascend NPUs using SGLang, including single-node PD mixed mode,
multi-node PD mixed mode, multi-node PD disaggregation mode, feature configuration, and performance optimization.

This document is validated and written based on **SGLang v0.5.16**. The current model (GLM-5.1) is fully supported in
this version. To use the latest features (e.g., speculative decoding, multi-node deployment), it is recommended to use
v0.5.16 or a later version.

## Supported features

| Feature                       | Example usage                                                                     |
|-------------------------------|-----------------------------------------------------------------------------------|
| Tensor Parallelism            | `--tp-size 16`                                                                    |
| Data Parallelism              | `--dp-size 16`                                                                    |
| DP Attention                  | `--attn-dp-size 8`                                                                |
| Expert Parallelism            | `--ep-size 16 \`<br/>`--moe-a2a-backend deepep \`<br/>`--deepep-mode auto`         |
| Context Parallelism           | `--enable-prefill-cp \`<br/>`--cp-strategy zigzag \`<br/>`--attn-cp-size 4` |
| PD Disaggregation             | `--disaggregation-mode prefill \`<br/>`--disaggregation-transfer-backend ascend`  |
| Quantization                  | `--quantization modelslim`                                                        |
| Chunked Prefill               | auto based on device memory, or set explicit value;<br/>disable with `--chunked-prefill-size -1`; e.g., `--chunked-prefill-size 16384` |
| NPU Graph                     | enabled by default; disable with `--disable-decode-cuda-graph --disable-prefill-cuda-graph`;<br/>control range via `--cuda-graph-bs-decode` or `--cuda-graph-max-bs-decode`; e.g., `--cuda-graph-bs-decode 1 2 3 4 5 6` |
| Speculative Decoding          | `--speculative-algorithm NEXTN \`<br/>`--speculative-num-steps 3 \`<br/>`--speculative-eagle-topk 1 \`<br/>`--speculative-num-draft-tokens 4 \`<br/>`--speculative-draft-model-quantization unquant` |
| Overlap Schedule              | `export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`                                      |
| DP LM Head                    | `--enable-dp-lm-head`                                                             |

<Note>
The values in the **Example usage** column are for illustration only. Adjust them according to your hardware, deployment
mode, and workload. For parameter details, see
[Parameter Reference](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning#parameter-reference); for
recommended configurations for each deployment scenario, see [Best practices](#best-practices).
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

Before downloading model weights, check the model size to reserve enough disk space.
For multi-node deployment, download the weights to a shared directory accessible to all nodes.

- [GLM-5.1](https://www.modelscope.cn/models/ZhipuAI/GLM-5.1) (BF16, 1.51TB)
- [GLM-5.1-w4a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.1-w4a8) (Quantized version, 420.17GB)
- You can use [msmodelslim](https://gitcode.com/Ascend/msmodelslim) to quantize the model naively.

<Info>
We recommend deploying the W4A8 variant for reduced resource usage and higher throughput.
It (420.17GB) can be deployed on as few as 8 × 64GB of device memory (`--tp-size 8`), which
corresponds to 8 dies on an A3 Series node (4 cards). The single-node example below uses a full A3
Series node (16 dies, `--tp-size 16`); for the validated multi-node and PD-disaggregation
configurations, see the best practice.
</Info>

This is the minimum recommended configuration. For optimized configurations,
see [Best practices](#best-practices), which may require additional cards or nodes.

For the hardware specifications (memory per die and dies per card),
see [Ascend NPU Reference — Hardware](/docs/hardware-platforms/ascend-npus/reference/glossary#hardware).

## Installation

<Warning>
Ensure sufficient disk space before pulling images. The Docker image requires at least **30GB** of free space.
</Warning>

The dependencies required for the NPU runtime environment have been integrated into a Docker image and uploaded to the
online platform. You can directly pull it.

Both **stable releases** and **daily builds** are available. CANN 9.2.0 has no final stable release yet,
but `cann9.2.0-a3-B060` is a validated build that can be used as a stable release.
For details, see [Docker image versions](/docs/hardware-platforms/ascend-npus/faq#8-docker-image-versions-stable-release-vs-daily-build).

The command requires
[Ascend Docker Runtime](/docs/hardware-platforms/ascend-npus/getting-started/installation#install-ascend-docker-runtime)
on the host; it selects all NPUs of the node with `ASCEND_VISIBLE_DEVICES`.

```shell
# ============================================================
# Before running, update the following variables or use default values:
#   NAME: container name
# ============================================================

NAME=sglang-glm-5-1

# pull image
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060

# create container
docker run -itd --shm-size=16g --name "$NAME" \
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
If the model weights have already been downloaded to a shared directory, use `-v` to mount the model path into the
container, for example: `-v /path/to/models:/models`.
</Tip>

## Online service deployment

### Single-node PD mixed deployment

Single-node deployment completes both prefill and decode within the same node (PD mixed mode), suitable for scenarios
with limited hardware resources. Use the `GLM-5.1-w4a8` checkpoint on one A3 Series node (8 cards, 16 dies) with
`--tp-size 16`. The BF16 checkpoint (1.51TB) exceeds the device memory of a single node, so the W4A8 quantized
checkpoint is used instead.

```shell
# ============================================================
# Before running, update the following variable:
#   MODEL_PATH: path to the model weights directory
# ============================================================

MODEL_PATH=/path/to/GLM-5.1-w4a8

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

python3 -m sglang.launch_server \
    --model-path $MODEL_PATH \
    --host 127.0.0.1 --port 6688 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    --tp-size 16 \
    --quantization modelslim \
    --dtype bfloat16 \
    --disable-shared-experts-fusion \
    --reasoning-parser glm45 \
    --tool-call-parser glm47
```

For the complete optimized configuration, see the
[GLM-5.1 Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/glm_5_1) page.

### Multi-node PD mixed deployment

Multi-node deployment distributes the model across multiple Ascend A3 Series nodes using tensor parallelism while keeping
prefill and decode on the same nodes (PD mixed mode), suitable for scenarios that need more device memory than a single
node can provide. This scenario is already covered in the best practice. For the complete, optimized
deployment commands and benchmark data, see
[GLM-5.1 Best Practice — Multi-node PD Mixed On A3 Series](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/glm_5_1#multi-node-pd-mixed).

### Multi-node PD disaggregation deployment

PD disaggregation splits the prefill and decode stages onto separate nodes, reducing interference and improving
throughput for high-concurrency scenarios. This scenario is already covered in the best practice. For the complete, optimized
deployment commands and benchmark data, see
[GLM-5.1 Best Practice — PD Disaggregation On A3 Series](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/glm_5_1#pd-disaggregation).

## Functional verification

The launch command runs the server in the foreground. Loading the weights and capturing graphs takes a few minutes.
Once the logs print `The server is fired up and ready to roll!`, open another terminal on the host (or run
`docker exec -it sglang-glm-5-1 bash` to enter another container session; replace the container name if you
changed `NAME` during installation) and invoke the model:

```shell
curl http://127.0.0.1:6688/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

Expected result: an HTTP 200 response with the generated text containing "Paris".

<Tip>
The commands on this page assume the default service address `127.0.0.1:6688` of the single-node deployment above. If you
started the service with a different `--host` or `--port`, replace the address in these commands accordingly.
</Tip>

For more testing examples (Health Check, Generate, Chat Completions, and port usage guidance),
see [Testing the Service](/docs/hardware-platforms/ascend-npus/getting-started/installation#testing-the-service).

## Accuracy evaluation

A quick accuracy check on GSM8K with `sgl-eval`:

```shell
sgl-eval run gsm8k \
  --base-url http://127.0.0.1:6688/v1 \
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
    --port 6688 \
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

For complete optimal configurations with deployment scripts and benchmark commands, see the
[GLM-5.1 Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/glm_5_1) page.

## Performance tuning

For the full list of supported features, see [Supported features](#supported-features). For detailed optimization
guidance, see [Optimization on Ascend NPU](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning).

## FAQ

For common environment, installation, and general parameter issues, please refer to the [Ascend NPU FAQ](/docs/hardware-platforms/ascend-npus/faq).
