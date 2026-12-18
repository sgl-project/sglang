---
title: "MiMo-V2.5-Pro"
metatags:
  description: "Deploy MiMo-V2.5-Pro model with SGLang on 950PR/DT Series NPUs, including single-node PD mixed deployment."
---

## Introduction

MiMo-V2.5-Pro is a 1.02T-parameter Mixture-of-Experts (MoE) model developed by Xiaomi, with 42B active parameters per
token. It combines hybrid Sliding Window Attention (SWA) with Global Attention, supports a 1M-token context length, is
text-only, and includes a 3-layer multi-token prediction (MTP) head.

This document describes MiMo-V2.5-Pro on the 950PR/DT Series (SoC name A5) using SGLang, including supported
features, prerequisites, single-node PD mixed deployment, functional verification, and performance testing. The
multi-node PD disaggregation deployment is documented in the
[MiMo-V2.5-Pro Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro) page.
The MXFP4 checkpoint used in this document requires the 950PR/DT Series.

This document is validated and written based on the `cann9.2.0-950-B060` validated build. It is recommended to use this
build or a later one.

## Supported features

| Feature                       | Example usage                                                                                 |
|-------------------------------|-----------------------------------------------------------------------------------------------|
| Tensor Parallelism            | `--tp-size 8`                                                                                 |
| PD Disaggregation             | `--disaggregation-mode prefill` (on the prefill node)<br/>`--disaggregation-mode decode` (on the decode node)<br/>`--disaggregation-transfer-backend ascend` |
| Expert Parallelism            | `--moe-a2a-backend deepep \`<br/>`--deepep-mode normal` (prefill), `--deepep-mode low_latency` (decode), or `--deepep-mode auto` (single-node PD mixed) |
| Sliding Window Attention      | `--swa-full-tokens-ratio 0.3` (prefill and single-node PD mixed) or `--swa-full-tokens-ratio 0.1` (decode) |
| Quantization                  | MXFP4 weights loaded from the checkpoint (950PR/DT Series only)                               |
| Chunked Prefill               | `--chunked-prefill-size 8192` (prefill and single-node PD mixed)                             |
| NPU Graph                     | enabled by default; control range via `--cuda-graph-bs-decode`; e.g., `--cuda-graph-bs-decode 1 2 4 8 12 16` |
| Speculative Decoding          | `--speculative-algorithm DFLASH \`<br/>`--speculative-draft-model-path /path/to/draft-model-weights \`<br/>`--speculative-num-draft-tokens 8` |
| Overlap Schedule              | `export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`                                                  |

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

- [XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash)
  (MXFP4, 1.02T-parameter MoE)
- The DFLASH draft weights are in the `dflash/` subdirectory of that checkpoint. The single-node script below
  does not enable speculative decoding; to enable DFLASH, pass `<checkpoint>/dflash` through
  `--speculative-draft-model-path` and add the other speculative flags from the
  [MiMo-V2.5-Pro Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro)
  page.

<Info>
The validated production configuration runs on one prefill node and one decode node, 8 cards each on the 950PR/DT
Series (`--tp-size 8` per role); see
[Multi-node PD disaggregation deployment](#multi-node-pd-disaggregation-deployment). A single-node PD mixed
deployment supports only limited concurrency; see
[Single-node PD mixed deployment](#single-node-pd-mixed-deployment).
</Info>

For the hardware specifications (memory per die and dies per card),
see [Ascend NPU Reference — Hardware](/docs/hardware-platforms/ascend-npus/reference/glossary#hardware).

## Installation

<Warning>
Ensure sufficient disk space before pulling images. The Docker image requires at least **30GB** of free space.
</Warning>

The dependencies required for the NPU runtime environment have been integrated into a Docker image and uploaded to the
online platform. You can directly pull it.

The following command is based on the `cann9.2.0-950-B060` validated build for the 950PR/DT Series.
For details, see [Docker image versions](/docs/hardware-platforms/ascend-npus/faq#8-docker-image-versions-stable-release-vs-daily-build).

The command requires
[Ascend Docker Runtime](/docs/hardware-platforms/ascend-npus/getting-started/installation#install-ascend-docker-runtime)
on the host; it selects all NPUs of the node with `ASCEND_VISIBLE_DEVICES`.

```shell
# ============================================================
# Before running, update the following variables or use default values:
#   NAME: container name
# ============================================================

NAME=sglang-mimo-v2-5-pro

# pull image
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B060

# create container
docker run -itd --shm-size=16g --name "$NAME" \
--privileged=true --net=host \
-e ASCEND_USE_FIA=1 \
-e ASCEND_VISIBLE_DEVICES=0-7 \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /usr/local/sbin:/usr/local/sbin \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
--entrypoint=bash \
swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B060

# enter container
docker exec -it "$NAME" bash
```

<Tip>
If the model weights have already been downloaded to a shared directory, use `-v` to mount the model path into the
container, for example: `-v /path/to/models:/models`.
</Tip>

## Online service deployment

### Single-node PD mixed deployment

The MXFP4 checkpoint fits on one 950PR/DT Series node (8 cards) with `--tp-size 8`, so prefill and decode can run in the
same instance.

```shell
# ============================================================
# Before running, update the following variables:
#   MODEL_PATH: path to the model weights directory
# ============================================================

MODEL_PATH=/path/to/MiMo-V2.5-Pro-FP4-DFlash

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=300
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

export DEEPEP_HYBRID_DEPLOYMENT=1
export DEEPEP_HCCL_BUFFSIZE=2500
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=0
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=4096
export DEEPEP_NORMAL_LONG_SEQ_ROUND=10

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --host 127.0.0.1 --port 6688 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 \
    --chunked-prefill-size 8192 \
    --max-running-requests 8 \
    --mem-fraction-static 0.905 \
    --max-total-tokens 600000 \
    --swa-full-tokens-ratio 0.3 \
    --disable-decode-cuda-graph \
    --moe-a2a-backend deepep \
    --deepep-mode auto
```

### Multi-node PD disaggregation deployment

For the multi-node PD disaggregation deployment commands and benchmark data, see
[MiMo-V2.5-Pro Best Practice — PD Disaggregation](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro#pd-disaggregation).

## Functional verification

The launch command runs the server in the foreground. Loading the weights and capturing graphs takes a few minutes.
Once the logs print `The server is fired up and ready to roll!`, open another terminal on the host (or run
`docker exec -it sglang-mimo-v2-5-pro bash` to enter another container session; replace the container name if you
changed `NAME` during installation) and invoke the model:

```shell
curl http://127.0.0.1:6688/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiMo-V2.5-Pro-FP4-DFlash",
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

Expected result: an HTTP 200 response with the generated text containing "Paris".

<Tip>
The commands on this page assume `127.0.0.1:6688`, the server address from the launch command above. If you started the
service with a different `--host` or `--port`, replace the address accordingly.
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
[MiMo-V2.5-Pro Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro) page.

## Performance tuning

For the full list of supported features, see [Supported features](#supported-features). For detailed optimization
guidance, see [Optimization on Ascend NPU](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning).

## FAQ

For common environment, installation, and general parameter issues, please refer to the [Ascend NPU FAQ](/docs/hardware-platforms/ascend-npus/faq).
