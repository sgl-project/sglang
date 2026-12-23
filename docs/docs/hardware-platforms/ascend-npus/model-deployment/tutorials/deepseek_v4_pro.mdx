---
title: "DeepSeek-V4-Pro"
metatags:
  description: "Deploy DeepSeek-V4-Pro model with SGLang on Ascend NPUs: supported features, prerequisites, and the multi-node PD mixed best practice."
---

## Introduction

DeepSeek-V4-Pro is a Mixture-of-Experts (MoE) large language model developed by DeepSeek, featuring 1.6T total
parameters with 49B active parameters per token. It uses hybrid CSA + HCA attention and supports a context length of
up to approximately 1M tokens. The model provides three reasoning modes (Non-think, Think High, and Think Max) and a
DSML tool-call format.

This document describes DeepSeek-V4-Pro on Ascend NPUs using SGLang, including supported features, prerequisites,
functional verification, and performance testing. The multi-node PD mixed deployment is documented in the
[DeepSeek-V4-Pro Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_pro)
page.

This document is written based on the `cann9.2.0-a3-B060` validated build. It is recommended to use this build or a
later one.

## Supported features

| Feature                          | Example usage                                                                                 |
|----------------------------------|-----------------------------------------------------------------------------------------------|
| Tensor Parallelism               | `--tp-size 32`                                                                                |
| DP Attention                     | `--attn-dp-size 8`                                                                            |
| DP LM Head                       | `--enable-dp-lm-head`                                                                         |
| Expert Parallelism               | `--moe-a2a-backend deepep \`<br/>`--deepep-mode auto`                                         |
| Quantization                     | `--quantization modelslim`                                                                    |
| Chunked Prefill                  | auto based on device memory, or set explicit value;<br/>disable with `--chunked-prefill-size -1`; e.g., `--chunked-prefill-size 16384` |
| NPU Graph                        | enabled by default; disable with `--disable-decode-cuda-graph --disable-prefill-cuda-graph`;<br/>control range via `--cuda-graph-bs-decode` or `--cuda-graph-max-bs-decode`; e.g., `--cuda-graph-bs-decode 1 2 4 6 8 10 12 14 16` |
| Speculative Decoding (DSpark)    | `--speculative-algorithm DSPARK \`<br/>`--speculative-draft-model-path /path/to/model-weights \`<br/>`--speculative-num-draft-tokens 6 \`<br/>`--speculative-dspark-block-size 5` |
| Overlap Schedule                 | `export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`                                                  |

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

- [Eco-Tech/DeepSeek-V4-Pro-0813-w4a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Pro-0813-w4a8)
  (W4A8 INT8, validated by the best practice; bundles the DSpark draft head)
- [Eco-Tech/DeepSeek-V4-Pro-w4a8-mtp](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Pro-w4a8-mtp)
  (W4A8 INT8 quantized version with MTP)
- [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) (official 1.6T-parameter checkpoint)

The best-practice benchmark and DSpark configuration were validated with the `0813` checkpoint; use it to
reproduce the best-practice numbers.

<Info>
The best-practice configuration deploys the 1.6T-parameter checkpoint across two A3 Series nodes (16 cards, 32 dies,
`--tp-size 32`).
</Info>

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

NAME=sglang-deepseek-v4-pro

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

### Multi-node PD mixed deployment

For the multi-node PD mixed deployment commands and benchmark data, see
[DeepSeek-V4-Pro Best Practice — Multi-node PD Mixed On A3 Series](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_pro#multi-node-pd-mixed).

## Functional verification

The best-practice launch command runs the server in the foreground. Loading the weights and capturing graphs takes a
few minutes. Once the logs print `The server is fired up and ready to roll!`, open another terminal on the host (or run
`docker exec -it sglang-deepseek-v4-pro bash` to enter another container session; replace the container name if you
changed `NAME` during installation) and invoke the model:

```shell
# ============================================================
# Before running, update the following variables:
#   HOST: the host address of the rank-0 node (e.g., <your node1 ip>)
#   PORT: the server port number
# ============================================================

HOST='<your node1 ip>'
PORT=6688

curl http://${HOST}:${PORT}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

Expected result: an HTTP 200 response with the generated text containing "Paris".

<Tip>
The best-practice launch command binds each node to its own IP (`--host ${NODE_IPS[$i]}`) instead of `127.0.0.1`.
Set `HOST` to the IP of the rank-0 node (the first entry in `NODE_IPS`) and send requests to that node. These commands
use port `6688`; if you started the service with a different `--port`, replace `PORT` accordingly.
</Tip>

For more testing examples (Health Check, Generate, Chat Completions, and port usage guidance),
see [Testing the Service](/docs/hardware-platforms/ascend-npus/getting-started/installation#testing-the-service).

## Accuracy evaluation

A quick accuracy check on GSM8K with `sgl-eval`:

```shell
# ============================================================
# Before running, update the following variables:
#   HOST: the host address of the rank-0 node (e.g., <your node1 ip>)
#   PORT: the server port number
# ============================================================

HOST='<your node1 ip>'
PORT=6688

sgl-eval run gsm8k \
  --base-url http://${HOST}:${PORT}/v1 \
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
# ============================================================
# Before running, update the following variables:
#   HOST: the host address of the rank-0 node (e.g., <your node1 ip>)
#   PORT: the server port number
# ============================================================

HOST='<your node1 ip>'
PORT=6688

python -m sglang.benchmark.server_traffic \
    --dataset-name random \
    --backend sglang \
    --host ${HOST} \
    --port ${PORT} \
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
[DeepSeek-V4-Pro Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_pro) page.

## Performance tuning

For the full list of supported features, see [Supported features](#supported-features). For detailed optimization
guidance, see [Optimization on Ascend NPU](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning).

## FAQ

For common environment, installation, and general parameter issues, please refer to the [Ascend NPU FAQ](/docs/hardware-platforms/ascend-npus/faq).
