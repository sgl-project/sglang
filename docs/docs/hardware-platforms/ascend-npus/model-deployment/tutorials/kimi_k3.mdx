---
title: "Kimi-K3"
metatags:
  description: "Deploy Kimi-K3 model with SGLang on Ascend NPUs: supported features, prerequisites, and the multi-node PD mixed best practice."
---

## Introduction

Kimi-K3 is Moonshot AI's flagship hybrid Mixture-of-Experts (MoE) vision-language model, featuring 2.8 trillion
total parameters with 16 of 896 experts active per token. Its backbone interleaves Kimi Delta Attention (KDA) with
Multi-head Latent Attention (MLA) across 93 layers, supports a 1M-token context window, and accepts native vision
input alongside text.

This document describes Kimi-K3 on Ascend NPUs using SGLang, including supported features, prerequisites, functional
verification, and performance testing. The multi-node PD mixed deployment is documented in the
[Kimi-K3 Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/kimi_k3) page.

This document is written based on the `cann9.2.0-a3-B060` validated build. It is recommended to use this build or a
later one.

## Supported features

| Feature                        | Example usage                                                                                 |
|--------------------------------|-----------------------------------------------------------------------------------------------|
| Tensor Parallelism             | `--tp-size 16`                                                                                |
| Pipeline Parallelism           | `--pp-size 4`                                                                                 |
| DP Attention                   | `--attn-dp-size 2`                                                                            |
| DP LM Head                     | `--enable-dp-lm-head`                                                                         |
| Expert Parallelism             | `--moe-a2a-backend deepep \`<br/>`--deepep-mode auto`                                         |
| Quantization                   | `--quantization modelslim`                                                                    |
| Chunked Prefill                | auto based on device memory, or set explicit value;<br/>disable with `--chunked-prefill-size -1`; e.g., `--chunked-prefill-size 16384` |
| NPU Graph                      | the best-practice prefill configuration (IN128K OUT1) disables graph decode with `--cuda-graph-backend-decode disabled`;<br/>enabled by default otherwise, with batch sizes controlled by `--cuda-graph-bs-decode` |
| Speculative Decoding (DSpark)  | `--speculative-algorithm DSPARK \`<br/>`--speculative-draft-model-path /path/to/draft-model-weights \`<br/>`--speculative-draft-model-quantization unquant \`<br/>`--speculative-draft-attention-backend ascend` |
| Overlap Schedule               | `export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`; the best-practice prefill configuration disables overlap with `--disable-overlap-schedule` |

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

- [Kimi-K3-W4A8](https://www.modelscope.cn/models/sgl-npu/Kimi-K3-W4A8) (W4A8 quantized version, 1.49TB, for A3 Series)
- [Kimi-K3-DSpark](https://www.modelscope.cn/models/RadixArk/Kimi-K3-DSpark)
  (DSpark draft model, 4.5GB)

<Info>
The W4A8 checkpoint (1.49TB) exceeds the roughly 1TB of device memory available on one A3 Series node. The best-practice
configurations therefore use four A3 Series nodes (32 cards, 64 dies).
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

NAME=sglang-kimi-k3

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
[Kimi-K3 Best Practice — Multi-node PD Mixed On A3 Series](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/kimi_k3#multi-node-pd-mixed).

## Functional verification

The best-practice launch commands run the server in the foreground. Loading the weights and capturing graphs takes a
few minutes. Once the logs print `The server is fired up and ready to roll!`, open another terminal on the host (or run
`docker exec -it sglang-kimi-k3 bash` to enter another container session; replace the container name if you
changed `NAME` during installation) and invoke the model:

```shell
# ============================================================
# Before running, update the following variables:
#   HOST: the host address of the rank-0 node (e.g., <your node1 ip>)
#   PORT: the server port number (e.g., 6688)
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
The best-practice launch commands bind each node to its own IP (`--host ${NODE_IPS[$i]}`) instead of `127.0.0.1`.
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
#   PORT: the server port number (e.g., 6688)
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
#   PORT: the server port number (e.g., 6688)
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
[Kimi-K3 Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/kimi_k3) page.

## Performance tuning

For the full list of supported features, see [Supported features](#supported-features). For detailed optimization
guidance, see [Optimization on Ascend NPU](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning).

## FAQ

For common environment, installation, and general parameter issues, please refer to the [Ascend NPU FAQ](/docs/hardware-platforms/ascend-npus/faq).
