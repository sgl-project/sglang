---
title: "GLM-5.3-Flash"
metatags:
  description: "Deploy GLM-5.3-Flash with SGLang on A3 and 950PR/DT Series NPUs, including single-node and PD disaggregation modes."
---

## Introduction

GLM-5.3-Flash is a natively multimodal Mixture-of-Experts model in the GLM series, built around a hybrid attention
architecture: 320B total parameters with 18B active. Its text layers combine MLA attention, DSA sparse attention, and
KDA linear attention, and a 24-layer vision encoder handles image and video input. It includes a native MTP draft layer
for speculative decoding.

This document demonstrates the deployment of GLM-5.3-Flash on Ascend NPUs using SGLang v0.5.20 or later, including
single-node prefill-decode mixed deployment, prefill-decode disaggregation, feature configuration, and performance tuning.
The examples use ModelSlim W8A8 weights on A3 Series and W8A8_MXFP8 weights on 950PR/DT Series.

## Supported features

| Feature | Example usage |
| --- | --- |
| Tensor Parallelism | `--tp-size 8` or `--tp-size 16` |
| Pipeline Parallelism | `--pp-size 4` |
| DP Attention | `--attn-dp-size 16` |
| Expert Parallelism | `--moe-a2a-backend deepep` with `--deepep-mode normal` (prefill), `auto` (mixed), or `low_latency` (decode) |
| PD Disaggregation | `--disaggregation-mode prefill` and `--disaggregation-transfer-backend ascend` |
| Quantization | `--quantization modelslim` |
| Chunked Prefill | `--chunked-prefill-size 8192` |
| NPU Graph | enabled by default; disable with `--disable-decode-cuda-graph --disable-prefill-cuda-graph`;<br/>control range via `--cuda-graph-bs-decode`; e.g., `--cuda-graph-bs-decode 16` |
| Speculative Decoding | `--speculative-algorithm NEXTN`<br/>`--speculative-num-steps 3`<br/>`--speculative-eagle-topk 1`<br/>`--speculative-num-draft-tokens 4` |
| Overlap Schedule | `export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1` |
| DP LM Head | `--enable-dp-lm-head` |

<Note>
The values in the **Example usage** column are for illustration only. Adjust them according to your hardware, deployment
mode, and workload. For parameter details, see
[Parameter Reference](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning#parameter-reference).
</Note>

For feature compatibility and conflicts, see
[Feature Compatibility](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning#feature-compatibility).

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
For PD disaggregation, download the weights to a shared directory accessible to both nodes.

- [GLM-5.3-Flash-w8a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) (W8A8, 332.97GB, for A3 Series)
- [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) (W8A8_MXFP8, 338.12GB, for 950PR/DT Series)
- You can use [msmodelslim](https://gitcode.com/Ascend/msmodelslim) to quantize the model. For quantization guidance, see
  [Quantization on Ascend NPU](/docs/hardware-platforms/ascend-npus/optimization/quantization).

The checkpoint directory must contain the model configuration, tokenizer files, quantized weights,
`quant_model_description.json`, and the MTP weights required by NEXTN.
Set `MODEL_PATH` to this directory inside the container.

<Info>
A3 single-node deployment uses one full A3 Series node: eight cards and 16 dies, with `--tp-size 16`.
950PR/DT Series single-node deployment uses eight dies, with `--tp-size 8`.
Each PD disaggregation configuration uses two nodes of the same platform: one for prefill and one for decode.
</Info>

For hardware specifications and terminology, see
[Ascend NPU Reference — Hardware](/docs/hardware-platforms/ascend-npus/reference/glossary#hardware).

## Installation

<Warning>
Reserve enough disk space for both the container image and model weights before pulling the image.
The Docker image requires at least **30GB** of free space.
</Warning>

Use a SGLang image with the runtime components required by your target platform and deployment mode.
Update `NAME` and `MODEL_DIR` below, then start the container; `IMAGE` defaults to the validated image for your
platform. The commands require
[Ascend Docker Runtime](/docs/hardware-platforms/ascend-npus/getting-started/installation#install-ascend-docker-runtime)
on the host; each selects all NPUs of the node with `ASCEND_VISIBLE_DEVICES`.
For image tags, see [Docker image versions](/docs/hardware-platforms/ascend-npus/faq#8-docker-image-versions-stable-release-vs-daily-build).

<Tabs>
  <Tab title="A3 Series">

```shell
# ============================================================
# Before running, update the following variables or use default values:
#   IMAGE: SGLang image for A3 Series
#   NAME: container name
#   MODEL_DIR: model weights directory on the host
# ============================================================

IMAGE="swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060"
NAME=sglang-glm53-flash-a3
MODEL_DIR=/path/to/GLM-5.3-Flash-w8a8

# pull image
docker pull "$IMAGE"

# create container
docker run -itd --shm-size=16g --name "$NAME" \
    --privileged=true --net=host \
    -e ASCEND_VISIBLE_DEVICES=0-15 \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
    -v "${MODEL_DIR}:/models/GLM-5.3-Flash" \
    --entrypoint=bash \
    "$IMAGE"

# enter container
docker exec -it "$NAME" bash
```

  </Tab>
  <Tab title="950PR/DT Series">

```shell
# ============================================================
# Before running, update the following variables or use default values:
#   IMAGE: SGLang image for 950PR/DT Series
#   NAME: container name
#   MODEL_DIR: model weights directory on the host
# ============================================================

IMAGE="swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B060"
NAME=sglang-glm53-flash-950
MODEL_DIR=/path/to/GLM-5.3-Flash-w8a8-mxfp8

# pull image
docker pull "$IMAGE"

# create container
docker run -itd --shm-size=16g --name "$NAME" \
    --privileged=true --net=host \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
    -v "${MODEL_DIR}:/models/GLM-5.3-Flash" \
    --entrypoint=bash \
    "$IMAGE"

# enter container
docker exec -it "$NAME" bash
```

  </Tab>
</Tabs>

<Tip>
- The examples mount the host checkpoint directory at `/models/GLM-5.3-Flash`. Set
  `MODEL_PATH=/models/GLM-5.3-Flash` in the launch scripts when using this mount.
- Give each container its own `NAME`. For PD disaggregation, start a container on both nodes.
</Tip>

## Online service deployment

### Single-node deployment

Prefill and decode run in the same instance. Select the script for your platform and run it inside the container.

<Tabs>
  <Tab title="A3 Series">

Use the ModelSlim W8A8 checkpoint on one A3 Series node, with TP16.
Replace `MODEL_PATH` with the checkpoint directory inside the container.

```shell
# ============================================================
# Before running, update the following variables:
#   MODEL_PATH: path to the GLM-5.3-Flash-w8a8 checkpoint directory
# ============================================================

MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export HCCL_BUFFSIZE=1536
export TORCH_TRANSFER_TO_NPU=1
export TORCHINDUCTOR_NPU_BACKEND=ascendc
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --quantization modelslim \
    --attention-backend ascend \
    --device npu \
    --tp-size 16 --nnodes 1 \
    --chunked-prefill-size 4096 \
    --max-prefill-tokens 8192 \
    --trust-remote-code \
    --mem-fraction-static 0.78 \
    --page-size 128 \
    --served-model-name GLM-5.3-Flash \
    --cuda-graph-bs-decode 16 \
    --max-running-requests 16 \
    --load-balance-method round_robin \
    --enable-multimodal \
    --moe-a2a-backend deepep --deepep-mode auto \
    --speculative-draft-model-path "$MODEL_PATH" \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --watchdog-timeout 9000 \
    --mamba-track-interval 512 \
    --host 127.0.0.1 --port 8810
```

  </Tab>
  <Tab title="950PR/DT Series">

Use the ModelSlim W8A8_MXFP8 checkpoint on one 950PR/DT Series node, with TP8 and no DP attention.
Replace `MODEL_PATH` with the checkpoint directory inside the container.

```shell
# ============================================================
# Before running, update the following variables:
#   MODEL_PATH: path to the GLM-5.3-Flash-w8a8-mxfp8 checkpoint directory
# ============================================================

MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8-mxfp8

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/memfabric_hybrid/set_env.sh

export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=256
export TORCH_TRANSFER_TO_NPU=1
export TORCHINDUCTOR_NPU_BACKEND=ascendc
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --quantization modelslim \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 --nnodes 1 \
    --chunked-prefill-size 8192 \
    --max-prefill-tokens 8192 \
    --trust-remote-code \
    --mem-fraction-static 0.83 \
    --page-size 64 \
    --served-model-name GLM-5.3-Flash \
    --load-format auto \
    --max-running-requests 16 \
    --pre-warm-nccl \
    --speculative-draft-model-path "$MODEL_PATH" \
    --speculative-draft-kv-cache-dtype bf16 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 4 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 5 \
    --watchdog-timeout 1200 \
    --cuda-graph-bs-decode 1 8 64 \
    --mamba-track-interval 512 \
    --host 127.0.0.1 --port 8810
```

  </Tab>
</Tabs>

### Prefill-decode disaggregation deployment

PD disaggregation places prefill and decode on separate nodes. Replace the model path, node IP addresses, and
network interface names, then run the same script on both nodes. The script selects its role by matching the local
IP address.

Ensure the worker HTTP ports, prefill bootstrap port, and MemFabric store port are reachable between the nodes.

<Tabs>
  <Tab title="A3 Series">

Use W8A8 weights on two A3 Series nodes. The prefill instance uses TP4 / PP4 / DP4; the decode instance uses
TP16 / PP1 / DP16 and NEXTN speculative decoding with three steps and four draft tokens.
Run the CPU tuning commands with the required host privileges.

```shell
# ============================================================
# Before running, update the following variables:
#   MODEL_PATH: path to the GLM-5.3-Flash-w8a8 checkpoint directory
#   PREFILL_IP: prefill node IP address
#   DECODE_IP: decode node IP address
#   HCCL_SOCKET_IFNAME: network interface name for HCCL
#   GLOO_SOCKET_IFNAME: network interface name for Gloo
# ============================================================

MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8
PREFILL_IP="<your prefill ip>"
DECODE_IP="<your decode ip>"

echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000
export SGLANG_SET_CPU_AFFINITY=1

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export HCCL_SOCKET_IFNAME="<network-interface>"
export GLOO_SOCKET_IFNAME="<network-interface>"
export ASCEND_MF_STORE_URL="tcp://${PREFILL_IP}:24707"
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1200

unset ASCEND_LAUNCH_BLOCKING
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="127.0.0.1,localhost,${PREFILL_IP},${DECODE_IP},${no_proxy:-}"
export NO_PROXY="$no_proxy"
LOCAL_IPS=" $(hostname -I) "

if [[ "$LOCAL_IPS" == *" $PREFILL_IP "* ]]; then
    export SGLANG_HOST_IP="$PREFILL_IP"
    export HCCL_BUFFSIZE=1200
    export DEEPEP_HCCL_BUFFSIZE=1200
    export DEEPEP_NORMAL_LONG_SEQ_ROUND=128
    export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024
    export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
    export TASK_QUEUE_ENABLE=2
    export HCCL_IF_BASE_PORT=61000

    python3 -m sglang.launch_server \
        --model-path "$MODEL_PATH" \
        --quantization modelslim \
        --device npu \
        --attention-backend ascend \
        --trust-remote-code \
        --enable-multimodal \
        --served-model-name GLM-5.3-Flash \
        --disaggregation-mode prefill \
        --disaggregation-bootstrap-port 8998 \
        --disaggregation-transfer-backend ascend \
        --dist-init-addr "${PREFILL_IP}:5000" \
        --tp-size 4 --pp-size 4 --attn-dp-size 4 --nnodes 1 \
        --enable-dp-lm-head \
        --moe-dense-tp 1 \
        --moe-a2a-backend deepep --deepep-mode normal \
        --load-balance-method round_robin \
        --mem-fraction-static 0.78 \
        --page-size 128 \
        --max-running-requests 16 \
        --chunked-prefill-size 4096 \
        --max-prefill-tokens 8192 \
        --watchdog-timeout 9000 \
        --host "$PREFILL_IP" --port 8810
elif [[ "$LOCAL_IPS" == *" $DECODE_IP "* ]]; then
    export SGLANG_HOST_IP="$DECODE_IP"
    export HCCL_BUFFSIZE=512
    export DEEPEP_HCCL_BUFFSIZE=512
    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16
    export SGLANG_ENABLE_SPEC_V2=1
    export SGLANG_SPEC_ENABLE_OVERLAP_REFLOW=1
    export SGLANG_NPU_USE_MULTI_STREAM=1
    export TASK_QUEUE_ENABLE=0
    export HCCL_IF_BASE_PORT=61010

    python3 -m sglang.launch_server \
        --model-path "$MODEL_PATH" \
        --quantization modelslim \
        --device npu \
        --attention-backend ascend \
        --trust-remote-code \
        --enable-multimodal \
        --served-model-name GLM-5.3-Flash \
        --disaggregation-mode decode \
        --disaggregation-transfer-backend ascend \
        --dist-init-addr "${DECODE_IP}:5000" \
        --tp-size 16 --pp-size 1 --attn-dp-size 16 --nnodes 1 \
        --moe-a2a-backend deepep --deepep-mode low_latency \
        --load-balance-method round_robin \
        --mem-fraction-static 0.75 \
        --page-size 128 \
        --max-running-requests 32 \
        --cuda-graph-bs-decode 1 2 \
        --speculative-draft-model-path "$MODEL_PATH" \
        --speculative-algorithm NEXTN \
        --speculative-num-steps 3 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 4 \
        --watchdog-timeout 9000 \
        --host "$DECODE_IP" --port 8811
else
    echo "Local IP does not match PREFILL_IP or DECODE_IP: $LOCAL_IPS" >&2
    exit 1
fi
```

  </Tab>
  <Tab title="950PR/DT Series">

Use W8A8_MXFP8 weights on two 950PR/DT Series nodes. Both instances use TP8 / PP1 / DP2 and NEXTN speculative decoding
with four steps and five draft tokens. The nodes must be able to communicate over the `device_urma` transport.

```shell
# ============================================================
# Before running, update the following variables:
#   MODEL_PATH: path to the GLM-5.3-Flash-w8a8-mxfp8 checkpoint directory
#   PREFILL_IP: prefill node IP address
#   DECODE_IP: decode node IP address
# ============================================================

MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8-mxfp8
PREFILL_IP="<your prefill ip>"
DECODE_IP="<your decode ip>"

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/memfabric_hybrid/set_env.sh

export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=256
export ASCEND_MF_STORE_URL="tcp://${PREFILL_IP}:24670"
export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"
unset ASCEND_LAUNCH_BLOCKING
export no_proxy="127.0.0.1,localhost,${PREFILL_IP},${DECODE_IP},${no_proxy:-}"
export NO_PROXY="$no_proxy"
LOCAL_IPS=" $(hostname -I) "

if [[ "$LOCAL_IPS" == *" $PREFILL_IP "* ]]; then
    export SGLANG_HOST_IP="$PREFILL_IP"
    python3 -m sglang.launch_server \
        --model-path "$MODEL_PATH" \
        --quantization modelslim --load-format auto \
        --device npu --attention-backend ascend --trust-remote-code \
        --served-model-name GLM-5.3-Flash \
        --disaggregation-mode prefill \
        --disaggregation-bootstrap-port 8998 \
        --disaggregation-transfer-backend ascend \
        --tp-size 8 --pp-size 1 --attn-dp-size 2 --nnodes 1 \
        --chunked-prefill-size 16384 --max-prefill-tokens 16384 \
        --mem-fraction-static 0.83 --page-size 64 --max-running-requests 16 \
        --speculative-draft-model-path "$MODEL_PATH" \
        --speculative-draft-kv-cache-dtype bf16 \
        --speculative-algorithm NEXTN --speculative-num-steps 4 \
        --speculative-eagle-topk 1 --speculative-num-draft-tokens 5 \
        --pre-warm-nccl --watchdog-timeout 1200 --cuda-graph-bs-decode 1 8 64 \
        --host "$PREFILL_IP" --port 8810
elif [[ "$LOCAL_IPS" == *" $DECODE_IP "* ]]; then
    export SGLANG_HOST_IP="$DECODE_IP"
    python3 -m sglang.launch_server \
        --model-path "$MODEL_PATH" \
        --quantization modelslim --load-format auto \
        --device npu --attention-backend ascend --trust-remote-code \
        --served-model-name GLM-5.3-Flash \
        --disaggregation-mode decode \
        --disaggregation-bootstrap-port 8998 \
        --disaggregation-transfer-backend ascend \
        --tp-size 8 --pp-size 1 --attn-dp-size 2 --nnodes 1 \
        --chunked-prefill-size 16384 --max-prefill-tokens 16384 \
        --mem-fraction-static 0.83 --page-size 64 --max-running-requests 16 \
        --speculative-draft-model-path "$MODEL_PATH" \
        --speculative-draft-kv-cache-dtype bf16 \
        --speculative-algorithm NEXTN --speculative-num-steps 4 \
        --speculative-eagle-topk 1 --speculative-num-draft-tokens 5 \
        --pre-warm-nccl --watchdog-timeout 1200 --cuda-graph-bs-decode 1 8 64 \
        --host "$DECODE_IP" --port 8811
else
    echo "Local IP does not match PREFILL_IP or DECODE_IP: $LOCAL_IPS" >&2
    exit 1
fi
```

  </Tab>
</Tabs>

Launch the router after the prefill and decode services are ready. Use the same node IP addresses as in the worker
scripts. Client requests go to the router on port 8000; the worker ports are 8810 and 8811. The router reads each
worker's role and the prefill bootstrap port (8998) from the workers themselves.

```shell
# ============================================================
# Before running, update the following variables:
#   PREFILL_IP: prefill node IP address
#   DECODE_IP: decode node IP address
#   ROUTER_HOST_IP: router node IP address
# ============================================================

PREFILL_IP="<your prefill ip>"
DECODE_IP="<your decode ip>"
ROUTER_HOST_IP="<your router ip>"
export no_proxy="127.0.0.1,localhost,${PREFILL_IP},${DECODE_IP},${ROUTER_HOST_IP},${no_proxy:-}"
export NO_PROXY="$no_proxy"

sgl-router \
    --model-id GLM-5.3-Flash \
    --no-tokenizer \
    --worker-urls "http://${PREFILL_IP}:8810" "http://${DECODE_IP}:8811" \
    --host "$ROUTER_HOST_IP" --port 8000 \
    --request-timeout-secs 7200 \
    --stale-request-timeout-secs 7200
```

## Functional verification

The launch command runs the server in the foreground. Loading the weights and capturing graphs takes a few minutes.
Once the logs print `The server is fired up and ready to roll!`, open another terminal on the host (or run
`docker exec -it sglang-glm53-flash-a3 bash` on A3 Series or `docker exec -it sglang-glm53-flash-950 bash` on
950PR/DT Series to enter another container session; replace the container name if you changed `NAME` during
installation) and invoke the model:

```shell
curl http://127.0.0.1:8810/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-Flash",
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

Expected result: an HTTP 200 response with the generated text containing "Paris".

<Tip>
The commands on this page assume `127.0.0.1:8810`, the address of the single-node mixed deployment above. If you started
the service with a different `--host` or `--port`, replace the address accordingly. For PD disaggregation, send the
requests to the router host and port 8000 instead.
</Tip>

The following example sends a text + image request.

<Note>
The server downloads the image referenced by `image_url` itself when the request arrives, so the machine running the
service must be able to reach that URL. If it has no internet access, replace the URL with a local image path or any
URL reachable from the server.
</Note>

```shell
curl http://127.0.0.1:8810/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-Flash",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/sgl-project/sglang/main/examples/assets/example_image.png"}},
          {"type": "text", "text": "Describe this image."}
        ]
      }
    ]
  }'
```

Expected result: an HTTP 200 response with a description of the image.

For more testing examples (Health Check, Generate, Chat Completions, and port usage guidance),
see [Testing the Service](/docs/hardware-platforms/ascend-npus/getting-started/installation#testing-the-service).

## Accuracy evaluation

A quick accuracy check on GSM8K with `sgl-eval`:

```shell
sgl-eval run gsm8k \
  --base-url http://127.0.0.1:8810/v1 \
  --num-examples 10 --max-tokens 16384
```

If the shell reports `sgl-eval: command not found`, install it with `pip install sgl-eval==0.1.3` and run the command
again. If you do not want to change the server's Python environment, install it in an isolated venv instead; see
[How to install sgl-eval in an isolated venv](/docs/hardware-platforms/ascend-npus/faq#10-how-to-install-sgl-eval-in-an-isolated-venv)
in the FAQ.

For accuracy evaluation methods and datasets, see [Accuracy Evaluation on Ascend NPU](/docs/hardware-platforms/ascend-npus/evaluation/accuracy_evaluation).

## Performance

When serving multimodal input, the benchmark uses the multimodal image dataset:

```shell
# ============================================================
# Before running, update the following variables:
#   MODEL_PATH: local path to the model weights (tokenizer source for the benchmark);
#               on 950PR/DT Series use GLM-5.3-Flash-w8a8-mxfp8
# ============================================================

MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8

python -m sglang.benchmark.server_traffic \
    --dataset-name image \
    --backend sglang-oai-chat \
    --model "${MODEL_PATH}" \
    --host 127.0.0.1 \
    --port 8810 \
    --image-count 2 \
    --image-resolution 720p \
    --random-input-len 128 \
    --random-output-len 1024 \
    --max-concurrency 8 \
    --num-prompts 8
```

For a generated shared-prefix text workload, use approximately 128k input tokens and 1k output tokens.
For mixed deployment, use the worker host and port 8810. For PD disaggregation, use the router host and port 8000.

For performance data and benchmark commands, see [Performance Testing on Ascend NPU](/docs/hardware-platforms/ascend-npus/evaluation/performance_testing).

## Best practices

### Best practice configuration reference

GLM-5.3-Flash does not have a standalone best practice page yet. The
[Online service deployment](#online-service-deployment) section above provides complete scripts for single-node
mixed deployment and PD disaggregation.

For the full catalog of optimization features and their parameter and compatibility details,
see [Optimization on Ascend NPU](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning).

## Performance tuning

For the feature overview, see [Supported features](#supported-features). For tuning parameters and feature
compatibility, see [Optimization on Ascend NPU](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning).

## FAQ

For environment, installation, and general parameter issues, see
[Ascend NPU FAQ](/docs/hardware-platforms/ascend-npus/faq).
