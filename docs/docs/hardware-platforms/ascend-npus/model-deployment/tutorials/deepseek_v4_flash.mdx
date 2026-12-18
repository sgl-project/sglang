---
title: "DeepSeek-V4-Flash"
metatags:
  description: "Deploy DeepSeek-V4-Flash model with SGLang on A3 and 950PR/DT Series NPUs, including single-node PD mixed deployment, DSpark Compact, and HiCache."
---

## Introduction

DeepSeek-V4-Flash is a Mixture-of-Experts (MoE) large language model developed by DeepSeek. It combines hybrid sparse
attention (CSA + HCA) with the DeepSeekMoE architecture and supports a 1M-token context length. The 0731 checkpoint
used in this tutorial includes a DSpark draft head for speculative decoding.

This document demonstrates the deployment of DeepSeek-V4-Flash on Ascend NPUs using SGLang, covering both the A3
Series and the 950PR/DT Series (SoC name A5), including single-node PD mixed deployment, DSpark speculative decoding
with Static and optional Compact verification, HiCache L2/L3, feature configuration, and performance optimization.
Multi-node PD disaggregation is documented in the best practice.

Compact combines confidence estimates with a profiled steps-per-second (SPS) cost table to select per-request
draft-prefix lengths and pack them for target verification, reducing logical verification work. HiCache extends
KV caching to host memory (L2) and optional storage backends (L3), enabling greater prefix reuse in long-context
and multi-turn workloads. The Compact workflow in this document is scoped to single-node PD mixed deployment.

This document is validated and written based on **SGLang v0.5.16**. The current model (DeepSeek-V4-Flash) is fully
supported in this version. To use the latest features (e.g., PD disaggregation, speculative decoding), it is
recommended to use v0.5.16 or a later version.

## Supported features

| Feature                       | Example usage                                                                                 |
|-------------------------------|-----------------------------------------------------------------------------------------------|
| Attention Backend             | `--attention-backend dsv4`                                                                    |
| Tensor Parallelism            | `--tp-size 16`                                                                                |
| Data Parallelism              | `--dp-size 16`                                                                                |
| Expert Parallelism            | `--ep-size 16 \`<br/>`--moe-a2a-backend deepep \`<br/>`--deepep-mode auto`                    |
| PD Disaggregation             | `--disaggregation-mode prefill \`<br/>`--disaggregation-transfer-backend ascend`              |
| Quantization                  | `--quantization modelslim`                                                                    |
| NPU Graph                     | enabled by default; disable with `--disable-decode-cuda-graph --disable-prefill-cuda-graph`;<br/>control range via `--cuda-graph-bs-decode` or `--cuda-graph-max-bs-decode`; e.g., `--cuda-graph-bs-decode 1 2 4 8 16 24 36 40 48 56` |
| Speculative Decoding (DSpark Static) | `--speculative-algorithm DSPARK`<br/>`--speculative-dspark-block-size 5`<br/>`--speculative-num-draft-tokens 6` |
| DSpark Compact                | `export SGLANG_RAGGED_VERIFY_MODE=compact`<br/>`--speculative-dspark-sps-table-path /path/to/dspark_sps.json`<br/>See [Compact workflow](#dspark-compact-optional). |
| Overlap Schedule              | `export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`                                                  |
| DP LM Head                    | `--enable-dp-lm-head`                                                                         |
| DP Attention                  | `--attn-dp-size 16`                                                                           |
| HiCache (L2/L3)               | `--enable-hierarchical-cache`<br/>Add a configured `--hicache-storage-backend` for L3. See [HiCache](#hicache-l2-and-l3-optional). |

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

- **910(A3):** [DeepSeek-V4-Flash-0731-w8a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-0731-w8a8),
  using ModelSlim W8A8 loading for both the target and matching DSpark draft weights.
- **950(A5):** [DeepSeek-V4-Flash-0731](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731),
  using the native checkpoint for the 950PR/DT Series. The eight-device script below retains
  `SGLANG_DSV4_FP4_EXPERTS=True`; use weights matching that loading configuration.

<Note>
The two scripts use different checkpoint-loading configurations. Keep the weights, quantization flags, and matching
draft weights consistent within each deployment. Compact additionally needs confidence estimates, supplied by trained
Confidence Head weights or an online acceptance estimator supported by the selected runtime.
</Note>

For the hardware specifications (memory per die and dies per card),
see [Ascend NPU Reference — Hardware](/docs/hardware-platforms/ascend-npus/reference/glossary#hardware).

## Installation

<Warning>
Ensure sufficient disk space before pulling images. The Docker image requires at least **30GB** of free space.
</Warning>

The dependencies required for the NPU runtime environment have been integrated into a Docker image and uploaded to the
online platform. You can directly pull it.

Both **stable releases** and **daily builds** are available. CANN 9.2.0 has no final stable release yet,
but the `cann9.2.0-a3-B060` and `cann9.2.0-950-B060` builds are validated and can be used as stable releases.
For details, see [Docker image versions](/docs/hardware-platforms/ascend-npus/faq#8-docker-image-versions-stable-release-vs-daily-build).

The commands require
[Ascend Docker Runtime](/docs/hardware-platforms/ascend-npus/getting-started/installation#install-ascend-docker-runtime)
on the host; each selects all NPUs of the node with `ASCEND_VISIBLE_DEVICES`.
<Tabs>
  <Tab title="910(A3)">

```shell
# ============================================================
# Before running, update the following variables or use default values:
#   NAME: container name
# ============================================================

NAME=sglang-deepseek-v4-flash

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

  </Tab>
  <Tab title="950(A5)">

```shell
# ============================================================
# Before running, update the following variables or use default values:
#   NAME: container name
# ============================================================

NAME=sglang-deepseek-v4-flash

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

  </Tab>
</Tabs>

<Tip>
If the model weights have already been downloaded to a shared directory, use `-v` to mount the model path into the
container, for example: `-v /path/to/models:/models`.
</Tip>

<Note>
The version paragraph in the Introduction describes the original tutorial baseline. Compact requires a SGLang build
that includes NPU ragged verification and `sglang.benchmark.dspark_sps_profiler`, with matching CANN, TorchNPU,
Triton-Ascend, and `sgl_kernel_npu` dependencies. The image tags above do not by themselves establish Compact support;
install the matching build and device kernels before following the Compact workflow.
</Note>

## Online service deployment

### Single-node PD mixed deployment

Prefill and decode run in the same instance. Select the script for your platform and run it inside the container.

The DSpark examples below use one full A3 Series node (910) with 16 dies (TP=16, DP Attention=16), or one full
950PR/DT Series node (950) with eight dies (TP=8, DP Attention=8). Save the matching script and set `MODEL_PATH` to the local weights.
SGLang uses Static verification by default. To enable Compact after profiling, set
`SGLANG_RAGGED_VERIFY_MODE=compact` and pass `--speculative-dspark-sps-table-path` when restarting the matching script.

<Tabs>
  <Tab title="910(A3)">

Save as `launch_dspark_a3.sh`. This full-node DSpark example uses the W8A8 checkpoint and ModelSlim draft loading;
the matching DSpark draft weights must be present in that directory.

```bash Command
#!/bin/bash
set -e

MODEL_PATH="${MODEL_PATH:-/path/to/DeepSeek-V4-Flash-0731-w8a8}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-6688}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1
export DEEPEP_HCCL_BUFFSIZE=2048
export SGLANG_DSV4_FP4_EXPERTS=False

python3 -m sglang.launch_server \
    --served-model-name deepseek-v4-flash \
    --trust-remote-code \
    --model-path "${MODEL_PATH}" \
    --tp-size 16 \
    --page-size 128 \
    --device npu \
    --attention-backend dsv4 \
    --watchdog-timeout 9000 \
    --mem-fraction-static 0.7 \
    --prefill-max-requests 160 \
    --max-prefill-tokens 65536 \
    --chunked-prefill-size 131072 \
    --max-running-requests 160 \
    --attn-dp-size 16 \
    --moe-a2a-backend deepep \
    --deepep-mode auto \
    --quantization modelslim \
    --enable-dp-lm-head \
    --kv-cache-dtype bfloat16 \
    --speculative-algorithm DSPARK \
    --speculative-draft-model-path "${MODEL_PATH}" \
    --speculative-draft-model-quantization modelslim \
    --speculative-draft-attention-backend ascend \
    --speculative-num-draft-tokens 6 \
    --speculative-dspark-block-size 5 \
    --cuda-graph-bs-decode 1 2 4 8 10 \
    --host "${HOST}" \
    --port "${PORT}" \
    "$@"
```

For ordinary Static serving:

```bash Command
MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731-w8a8 bash launch_dspark_a3.sh
```

  </Tab>
  <Tab title="950(A5)">

Save as `launch_dspark_a5.sh`. The 950PR/DT Series (SoC name A5) exposes one die per card. This example uses
eight dies, port `8001`, `DEEPEP_HCCL_BUFFSIZE=1600`, and the `0731` checkpoint with
`SGLANG_DSV4_FP4_EXPERTS=True`. Set the checkpoint and SPS-table paths for your deployment. The CPU and sysctl
commands require the privileged container or corresponding host permissions.

<Note>
**950(A5) Compact: pending validation.** Validate SPS profiling, graph replay, accuracy, stability, and performance
on 950(A5) before treating this as a validated Compact deployment.
</Note>

```bash Command
#!/bin/bash
set -e

echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export ASCEND_USE_FIA=1

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1

export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export HCCL_INTRA_DMA_ENABLE=1

export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=160
export DEEPEP_HCCL_BUFFSIZE=1600

export ASCEND_CUSTOM_OPP_PATH="/usr/local/Ascend/extra-ops/vendors/custom_transformer/${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
export LD_LIBRARY_PATH="/usr/local/Ascend/extra-ops/vendors/custom_transformer/op_api/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export SGLANG_ENABLE_WAR_BARRIER=1
export SGLANG_FORCE_COARSE_WAR_BARRIER=1

MODEL_PATH="${MODEL_PATH:-/path/to/DeepSeek-V4-Flash-0731}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8001}"

python3 -m sglang.launch_server \
    --served-model-name deepseek-v4-flash \
    --model-path "$MODEL_PATH" \
    --page-size 128 \
    --tp-size 8 \
    --trust-remote-code \
    --attention-backend dsv4 \
    --device npu \
    --watchdog-timeout 9000 \
    --host "${HOST}" --port "${PORT}" \
    --mem-fraction-static 0.72 \
    --max-running-requests 64 \
    --chunked-prefill-size 65536 \
    --max-prefill-tokens 65536 \
    --cuda-graph-bs-decode 1 2 4 8 10 \
    --kv-cache-dtype auto \
    --enable-dp-lm-head \
    --disable-radix-cache \
    --attn-dp-size 8 \
    --reasoning-parser deepseek-v4 \
    --speculative-algorithm DSPARK \
    --speculative-draft-attention-backend ascend \
    --speculative-num-draft-tokens 6 \
    --speculative-dspark-block-size 5 \
    "$@"
```

For ordinary Static serving:

```bash Command
MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731 bash launch_dspark_a5.sh
```

  </Tab>
</Tabs>

#### DSpark Compact (optional)

Static is the upstream default. For the profiler's default one-dimensional sweep, first run a Static server, then
generate an SPS table, stop the server, and restart in Compact mode with that table. The profiler connects to the
running server; it does not launch one. Profile a separate table for each hardware, checkpoint, quantization,
parallelism, draft width, and graph configuration that changes step cost.

Keep NPU graphs enabled, pipeline parallelism at one, and attention context parallelism at one for these examples.
With DP Attention, retain `--enable-dp-lm-head`. Compact needs trained confidence weights or the runtime's supported
online estimator; Static alone does not require a trained Confidence Head.

**1. Start the Static profiling server.** First start a Static DSpark service using the command for your hardware;
then generate the SPS table in the next step. The default diagonal profiler requires
`SGLANG_DSPARK_ENABLE_SPS_RECORD=1` and `SGLANG_SIMULATE_ACC_LEN=1.0`; these are profiling settings,
not accuracy-evaluation or production defaults.

<Tabs>
  <Tab title="910(A3)">

```bash Command
MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731-w8a8 \
SGLANG_RAGGED_VERIFY_MODE=static \
SGLANG_DSPARK_ENABLE_SPS_RECORD=1 \
SGLANG_SIMULATE_ACC_LEN=1.0 \
bash launch_dspark_a3.sh
```

  </Tab>
  <Tab title="950(A5)">

```bash Command
MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731 \
SGLANG_RAGGED_VERIFY_MODE=static \
SGLANG_DSPARK_ENABLE_SPS_RECORD=1 \
SGLANG_SIMULATE_ACC_LEN=1.0 \
bash launch_dspark_a5.sh
```

  </Tab>
</Tabs>

Wait until the server is ready before starting the profiler. Use a dedicated instance: profiling flushes caches and
aborts its generated load between measurement rounds.

**2. Generate the SPS table.** Keep the Static service running. Use the same SGLang installation to run the profiler
against its endpoint and save the generated JSON table to the output path below.

<Tabs>
  <Tab title="910(A3)">

```bash Command
SPS_TABLE_PATH=/path/to/output/dspark_sps_a3.json
mkdir -p "$(dirname "${SPS_TABLE_PATH}")"

python3 -m sglang.benchmark.dspark_sps_profiler all \
    --base-url http://127.0.0.1:6688 \
    --batch-size 1 2 4 8 10 \
    --out "${SPS_TABLE_PATH}"
```

  </Tab>
  <Tab title="950(A5)">

```bash Command
SPS_TABLE_PATH=/path/to/output/dspark_sps_a5.json
mkdir -p "$(dirname "${SPS_TABLE_PATH}")"

python3 -m sglang.benchmark.dspark_sps_profiler all \
    --base-url http://127.0.0.1:8001 \
    --batch-size 1 2 4 8 10 \
    --out "${SPS_TABLE_PATH}"
```

  </Tab>
</Tabs>

`all` collects measurements, fits the JSON table, and performs the read-back self-check.

Both examples use `--batch-size 1 2 4 8 10`, measured **per DP rank**. Current upstream skips points that exceed
the running-request limit reported by the server. With DP=8 and a 64-request limit on 950(A5), the point `10`
requires 80 requests and is skipped; points through `8` are measured. To measure `10`, raise the server's effective
running-request limit to at least 80 and verify sufficient memory. The sweep must also fit the captured graph range.

**3. Restart in Compact mode.** After the SPS table has been generated, stop the Static service. Clear the profiling
overrides, then restart the matching script in Compact mode with the generated table path:

```bash
unset SGLANG_SIMULATE_ACC_LEN
unset SGLANG_DSPARK_ENABLE_SPS_RECORD
unset SGLANG_DSPARK_DEBUG_DUMP
```

<Tabs>
  <Tab title="910(A3)">

```bash Command
MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731-w8a8 \
SGLANG_RAGGED_VERIFY_MODE=compact \
bash launch_dspark_a3.sh \
    --speculative-dspark-sps-table-path /path/to/output/dspark_sps_a3.json
```

  </Tab>
  <Tab title="950(A5)">

```bash Command
MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731 \
SGLANG_RAGGED_VERIFY_MODE=compact \
bash launch_dspark_a5.sh \
    --speculative-dspark-sps-table-path /path/to/output/dspark_sps_a5.json
```

  </Tab>
</Tabs>

**4. Verify serving and scheduling.** Check the startup log for
`DSpark ragged-verify scheduler enabled`, `mode=compact`, and the intended SPS-table path.
The runtime warns when the cost table is uninitialized and the budget degenerates to verify-all; selecting the mode
alone is not evidence of token-budget savings. Send requests with the same API examples used for Static, then compare
scheduled verification lengths, actual graph sizes, acceptance, TTFT, TPOT, throughput, and completed-request counts.

For a five-token draft block, each Static window contains six positions including the anchor. With three requests,
Compact lengths `[6, 4, 2]` contain 12 logical verification positions instead of 18. Graph padding and DP agreement
can still keep the executed graph size unchanged. Keep prompts, sampling, thinking settings, concurrency, output
limits, and warmup fixed between Static and Compact; leave simulated acceptance unset during these checks.

For the A3 Series optimized configuration and benchmark data, see the
[DeepSeek-V4-Flash Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_flash) page.

### Multi-node PD disaggregation deployment

For prefill-decode disaggregation on multiple nodes, see the
[DeepSeek-V4-Flash Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_flash) page.

### HiCache L2 and L3 (optional)

HiCache extends prefix KV caching from NPU memory (L1) to host memory (L2), with an optional storage backend (L3).
It benefits repeated prefixes in long-context and multi-turn workloads; Compact changes decode verification work.
Size host memory for the whole deployment, including every worker's cache pools.

For L2 on Ascend, append the following arguments to the 910(A3) launch script. Use the Ascend `kernel_ascend` I/O backend
and let the runtime select its compatible memory layout. For 950(A5), first remove `--disable-radix-cache` from its
launch script before enabling HiCache.

```bash Command
MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731-w8a8 \
bash launch_dspark_a3.sh \
    --enable-hierarchical-cache \
    --hicache-ratio 2 \
    --hicache-io-backend kernel_ascend \
    --hicache-write-policy write_through
```

`--hicache-write-policy` controls when device KV cache is backed up to host memory. This example explicitly uses
the default `write_through` policy, which proactively backs up cached KV for later reuse.

L2 requires no storage-backend flag. For L3, configure the chosen backend and additionally pass
`--hicache-storage-backend file`, `mooncake`, or another backend supported by the installed runtime. The `file` backend
uses node-local storage by default; set `SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR` to a mounted directory with sufficient
capacity when using it in a container. A storage-backend flag alone does not configure a remote storage service.

For backend setup, write and prefetch policies, and cache-hit validation, see
[HiCache Best Practices](/docs/advanced_features/hicache_best_practices). Keep cache settings identical when comparing
Static and Compact. Validate their combined configuration on the selected hardware; 950(A5) Compact remains pending validation.

## Functional verification

The launch command runs the server in the foreground. Loading the weights and capturing graphs takes a few minutes.
Once the logs print `The server is fired up and ready to roll!`, open another terminal on the host (or run
`docker exec -it sglang-deepseek-v4-flash bash` to enter another container session; replace the container name if you
changed `NAME` during installation) and invoke the model. The launch scripts set the served model name to
`deepseek-v4-flash`; set `HOST` and `PORT` for 910(A3) (`127.0.0.1:6688`) or 950(A5) (`127.0.0.1:8001`):

```shell
curl http://127.0.0.1:6688/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

Expected result: an HTTP 200 response with the generated text containing "Paris".

<Tip>
The commands on this page assume the default service address `127.0.0.1:6688` of the single-node deployments above. If you
started the service with a different `--host` or `--port` (for example, the multi-node PD disaggregation deployment),
replace the address in these commands accordingly.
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

For Static/Compact accuracy comparisons, leave `SGLANG_SIMULATE_ACC_LEN` unset and keep prompts, sampling parameters,
reasoning settings, and generation limits identical. Confirm normal completion, cancellation, and subsequent requests.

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

Compare Static and Compact with the same workload, warmup, cache settings, and concurrency. Record acceptance,
verification lengths, executed graph sizes, TTFT, TPOT, throughput, and completed-request counts. Fewer logical verify
tokens do not guarantee a smaller graph or lower end-to-end latency.

## Best practices

### Best practice configuration reference

For complete optimal configurations with deployment scripts and benchmark commands, see the
[DeepSeek-V4-Flash Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_flash) page.

## Performance tuning

For the full list of supported features, see [Supported features](#supported-features). For detailed optimization
guidance, see [Optimization on Ascend NPU](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning).

## FAQ

For common environment, installation, and general parameter issues, please refer to the [Ascend NPU FAQ](/docs/hardware-platforms/ascend-npus/faq).
