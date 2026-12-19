---
title: "DeepSeek-V4.1-Flash"
metatags:
  description: "Deploy DeepSeek-V4.1-Flash on Ascend A3 Series and 950PR/DT Series NPUs with SGLang, including DSpark Static/Compact speculative decoding, Mooncake PD, and HiCache."
tag: NEW
---

## Introduction

DeepSeek-V4.1-Flash is a multimodal Mixture-of-Experts (MoE) model developed by DeepSeek, with 552B backbone
parameters and support for context lengths of up to one million tokens. It uses a Causal Encoder-Decoder architecture
and activates 8B parameters per token during prefill and 16B during decode. This guide uses language-model-only mode,
so image inputs are not enabled. For more model details, see the
[DeepSeek-V4.1-Flash technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash).

This guide covers DeepSeek-V4.1-Flash deployment on A3 Series and 950PR/DT Series (A5) NPUs with SGLang, including
a unified service setup with optional DSpark Static or Compact speculative decoding, an optional Mooncake
Prefill-Decode (PD) setup, and HiCache L3.

Compact combines confidence estimates with a profiled steps-per-second (SPS) cost table to select per-request
draft-prefix lengths and pack them for target verification, reducing logical verification work. The Compact workflow
in this document is scoped to single-node unified deployment on A3 Series and 950PR/DT Series (A5) NPUs.

## Configuration summary

The following table summarizes the A3 and A5 script settings. For parameter details, see the Ascend
[Parameter Reference](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning#parameter-reference) and
[Feature Compatibility](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning#feature-compatibility).

| Area | A3 Series | 950PR/DT Series (A5) |
|------|-----------|----------------------|
| Hardware | 16 NPUs per node | 8 NPUs per node |
| Attention | `--attention-backend dsv4` | `--attention-backend dsv4` |
| Tensor parallelism | `--tp-size "$TP_SIZE"` (`TP_SIZE` is set from the total NPU count) | `--tp-size "$TP_SIZE"` (`TP_SIZE` is set from the total NPU count) |
| Attention data parallelism | `--attn-dp-size "$DP_SIZE"` (`DP_SIZE` is set from the total NPU count) | `--attn-dp-size "$DP_SIZE"` (`DP_SIZE` is set from the total NPU count) |
| MoE communication | `--moe-a2a-backend deepep` and `--deepep-mode auto` | `--moe-a2a-backend deepep` and `--deepep-mode auto` |
| DP language-model head | `--enable-dp-lm-head` | `--enable-dp-lm-head` |
| NPU graph decode batch sizes | `--cuda-graph-bs-decode 1 2 4 8 16 25` | `--cuda-graph-bs-decode 1 2 4 8 16 25` |
| DSpark (Static) | Disabled by default (`ENABLE_DSPARK=1` to enable). Also sets draft-model quantization to `modelslim` and draft KV cache dtype to `bf16`. | Disabled by default (`ENABLE_DSPARK=1` to enable); optional arguments are included in the script. |
| DSpark Compact | `ENABLE_DSPARK=1 SGLANG_RAGGED_VERIFY_MODE=compact` with `--speculative-dspark-sps-table-path`. See [DSpark Compact](#dspark-compact-optional). | `ENABLE_DSPARK=1 SGLANG_RAGGED_VERIFY_MODE=compact` with `--speculative-dspark-sps-table-path`. See [DSpark Compact](#dspark-compact-optional). |

## Prerequisites

### Environment

Prepare an A3 Series host with 16 NPUs per node or a 950PR/DT Series (A5) host with 8 NPUs per node. Install a
compatible Ascend driver, CANN, TorchNPU, ATB, and custom operators, then run the setup and launch commands inside the
prepared Ascend environment. Use an SGLang checkout that supports DeepSeek-V4.1-Flash and the dsv4 NPU attention
backend. Keep the same SGLang revision and model checkpoint available at the same paths on every node.

### Model weights

Select the checkpoint for your hardware: [DeepSeek-V4.1-Flash-1017-w4a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8)
for A3, or the [DeepSeek-V4.1-Flash-1017 checkpoint](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017)
for A5 (950PR/DT Series). Set `MODEL_PATH` to the directory containing the selected checkpoint. Replace the placeholder
path in the script with the checkpoint directory available in your environment. For multi-node deployments, make the
checkpoint accessible at the same path on every node.

## Installation

<Warning>
Ensure sufficient disk space before pulling images. The Docker image requires at least **30GB** of free space.
</Warning>

The dependencies required for the NPU runtime environment are integrated into platform-specific Docker images. Pull the image for your hardware and create a container using the corresponding command below. For host setup and further container options, see the [SGLang Installation with NPU Support](</docs/hardware-platforms/ascend-npus/getting-started/installation#create-docker-container>) guide.

<Tabs>
  <Tab title="A3 Series">

```shell

NAME=sglang-deepseek-v4.1-flash

# pull image
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-dsv41-1

# create container
docker run -itd --shm-size=16g --name "$NAME" \
    --privileged=true --net=host \
    -e ASCEND_VISIBLE_DEVICES=0-15 \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
    --entrypoint=bash \
    swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-dsv41-1

# enter container
docker exec -it "$NAME" bash
```

  </Tab>
  <Tab title="950PR/DT Series">

```shell

NAME=sglang-deepseek-v4.1-flash

# pull image
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B061

# create container
docker run -itd --shm-size=16g --name "$NAME" \
    --privileged=true --net=host \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
    --entrypoint=bash \
    swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B061

# enter container
docker exec -it "$NAME" bash
```

  </Tab>
</Tabs>

<Tip>
- If the model weights are stored on the host, mount their directory into the container, for example: `-v /path/to/models:/models`.
- Set `NAME` to your preferred container name before running the commands.
</Tip>

<Note>
DSpark Compact requires an SGLang build that includes NPU V4.1 ragged verification and
`sglang.benchmark.dspark_sps_profiler`, together with `sgl_kernel_npu >= 2026.12.0.post3` and matching CANN, TorchNPU,
and Triton-Ascend dependencies. Compact also needs confidence estimates, supplied by trained Confidence Head weights
or an online acceptance estimator supported by the runtime.
</Note>

## Online service deployment

### Unified deployment: single-node and multi-node

<table>
  <thead>
    <tr>
      <th style={{ whiteSpace: "nowrap" }}>Parameter</th>
      <th>Single-node deployment</th>
      <th>Multi-node deployment</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{ whiteSpace: "nowrap" }}><code>MODEL_PATH</code></td>
      <td>Download the checkpoint for your hardware from <a href="#model-weights">Model weights</a>, then set <code>MODEL_PATH</code> to its directory as accessible from inside the container. For multi-node deployments, make this path accessible inside every node's container.</td>
      <td>Same as the single-node deployment.</td>
    </tr>
    <tr>
      <td style={{ whiteSpace: "nowrap" }}><code>NODE_IPS</code></td>
      <td>List the node's communication IP, for example <code>{"NODE_IPS=(\"192.168.25.209\")"}</code>.</td>
      <td>List all node communication IPs in the same order on every node, for example <code>{"NODE_IPS=(\"192.168.25.209\" \"192.168.25.212\")"}</code>. Do not include port numbers.</td>
    </tr>
    <tr>
      <td style={{ whiteSpace: "nowrap" }}><code>NODE_RANK</code></td>
      <td>Set <code>NODE_RANK=0</code>.</td>
      <td>Set the rank separately on each node according to its position in <code>NODE_IPS</code>. For the example above, use <code>NODE_RANK=0</code> on <code>192.168.25.209</code> and <code>NODE_RANK=1</code> on <code>192.168.25.212</code>.</td>
    </tr>
    <tr>
      <td style={{ whiteSpace: "nowrap" }}><code>HCCL_IF</code></td>
      <td>The single-node example uses <code>{"HCCL_IF=\"lo\""}</code>. To inspect available interfaces, run <code>ip -br addr</code>. To check the route to a peer, run <code>ip route get &lt;peer-node-ip&gt;</code>; use the interface shown after <code>dev</code> as <code>HCCL_IF</code>.</td>
      <td>Set <code>HCCL_IF</code> separately on each node to its local interface for HCCL communication. For example, configure the interface on <code>192.168.25.209</code> on that node, and the interface on <code>192.168.25.212</code> on the other node. Interface names may be the same or different, depending on the cluster configuration.</td>
    </tr>
    <tr>
      <td style={{ whiteSpace: "nowrap" }}><code>GLOO_SOCKET_IFNAME</code></td>
      <td>The script defaults to <code>lo</code>. For multi-node deployments, set this to an available interface for GLOO communication, for example <code>{"export GLOO_SOCKET_IFNAME=\"<interface>\""}</code>.</td>
      <td>Set this separately on each node to that node's local interface for GLOO communication. Run <code>ip route get &lt;peer-node-ip&gt;</code> and use the interface shown after <code>dev</code>; set it with <code>{"export GLOO_SOCKET_IFNAME=\"<interface>\""}</code>. The interface can differ between nodes.</td>
    </tr>
  </tbody>
</table>

<Tabs>
  <Tab title="A3 Series">

Save as `launch_dsv41_a3.sh`. This script supports both single-node and multi-node deployments. Configure `NODE_IPS`, `NODE_RANK`, `HCCL_IF`, and `GLOO_SOCKET_IFNAME` as described above. Replace the model checkpoint path with the path available in your environment.

```shell
# Host settings
if [[ -w /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
  echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null
fi
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

# Runtime environment variables
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_BUFFSIZE=400

# Configure build caches for the modified SGLang code
export TORCH_EXTENSIONS_DIR="$(mktemp -d /tmp/dsv41-jit.XXXXXX)"
export CANN_OP_BUILDER_NO_FPRINT_CACHE=1
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# Optional MemFabric settings
if [[ -f /usr/local/memfabric_hybrid/set_env.sh ]]; then
  source /usr/local/memfabric_hybrid/set_env.sh
fi

# DeepEP settings
export DEEPEP_HCCL_BUFFSIZE=1800
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=150

# DeepSeek-V4.1 optimization settings
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

# Model and distributed deployment settings
export MODEL_PATH="${MODEL_PATH:-/path/to/DeepSeek-V4.1-Flash-1017-w4a8}"
SERVED_MODEL_NAME="dsv41"
NUM_NPUS_PER_NODE=16
PORT=30000
DIST_PORT=5567

# Single-node example
NODE_IPS=("192.168.25.209")
NODE_RANK=0
HCCL_IF="lo"
NNODES="${#NODE_IPS[@]}"
if (( NNODES < 1 )); then
  echo "ERROR: NODE_IPS must contain at least one IP" >&2
  exit 1
fi
TOTAL_NPUS=$((NNODES * NUM_NPUS_PER_NODE))
TP_SIZE="$TOTAL_NPUS"
DP_SIZE="$TOTAL_NPUS"
MASTER_ADDR="${NODE_IPS[0]}"
DIST_INIT_ADDR="${MASTER_ADDR}:${DIST_PORT}"
export HCCL_SOCKET_IFNAME="$HCCL_IF"
DSPARK_ARGS=()

# Speculative decoding (DSpark)
ENABLE_DSPARK="${ENABLE_DSPARK:-0}"
if [[ "$ENABLE_DSPARK" == "1" ]]; then
  export SGLANG_RAGGED_VERIFY_MODE="${SGLANG_RAGGED_VERIFY_MODE:-static}"
  export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

  DSPARK_ARGS+=(
    --speculative-algorithm DSPARK
    --speculative-draft-attention-backend ascend
    --speculative-num-draft-tokens 6
    --speculative-dspark-block-size 5
    --speculative-draft-model-quantization modelslim
    --speculative-draft-kv-cache-dtype bf16
  )
fi

# Launch the SGLang server
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --tp-size "$TP_SIZE" \
  --nnodes "$NNODES" \
  --node-rank "$NODE_RANK" \
  --dist-init-addr "$DIST_INIT_ADDR" \
  --page-size 128 \
  --trust-remote-code \
  --attention-backend dsv4 \
  --device npu \
  --attn-dp-size "$DP_SIZE" \
  --enable-dp-lm-head \
  --watchdog-timeout 9000 \
  --max-running-requests 200 \
  --mem-fraction-static 0.83 \
  --max-prefill-tokens 131072 \
  --chunked-prefill-size 131072 \
  --kv-cache-dtype auto \
  --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}' \
  --reasoning-parser deepseek-v4 \
  --language-model-only \
  --moe-a2a-backend deepep \
  --deepep-mode auto \
  --enable-metrics \
  --cuda-graph-bs-decode 1 2 4 8 16 25 \
  "${DSPARK_ARGS[@]}" \
  "$@"
```

  </Tab>
  <Tab title="950PR/DT Series">

Save as `launch_dsv41_a5.sh`. This script runs prefill and decode together in one SGLang service; it does not use PD disaggregation. Each node has 8 NPUs. Before launching, update the script's model path, node IP list, node rank, and HCCL and GLOO interfaces as described above. Set `NNODES` from the number of IP addresses in `NODE_IPS`; the script calculates `TP_SIZE` and `DP_SIZE` from the total number of NPUs. For a multi-node deployment, run the configured script on every node, using the same `NODE_IPS` list and the appropriate `NODE_RANK`, `HCCL_IF`, and `GLOO_SOCKET_IFNAME` for each node.

```shell

# Host settings
if [[ -w /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
  echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null
fi
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

# Runtime environment variables
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING || true
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_BUFFSIZE=400

# Initialize CANN and ATB
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# Optional MemFabric settings
if [[ -f /usr/local/memfabric_hybrid/set_env.sh ]]; then
  source /usr/local/memfabric_hybrid/set_env.sh
fi

# DeepEP settings
export DEEPEP_HCCL_BUFFSIZE=1800
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=150

# DeepSeek-V4.1 optimization settings
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

# Model and distributed deployment settings
export MODEL_PATH="${MODEL_PATH:-/path/to/DeepSeek-V4.1-Flash-1017}"
SERVED_MODEL_NAME="dsv41"
NUM_NPUS_PER_NODE=8
PORT=30000
DIST_PORT=5567

# Single-node example
NODE_IPS=("192.168.25.209")
NODE_RANK=0
HCCL_IF="lo"
NNODES="${#NODE_IPS[@]}"
if (( NNODES < 1 )); then
  echo "ERROR: NODE_IPS must contain at least one IP" >&2
  exit 1
fi
TOTAL_NPUS=$((NNODES * NUM_NPUS_PER_NODE))
TP_SIZE="$TOTAL_NPUS"
DP_SIZE="$TOTAL_NPUS"
MASTER_ADDR="${NODE_IPS[0]}"
DIST_INIT_ADDR="${MASTER_ADDR}:${DIST_PORT}"
export HCCL_SOCKET_IFNAME="$HCCL_IF"
DSPARK_ARGS=()

# Speculative decoding (DSpark)
ENABLE_DSPARK="${ENABLE_DSPARK:-0}"
if [[ "$ENABLE_DSPARK" == "1" ]]; then
  export SGLANG_RAGGED_VERIFY_MODE="${SGLANG_RAGGED_VERIFY_MODE:-static}"
  export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

  DSPARK_ARGS+=(
    --speculative-algorithm DSPARK
    --speculative-draft-attention-backend ascend
    --speculative-num-draft-tokens 6
    --speculative-dspark-block-size 5
  )
fi

# Launch the SGLang server
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --tp-size "$TP_SIZE" \
  --nnodes "$NNODES" \
  --node-rank "$NODE_RANK" \
  --dist-init-addr "$DIST_INIT_ADDR" \
  --page-size 128 \
  --trust-remote-code \
  --attention-backend dsv4 \
  --device npu \
  --attn-dp-size "$DP_SIZE" \
  --enable-dp-lm-head \
  --watchdog-timeout 9000 \
  --max-running-requests 200 \
  --mem-fraction-static 0.83 \
  --max-prefill-tokens 131072 \
  --chunked-prefill-size 131072 \
  --kv-cache-dtype auto \
  --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}' \
  --reasoning-parser deepseek-v4 \
  --language-model-only \
  --moe-a2a-backend deepep \
  --deepep-mode auto \
  --enable-metrics \
  --cuda-graph-bs-decode 1 2 4 8 16 25 \
  "${DSPARK_ARGS[@]}" \
  "$@"
```

  </Tab>
</Tabs>

#### DSpark Compact (optional)

When `ENABLE_DSPARK=1`, Static verification is the default. For the profiler's default one-dimensional sweep, first run a Static DSpark server, then generate an SPS table, stop the server, and restart in Compact mode with that table. The profiler connects to the running server; it does not launch one. Profile a separate table for each hardware, checkpoint, quantization, parallelism, draft width, and graph configuration that changes step cost.

Keep NPU decode graphs enabled, pipeline parallelism at one, and attention context parallelism at one for these examples. With DP attention, retain `--enable-dp-lm-head`. Compact needs trained confidence weights or the runtime's supported online estimator; Static alone does not require a trained Confidence Head.

**1. Start the Static profiling server.** First start a Static DSpark service using the unified launch script for your hardware (`ENABLE_DSPARK=1`); then generate the SPS table in the next step. The default diagonal profiler requires `SGLANG_DSPARK_ENABLE_SPS_RECORD=1` and `SGLANG_SIMULATE_ACC_LEN=1.0`; these are profiling settings, not accuracy-evaluation or production defaults.

<Tabs>
  <Tab title="A3 Series">

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017-w4a8 \
ENABLE_DSPARK=1 \
SGLANG_RAGGED_VERIFY_MODE=static \
SGLANG_DSPARK_ENABLE_SPS_RECORD=1 \
SGLANG_SIMULATE_ACC_LEN=1.0 \
bash launch_dsv41_a3.sh
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017 \
ENABLE_DSPARK=1 \
SGLANG_RAGGED_VERIFY_MODE=static \
SGLANG_DSPARK_ENABLE_SPS_RECORD=1 \
SGLANG_SIMULATE_ACC_LEN=1.0 \
bash launch_dsv41_a5.sh
```

  </Tab>
</Tabs>

Wait until the server is ready before starting the profiler. Use a dedicated instance: profiling flushes caches and aborts its generated load between measurement rounds.

**2. Generate the SPS table.** Keep the Static service running. Use the same SGLang installation to run the profiler against its endpoint (`http://127.0.0.1:30000`) and save the generated JSON table to the output path below.

<Tabs>
  <Tab title="A3 Series">

```bash
SPS_TABLE_PATH=/path/to/output/dspark_sps_dsv41_a3.json
mkdir -p "$(dirname "${SPS_TABLE_PATH}")"

python3 -m sglang.benchmark.dspark_sps_profiler all \
    --base-url http://127.0.0.1:30000 \
    --batch-size 1 2 4 8 16 25 \
    --out "${SPS_TABLE_PATH}"
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash
SPS_TABLE_PATH=/path/to/output/dspark_sps_dsv41_a5.json
mkdir -p "$(dirname "${SPS_TABLE_PATH}")"

python3 -m sglang.benchmark.dspark_sps_profiler all \
    --base-url http://127.0.0.1:30000 \
    --batch-size 1 2 4 8 16 25 \
    --out "${SPS_TABLE_PATH}"
```

  </Tab>
</Tabs>

`all` collects measurements, fits the JSON table, and performs the read-back self-check.

Both examples pass `--batch-size 1 2 4 8 16 25` to match `--cuda-graph-bs-decode`, measured **per DP rank**. Current upstream skips points that exceed the running-request limit reported by the server. With `--max-running-requests 200`, 950PR/DT Series (DP=8) measures through `25`, whereas A3 Series (DP=16) measures through `8` and skips `16` (256 requests) and `25` (400 requests). To measure `16` or `25` on A3, raise `--max-running-requests` accordingly and verify sufficient memory. The sweep must also fit the captured graph range.

**3. Restart in Compact mode.** After the SPS table has been generated, stop the Static service. Clear the profiling overrides, then restart the matching script in Compact mode with the generated table path:

```bash
unset SGLANG_SIMULATE_ACC_LEN
unset SGLANG_DSPARK_ENABLE_SPS_RECORD
unset SGLANG_DSPARK_DEBUG_DUMP
```

<Tabs>
  <Tab title="A3 Series">

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017-w4a8 \
ENABLE_DSPARK=1 \
SGLANG_RAGGED_VERIFY_MODE=compact \
bash launch_dsv41_a3.sh \
    --speculative-dspark-sps-table-path /path/to/output/dspark_sps_dsv41_a3.json
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017 \
ENABLE_DSPARK=1 \
SGLANG_RAGGED_VERIFY_MODE=compact \
bash launch_dsv41_a5.sh \
    --speculative-dspark-sps-table-path /path/to/output/dspark_sps_dsv41_a5.json
```

  </Tab>
</Tabs>

**4. Verify serving and scheduling.** Check the startup log for `DSpark ragged-verify scheduler enabled`, `mode=compact`, and the intended SPS-table path. The runtime warns when the cost table is uninitialized and the budget degenerates to verify-all; selecting the mode alone is not evidence of token-budget savings. Send requests with the same API examples used for Static, then compare scheduled verification lengths, actual graph sizes, acceptance, TTFT, TPOT, throughput, and completed-request counts.

For a five-token draft block, each Static window contains six positions including the anchor. With three requests, Compact lengths `[6, 4, 2]` contain 12 logical verification positions instead of 18. Graph padding and DP agreement can still keep the executed graph size unchanged. Keep prompts, sampling, thinking settings, concurrency, output limits, and warmup fixed between Static and Compact; leave simulated acceptance unset during these checks.

### Mooncake PD disaggregation

Before running the script for your hardware, fill in these values:

- Set `MODEL_PATH` to the directory where you downloaded and extracted the model weights listed in the table below.
- Set `P_IPS` and `D_IPS` to the Prefill and Decode node IPs. Set `P_IFS` and `D_IFS` to the matching HCCL interface names on those nodes.
- For A5, set `CANNBOTDSL_CACHE_DIR` to a writable cache directory. Replace the Prefill IP in `ASCEND_MF_STORE_URL` with the same address used in `P_IPS`; change port `31001` only if your MemFabric service uses a different port.
- Use the following container images for Mooncake PD:

<table>
    <thead>
      <tr>
        <th>Hardware</th>
        <th>Image</th>
        <th>Model weights</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>A3</td>
        <td style={{ overflowWrap: "anywhere" }}>swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B061</td>
        <td><a href="https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8">DeepSeek-V4.1-Flash-1017-w4a8</a></td>
      </tr>
      <tr>
        <td>A5</td>
        <td style={{ overflowWrap: "anywhere" }}>swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B061</td>
        <td><a href="https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017">DeepSeek-V4.1-Flash-1017</a></td>
      </tr>
    </tbody>
</table>

<Tabs>
  <Tab title="A3 Series">

```bash
# Host setup
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

# Clear inherited HCCL settings
unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

# Load runtime environments and set runtime options
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1

# DeepSeek-V4.1 optimization settings
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072
export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1

# Speculative decoding settings
export SGLANG_RAGGED_VERIFY_MODE=static

# DeepEP and logging settings
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16
export TRANSFORMERS_VERBOSITY=error

# Model path
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017-w4a8
SERVED_MODEL_NAME=dsv41

# Node IPs and HCCL interfaces
P_IPS=("<A3_PREFILL_IP>")
P_IFS=("<PREFILL_HCCL_INTERFACE>")
D_IPS=("<A3_DECODE_IP>")
D_IFS=("<DECODE_HCCL_INTERFACE>")
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MF_PROTOCOL=device_sdma
export MC_USE_TENT=1
export MC_TENT_CONF="$ROOT/memfabric_tent.json"
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true

# Calculate parallelism and distributed addresses
NUM_NPUS_PER_NODE=16
P_NNODES=${#P_IPS[@]}
D_NNODES=${#D_IPS[@]}
P_TP_SIZE=$(( P_NNODES * NUM_NPUS_PER_NODE ))
D_TP_SIZE=$(( D_NNODES * NUM_NPUS_PER_NODE ))
P_DP_SIZE=8
D_DP_SIZE=8
P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"
P_DIST_INIT="${P_MASTER}:5567"
D_DIST_INIT="${D_MASTER}:5569"

LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0

# Launch Prefill service on matching node
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=384

    export SGLANG_ENABLE_WAR_BARRIER=1
    export SGLANG_FORCE_COARSE_WAR_BARRIER=1
    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --page-size 128 \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${P_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${P_DIST_INIT} \
      --tp-size 16 \
      --attn-dp-size 8 \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode prefill \
      --disaggregation-transfer-backend mooncake \
      --disaggregation-bootstrap-port 8998 \
      --trust-remote-code \
      --attention-backend dsv4 \
      --tokenizer-worker-num 16 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 16 \
      --mem-fraction-static 0.90 \
      --kv-cache-dtype auto \
      --max-prefill-tokens 131072 \
      --chunked-prefill-size 8192 \
      --moe-a2a-backend deepep \
      --deepep-mode auto \
      --disable-prefill-cuda-graph \
      --enable-metrics \
      --language-model-only \
      --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"], "quantization_config": null}' \
      --speculative-algorithm DSPARK \
      --speculative-draft-model-path "${MODEL_PATH}" \
      --speculative-draft-model-quantization modelslim \
      --speculative-dspark-block-size 3
    exit 1
  fi
done

# Launch Decode service on matching node
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=256
    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${D_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${D_DIST_INIT} \
      --tp-size 16 \
      --attn-dp-size 8 \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode decode \
      --disaggregation-transfer-backend mooncake \
      --trust-remote-code \
      --attention-backend dsv4 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 32 \
      --mem-fraction-static 0.85 \
      --moe-a2a-backend deepep \
      --deepep-mode low_latency \
      --cuda-graph-bs-decode 1 2 4 8 10 12 \
      --tokenizer-worker-num 8 \
      --enable-metrics \
      --language-model-only \
      --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"], "quantization_config": null}' \
      --speculative-algorithm DSPARK \
      --speculative-draft-model-path "${MODEL_PATH}" \
      --speculative-draft-model-quantization modelslim \
      --speculative-dspark-block-size 3

    exit 1
  fi
done

# No matching node found
echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash
# Host setup
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

# Clear HCCL environment
unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

# Load runtime environments and set runtime options
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/memfabric_hybrid/set_env.sh
source /usr/local/Ascend/ascend-toolkit/latest/vendors/dsv41a3_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/vendors/dsv41a3cmp_transformer/bin/set_env.bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1

# DeepSeek-V4.1 optimization settings
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_GRAPH_MAX_SEQ=131072
export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1

# Speculative decoding settings
export SGLANG_RAGGED_VERIFY_MODE=static

# Mooncake and MemFabric settings
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MF_PROTOCOL=device_urma
export MC_USE_TENT=1
export MC_TENT_CONF="$ROOT/memfabric_tent.json"
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
export MF_HYBM_USE_VMM_SEGMENT=1
export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"

# DeepEP
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export TRANSFORMERS_VERBOSITY=error

# cache
export CANNBOTDSL_CACHE_DIR=/path/to/cannbotdsl-cache

# Model and node configuration
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017
SERVED_MODEL_NAME=dsv4
P_IPS=("<A5_PREFILL_IP>")
P_IFS=("<A5_PREFILL_HCCL_INTERFACE>")
D_IPS=("<A5_DECODE_IP>")
D_IFS=("<A5_DECODE_HCCL_INTERFACE>")
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-data0.3001}"
export ASCEND_MF_STORE_URL="tcp://<A5_PREFILL_IP>:31001"
NUM_NPUS_PER_NODE=16
P_NNODES=${#P_IPS[@]}
D_NNODES=${#D_IPS[@]}
P_TP_SIZE=$(( P_NNODES * NUM_NPUS_PER_NODE ))
D_TP_SIZE=$(( D_NNODES * NUM_NPUS_PER_NODE ))
P_DP_SIZE=8
D_DP_SIZE=8

# Distributed initialization and local node detection
P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"
P_DIST_INIT="${P_MASTER}:5567"
D_DIST_INIT="${D_MASTER}:5569"
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

# Launch Prefill on a matching node
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=1500
    export SGLANG_ENABLE_WAR_BARRIER=1
    export SGLANG_FORCE_COARSE_WAR_BARRIER=1
    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --page-size 128 \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${P_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${P_DIST_INIT} \
      --tp-size 8 \
      --attn-dp-size 8 \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode prefill \
      --disaggregation-transfer-backend mooncake \
      --disaggregation-bootstrap-port 8998 \
      --trust-remote-code \
      --attention-backend dsv4 \
      --tokenizer-worker-num 16 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 16 \
      --mem-fraction-static 0.85 \
      --kv-cache-dtype auto \
      --max-prefill-tokens 131072 \
      --chunked-prefill-size 8192 \
      --moe-a2a-backend deepep \
      --deepep-mode auto \
      --disable-decode-cuda-graph \
      --disable-prefill-cuda-graph \
      --enable-metrics \
      --language-model-only \
      --disable-radix-cache \
      --speculative-algorithm DSPARK \
      --speculative-draft-model-path "${MODEL_PATH}" \
      --speculative-dspark-block-size 6 \
    exit 1
  fi
done

# Launch Decode on a matching node
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=1500
    export MC_TENT_CONF="$ROOT/memfabric_tent_d.json"
    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${D_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${D_DIST_INIT} \
      --tp-size 8 \
      --swa-prefix-tails 8 \
      --attn-dp-size 8 \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode decode \
      --disaggregation-transfer-backend mooncake \
      --trust-remote-code \
      --attention-backend dsv4 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 32 \
      --mem-fraction-static 0.85 \
      --moe-a2a-backend deepep \
      --deepep-mode low_latency \
      --cuda-graph-bs-decode 1 2 4 \
      --tokenizer-worker-num 8 \
      --enable-metrics \
      --language-model-only \
      --speculative-algorithm DSPARK \
      --speculative-draft-model-path "${MODEL_PATH}" \
      --speculative-dspark-block-size 6 \
    exit 1
  fi
done
# Report when no node IP matches
echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1
```

  </Tab>
</Tabs>

Place each configuration file in the same directory as the Mooncake PD launch script on the corresponding machine. Both PD machines need the launch script and their configuration file. For A3, save the configuration as `memfabric_tent.json` on both machines and set `rpc_server_hostname` to that machine's IP. For A5, save `memfabric_tent.json` on the Prefill machine with its IP, and save `memfabric_tent_d.json` on the Decode machine with its IP. The scripts load these files from their own directory.

```json
{
  "metadata_type": "p2p",
  "rpc_server_hostname": "<PREFILL_OR_DECODE_NODE_IP>",
  "rpc_server_port": 0,
  "log_level": "info",
  "transports": {
    "memfabric": {"enable": true},
    "ascend_direct": {"enable": false},
    "rdma": {"enable": false},
    "tcp": {"enable": false},
    "shm": {"enable": false},
    "gds": {"enable": false},
    "hp_tcp": {"enable": false},
    "fabric": {"enable": false},
    "mnnvl": {"enable": false},
    "nvlink": {"enable": false}
  },
  "policy": [{
    "name": "default_memory",
    "segment_type": "memory",
    "transports": ["memfabric"]
  }]
}
```

### Start the Router

Run the Router on a host that can reach both workers. Replace `<PREFILL_IP>` and `<DECODE_IP>` with the addresses in `P_IPS` and `D_IPS`. The Router listens on localhost at port `6688`, so send client requests from the same host to the Router endpoint.

```bash
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
unset ALL_PROXY all_proxy

sgl-router \
    --model-id dsv41 \
    --no-tokenizer \
    --worker-urls http://<PREFILL_IP>:30000 http://<DECODE_IP>:30000 \
    --host 127.0.0.1 \
    --port 6688
```

### HiCache with Mooncake storage

This example configures HiCache with Mooncake storage as an L3 tier. Set `HICACHE_RATIO` for your workload, replace the IP placeholders and backend tag, and use a Mooncake-compatible SGLang/Ascend environment.


```bash
--enable-hierarchical-cache \
  --hicache-ratio "$HICACHE_RATIO" \
  --hicache-io-backend kernel_ascend \
  --hicache-mem-layout page_first \
  --hicache-write-policy write_through \
  --hicache-storage-backend mooncake \
  --hicache-storage-backend-extra-config '{"master_server_address":"<IP>:50193","master_metrics_port":19193,"metadata_server":"P2PHANDSHAKE","protocol":"ascend","global_segment_size":"8gb","local_hostname":"<IP>","extra_backend_tag":"dsv41-a5-hicache-l3"}' \
  --hicache-storage-prefetch-policy timeout
```

## Functional verification

After the service starts, invoke the model by sending a prompt. Before running the command, set `HOST` to the server host address and `PORT` to the service port. For a multi-node deployment, use the address of the service endpoint reachable from the client, typically the rank-0 node (`MASTER_ADDR`).

```bash
# Set HOST to the server host address (for example, localhost).
# Set PORT to the listening port of the endpoint you are requesting: 30000 for a unified SGLang service or 6688 for the Mooncake PD Router shown above.
HOST=localhost
PORT=30000

curl "http://${HOST}:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "dsv41",
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

Expected result: an HTTP 200 response with the generated text containing "Paris".

<Tip>
The commands on this page assume the default service address `127.0.0.1:30000` of the single-node deployment above. If you
started the service with a different `--host` or `--port`, replace the address in these commands accordingly.
</Tip>

Once the server prints `The server is fired up and ready to roll!` in the logs, it is ready to accept requests. For more testing examples (health checks, Generate, Chat Completions, and port usage), see [Testing the Service](/docs/hardware-platforms/ascend-npus/getting-started/installation#testing-the-service).

## Accuracy evaluation

A quick accuracy check on GSM8K with `sgl-eval`:

```shell
sgl-eval run gsm8k \
  --base-url http://127.0.0.1:30000/v1 \
  --num-examples 10 --max-tokens 16384
```

If the shell reports `sgl-eval: command not found`, install it with `pip install sgl-eval==0.1.3` and run the command
again. If you do not want to change the server's Python environment, install it in an isolated venv instead; see
[How to install sgl-eval in an isolated venv](/docs/hardware-platforms/ascend-npus/faq#10-how-to-install-sgl-eval-in-an-isolated-venv)
in the FAQ. For multi-node deployment, use the service address reachable from the client.

For accuracy evaluation methods and datasets, see [Accuracy Evaluation on Ascend NPU](/docs/hardware-platforms/ascend-npus/evaluation/accuracy_evaluation).

For Static/Compact accuracy comparisons, leave `SGLANG_SIMULATE_ACC_LEN` unset and keep prompts, sampling parameters,
reasoning settings, and generation limits identical. Confirm normal completion, cancellation, and subsequent requests.

### Accuracy tests

DeepSeek-V4.1-Flash accuracy scores on Ascend A3 Series and 950PR/DT Series (A5):

<table style={{ width: "100%", borderCollapse: "collapse", tableLayout: "fixed" }}>
  <colgroup>
    <col style={{ width: "34%" }} />
    <col style={{ width: "33%" }} />
    <col style={{ width: "33%" }} />
  </colgroup>
  <thead>
    <tr>
      <th style={{ textAlign: "left", padding: "10px 12px" }}>Benchmark</th>
      <th style={{ textAlign: "center", whiteSpace: "nowrap", padding: "10px 12px" }}>
        Ascend A3 Series
      </th>
      <th style={{ textAlign: "center", whiteSpace: "nowrap", padding: "10px 12px" }}>
        Ascend A5 (950PR/DT Series)
      </th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{ padding: "10px 12px" }}>GPQA-Diamond</td>
      <td style={{ textAlign: "center", padding: "10px 12px" }}>91.9</td>
      <td style={{ textAlign: "center", padding: "10px 12px" }}>91.4</td>
    </tr>
    <tr>
      <td style={{ padding: "10px 12px" }}>AIME26</td>
      <td style={{ textAlign: "center", padding: "10px 12px" }}>96.7</td>
      <td style={{ textAlign: "center", padding: "10px 12px" }}>100</td>
    </tr>
  </tbody>
</table>

The A5 results were obtained with DSPark and decode graph enabled. The A3 scores are reported for A3, but the
corresponding launch settings were not provided; they are accuracy results only. The Cookbook A3 cell is
marked **Verified** on its cookbook page.

## Performance

A quick performance benchmark with random input/output lengths:

```shell
python -m sglang.benchmark.server_traffic \
    --dataset-name random \
    --backend sglang \
    --host 127.0.0.1 \
    --port 30000 \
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

For multi-node deployment, use the service address reachable from the benchmark client. This tutorial does not provide
DeepSeek-V4.1-Flash A3 or A5 performance results.

For performance data and benchmark commands, see [Performance Testing on Ascend NPU](/docs/hardware-platforms/ascend-npus/evaluation/performance_testing).

Compare Static and Compact with the same workload, warmup, cache settings, and concurrency. Record acceptance,
verification lengths, executed graph sizes, TTFT, TPOT, throughput, and completed-request counts. Fewer logical verify
tokens do not guarantee a smaller graph or lower end-to-end latency.

## Performance tuning

Use the Ascend [optimization and parameter tuning guide](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning)
to understand the launch parameters and tune them for your workload.

## FAQ

For common Ascend environment, installation, and runtime issues, see the [Ascend NPU FAQ](/docs/hardware-platforms/ascend-npus/faq).
