---
title: "MiMo-V2.5-Pro"
metatags:
  description: "Best Practice for MiMo-V2.5-Pro on Ascend NPU"
---

<Note>
This page focuses on optimal configuration and benchmark results for MiMo-V2.5-Pro on the Ascend NPU.

On the 950PR/DT Series, each card is a single die, so `--tp-size` equals the card count for that role (the Cards column sums both roles); see [Ascend NPU Reference](/docs/hardware-platforms/ascend-npus/reference/glossary#hardware) for details.
</Note>

### Low Latency

| Model | Hardware | Cards | Deploy Mode | Dataset | TPOT | TTFT | Quantization | Configuration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiMo-V2.5-Pro | 950PR/DT Series | 16 | PD Disaggregation | 16k+1k | 20ms | - | MXFP4 | [Optimal Configuration](#mimo-v2-5-pro-mxfp4-1p1d-16p-950pr/dt-series-in16k-out1k-20ms) |

### High Throughput

| Model | Hardware | Cards | Deploy Mode | Dataset | TPOT | TTFT | Quantization | Configuration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiMo-V2.5-Pro | 950PR/DT Series | 16 | PD Disaggregation | 16k+1 | - | 1s | MXFP4 | [Optimal Configuration](#mimo-v2-5-pro-mxfp4-1p1d-16p-950pr/dt-series-in16k-out1-1s) |
| MiMo-V2.5-Pro | 950PR/DT Series | 16 | PD Disaggregation | 16k+1 | - | 3s | MXFP4 | [Optimal Configuration](#mimo-v2-5-pro-mxfp4-1p1d-16p-950pr/dt-series-in16k-out1-3s) |
| MiMo-V2.5-Pro | 950PR/DT Series | 16 | PD Disaggregation | 16k+1 | - | 5s | MXFP4 | [Optimal Configuration](#mimo-v2-5-pro-mxfp4-1p1d-16p-950pr/dt-series-in16k-out1-5s) |

## Optimal Configuration

<a id="pd-disaggregation" title="Referenced by external docs. Verify before removing."></a>

### MiMo-V2.5-Pro MXFP4 1P1D 16P 950PR/DT Series IN16K OUT1 1s

**Model**: MiMo-V2.5-Pro

**Hardware**: 950PR/DT Series

**Cards**: 16

**Deploy Mode**: PD Disaggregation

**Quantization**: MXFP4

**Dataset**: 16k+1

**TTFT**: 1s

#### Model Deployment

```bash Command
# ============================================================
# Before running, update the following variables:
#   P_IP: prefill node IP address
#   D_IP: decode node IP address
#   ASCEND_MF_STORE_URL: prefill node IP with port
#   MODEL_PATH: path to the model weights directory
#   DRAFT_MODEL_PATH: path to the draft model weights directory
#   HCCL_SOCKET_IFNAME: network interface name for HCCL
#   GLOO_SOCKET_IFNAME: network interface name for Gloo
# ============================================================


echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000

unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY
unset ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
# Optional vendor op packages.
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash 2>/dev/null || true
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash 2>/dev/null || true

export ASCEND_MF_TRANSFER_PROTOCOL=device_urma
export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=300
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

P_IP=('<your prefill ip>')
D_IP=('<your decode ip>')

export ASCEND_MF_STORE_URL="tcp://<your prefill ip>:24670"

MODEL_PATH=/path/to/model-weights
DRAFT_MODEL_PATH=/path/to/draft-model-weights

LOCAL_HOST1=`hostname -I|awk -F " " '{print$1}'`
LOCAL_HOST2=`hostname -I|awk -F " " '{print$2}'`
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"
# prefill
for i in "${!P_IP[@]}";
do
    if [[ "$LOCAL_HOST1" == "${P_IP[$i]}" || "$LOCAL_HOST2" == "${P_IP[$i]}" ]];
    then
        echo "${P_IP[$i]}"
        export DEEPEP_HCCL_BUFFSIZE=2500
        export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=0
        export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=4096
        export DEEPEP_NORMAL_LONG_SEQ_ROUND=10
        export GLOO_SOCKET_IFNAME=<network-interface>
        export HCCL_SOCKET_IFNAME=<network-interface>

        python3 -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --disaggregation-mode prefill \
        --host ${P_IP[$i]} \
        --port 8000 \
        --disaggregation-bootstrap-port 8998 \
        --attention-backend ascend \
        --device npu \
        --tp-size 8 \
        --chunked-prefill-size 16384 \
        --trust-remote-code \
        --max-running-requests 32 \
        --mem-fraction-static 0.85 \
        --max-total-tokens 800000 \
        --swa-full-tokens-ratio 0.3 \
        --disaggregation-transfer-backend ascend \
        --moe-a2a-backend deepep \
        --deepep-mode normal \
        --disable-radix-cache
        break
    fi
done

# decode
for i in "${!D_IP[@]}";
do
    if [[ "$LOCAL_HOST1" == "${D_IP[$i]}" || "$LOCAL_HOST2" == "${D_IP[$i]}" ]];
    then
        echo "${D_IP[$i]}"
        export DEEPEP_HCCL_BUFFSIZE=1200
        export GLOO_SOCKET_IFNAME=<network-interface>
        export HCCL_SOCKET_IFNAME=<network-interface>
        export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
        export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

        python3 -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --disaggregation-mode decode \
        --host ${D_IP[$i]} \
        --port 8001 \
        --attention-backend ascend \
        --device npu \
        --tp-size 8 \
        --trust-remote-code \
        --max-running-requests 16 \
        --mem-fraction-static 0.9 \
        --swa-full-tokens-ratio 0.1 \
        --cuda-graph-bs-decode 1 2 4 8 12 16 \
        --disaggregation-transfer-backend ascend \
        --moe-a2a-backend deepep \
        --deepep-mode low_latency \
        --speculative-algorithm DFLASH \
        --speculative-draft-model-path $DRAFT_MODEL_PATH \
        --speculative-num-draft-tokens 8 \
        --enable-metrics \
        --disable-radix-cache
        break
    fi
done
```

```bash Command
# ============================================================
# Before running, replace the following placeholders:
#   <your prefill ip>: prefill node IP address
#   <your decode ip>: decode node IP address
#   /path/to/model-weights: the MODEL_PATH the workers were launched with
# ============================================================

sgl-router \
    --model-id /path/to/model-weights \
    --no-tokenizer \
    --worker-urls http://<your prefill ip>:8000 http://<your decode ip>:8001 \
    --host 127.0.0.1 \
    --port 6688 \
    --request-timeout-secs 1800 \
    --stale-request-timeout-secs 1800
```

#### Benchmark

We tested it based on the `RANDOM` dataset.

```bash Command
python -m sglang.benchmark.serving \
    --dataset-name random \
    --backend sglang \
    --host 127.0.0.1 \
    --port 6688 \
    --random-input-len 16384 \
    --random-output-len 1 \
    --num-prompts 100 \
    --random-range-ratio 1 \
    --request-rate 0.3
```

### MiMo-V2.5-Pro MXFP4 1P1D 16P 950PR/DT Series IN16K OUT1 3s

**Model**: MiMo-V2.5-Pro

**Hardware**: 950PR/DT Series

**Cards**: 16

**Deploy Mode**: PD Disaggregation

**Quantization**: MXFP4

**Dataset**: 16k+1

**TTFT**: 3s

#### Model Deployment

```bash Command
# ============================================================
# Before running, update the following variables:
#   P_IP: prefill node IP address
#   D_IP: decode node IP address
#   ASCEND_MF_STORE_URL: prefill node IP with port
#   MODEL_PATH: path to the model weights directory
#   DRAFT_MODEL_PATH: path to the draft model weights directory
#   HCCL_SOCKET_IFNAME: network interface name for HCCL
#   GLOO_SOCKET_IFNAME: network interface name for Gloo
# ============================================================


echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000

unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY
unset ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
# Optional vendor op packages.
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash 2>/dev/null || true
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash 2>/dev/null || true

export ASCEND_MF_TRANSFER_PROTOCOL=device_urma
export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=300
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

P_IP=('<your prefill ip>')
D_IP=('<your decode ip>')

export ASCEND_MF_STORE_URL="tcp://<your prefill ip>:24670"

MODEL_PATH=/path/to/model-weights
DRAFT_MODEL_PATH=/path/to/draft-model-weights

LOCAL_HOST1=`hostname -I|awk -F " " '{print$1}'`
LOCAL_HOST2=`hostname -I|awk -F " " '{print$2}'`
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"
# prefill
for i in "${!P_IP[@]}";
do
    if [[ "$LOCAL_HOST1" == "${P_IP[$i]}" || "$LOCAL_HOST2" == "${P_IP[$i]}" ]];
    then
        echo "${P_IP[$i]}"
        export DEEPEP_HCCL_BUFFSIZE=2500
        export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=0
        export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=4096
        export DEEPEP_NORMAL_LONG_SEQ_ROUND=10
        export GLOO_SOCKET_IFNAME=<network-interface>
        export HCCL_SOCKET_IFNAME=<network-interface>

        python3 -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --disaggregation-mode prefill \
        --host ${P_IP[$i]} \
        --port 8000 \
        --disaggregation-bootstrap-port 8998 \
        --attention-backend ascend \
        --device npu \
        --tp-size 8 \
        --chunked-prefill-size 16384 \
        --trust-remote-code \
        --max-running-requests 64 \
        --mem-fraction-static 0.85 \
        --max-total-tokens 800000 \
        --swa-full-tokens-ratio 0.3 \
        --disaggregation-transfer-backend ascend \
        --moe-a2a-backend deepep \
        --deepep-mode normal \
        --disable-radix-cache
        break
    fi
done

# decode
for i in "${!D_IP[@]}";
do
    if [[ "$LOCAL_HOST1" == "${D_IP[$i]}" || "$LOCAL_HOST2" == "${D_IP[$i]}" ]];
    then
        echo "${D_IP[$i]}"
        export DEEPEP_HCCL_BUFFSIZE=1200
        export GLOO_SOCKET_IFNAME=<network-interface>
        export HCCL_SOCKET_IFNAME=<network-interface>
        export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
        export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

        python3 -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --disaggregation-mode decode \
        --host ${D_IP[$i]} \
        --port 8001 \
        --attention-backend ascend \
        --device npu \
        --tp-size 8 \
        --trust-remote-code \
        --max-running-requests 16 \
        --mem-fraction-static 0.9 \
        --swa-full-tokens-ratio 0.1 \
        --cuda-graph-bs-decode 1 2 4 8 12 16 \
        --disaggregation-transfer-backend ascend \
        --moe-a2a-backend deepep \
        --deepep-mode low_latency \
        --speculative-algorithm DFLASH \
        --speculative-draft-model-path $DRAFT_MODEL_PATH \
        --speculative-num-draft-tokens 8 \
        --enable-metrics \
        --disable-radix-cache
        break
    fi
done
```

```bash Command
# ============================================================
# Before running, replace the following placeholders:
#   <your prefill ip>: prefill node IP address
#   <your decode ip>: decode node IP address
#   /path/to/model-weights: the MODEL_PATH the workers were launched with
# ============================================================

sgl-router \
    --model-id /path/to/model-weights \
    --no-tokenizer \
    --worker-urls http://<your prefill ip>:8000 http://<your decode ip>:8001 \
    --host 127.0.0.1 \
    --port 6688 \
    --request-timeout-secs 1800 \
    --stale-request-timeout-secs 1800
```

#### Benchmark

We tested it based on the `RANDOM` dataset.

```bash Command
python -m sglang.benchmark.serving \
    --dataset-name random \
    --backend sglang \
    --host 127.0.0.1 \
    --port 6688 \
    --random-input-len 16384 \
    --random-output-len 1 \
    --num-prompts 200 \
    --random-range-ratio 1 \
    --request-rate 1.1
```

### MiMo-V2.5-Pro MXFP4 1P1D 16P 950PR/DT Series IN16K OUT1 5s

**Model**: MiMo-V2.5-Pro

**Hardware**: 950PR/DT Series

**Cards**: 16

**Deploy Mode**: PD Disaggregation

**Quantization**: MXFP4

**Dataset**: 16k+1

**TTFT**: 5s

#### Model Deployment

```bash Command
# ============================================================
# Before running, update the following variables:
#   P_IP: prefill node IP address
#   D_IP: decode node IP address
#   ASCEND_MF_STORE_URL: prefill node IP with port
#   MODEL_PATH: path to the model weights directory
#   DRAFT_MODEL_PATH: path to the draft model weights directory
#   HCCL_SOCKET_IFNAME: network interface name for HCCL
#   GLOO_SOCKET_IFNAME: network interface name for Gloo
# ============================================================


echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000

unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY
unset ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
# Optional vendor op packages.
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash 2>/dev/null || true
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash 2>/dev/null || true

export ASCEND_MF_TRANSFER_PROTOCOL=device_urma
export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=300
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

P_IP=('<your prefill ip>')
D_IP=('<your decode ip>')

export ASCEND_MF_STORE_URL="tcp://<your prefill ip>:24670"

MODEL_PATH=/path/to/model-weights
DRAFT_MODEL_PATH=/path/to/draft-model-weights

LOCAL_HOST1=`hostname -I|awk -F " " '{print$1}'`
LOCAL_HOST2=`hostname -I|awk -F " " '{print$2}'`
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"
# prefill
for i in "${!P_IP[@]}";
do
    if [[ "$LOCAL_HOST1" == "${P_IP[$i]}" || "$LOCAL_HOST2" == "${P_IP[$i]}" ]];
    then
        echo "${P_IP[$i]}"
        export DEEPEP_HCCL_BUFFSIZE=2500
        export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=0
        export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=4096
        export DEEPEP_NORMAL_LONG_SEQ_ROUND=10
        export GLOO_SOCKET_IFNAME=<network-interface>
        export HCCL_SOCKET_IFNAME=<network-interface>

        python3 -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --disaggregation-mode prefill \
        --host ${P_IP[$i]} \
        --port 8000 \
        --disaggregation-bootstrap-port 8998 \
        --attention-backend ascend \
        --device npu \
        --tp-size 8 \
        --chunked-prefill-size 16384 \
        --trust-remote-code \
        --max-running-requests 64 \
        --mem-fraction-static 0.85 \
        --max-total-tokens 800000 \
        --swa-full-tokens-ratio 0.3 \
        --disaggregation-transfer-backend ascend \
        --moe-a2a-backend deepep \
        --deepep-mode normal \
        --disable-radix-cache
        break
    fi
done

# decode
for i in "${!D_IP[@]}";
do
    if [[ "$LOCAL_HOST1" == "${D_IP[$i]}" || "$LOCAL_HOST2" == "${D_IP[$i]}" ]];
    then
        echo "${D_IP[$i]}"
        export DEEPEP_HCCL_BUFFSIZE=1200
        export GLOO_SOCKET_IFNAME=<network-interface>
        export HCCL_SOCKET_IFNAME=<network-interface>
        export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
        export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

        python3 -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --disaggregation-mode decode \
        --host ${D_IP[$i]} \
        --port 8001 \
        --attention-backend ascend \
        --device npu \
        --tp-size 8 \
        --trust-remote-code \
        --max-running-requests 16 \
        --mem-fraction-static 0.9 \
        --swa-full-tokens-ratio 0.1 \
        --cuda-graph-bs-decode 1 2 4 8 12 16 \
        --disaggregation-transfer-backend ascend \
        --moe-a2a-backend deepep \
        --deepep-mode low_latency \
        --speculative-algorithm DFLASH \
        --speculative-draft-model-path $DRAFT_MODEL_PATH \
        --speculative-num-draft-tokens 8 \
        --enable-metrics \
        --disable-radix-cache
        break
    fi
done
```

```bash Command
# ============================================================
# Before running, replace the following placeholders:
#   <your prefill ip>: prefill node IP address
#   <your decode ip>: decode node IP address
#   /path/to/model-weights: the MODEL_PATH the workers were launched with
# ============================================================

sgl-router \
    --model-id /path/to/model-weights \
    --no-tokenizer \
    --worker-urls http://<your prefill ip>:8000 http://<your decode ip>:8001 \
    --host 127.0.0.1 \
    --port 6688 \
    --request-timeout-secs 1800 \
    --stale-request-timeout-secs 1800
```

#### Benchmark

We tested it based on the `RANDOM` dataset.

```bash Command
python -m sglang.benchmark.serving \
    --dataset-name random \
    --backend sglang \
    --host 127.0.0.1 \
    --port 6688 \
    --random-input-len 16384 \
    --random-output-len 1 \
    --num-prompts 200 \
    --random-range-ratio 1 \
    --request-rate 1.25
```

### MiMo-V2.5-Pro MXFP4 1P1D 16P 950PR/DT Series IN16K OUT1K 20ms

**Model**: MiMo-V2.5-Pro

**Hardware**: 950PR/DT Series

**Cards**: 16

**Deploy Mode**: PD Disaggregation

**Quantization**: MXFP4

**Dataset**: 16k+1k

**TPOT**: 20ms

#### Model Deployment

```bash Command
# ============================================================
# Before running, update the following variables:
#   P_IP: prefill node IP address
#   D_IP: decode node IP address
#   ASCEND_MF_STORE_URL: prefill node IP with port
#   MODEL_PATH: path to the model weights directory
#   DRAFT_MODEL_PATH: path to the draft model weights directory
#   HCCL_SOCKET_IFNAME: network interface name for HCCL
#   GLOO_SOCKET_IFNAME: network interface name for Gloo
# ============================================================


echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000

unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY
unset ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
# Optional vendor op packages.
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash 2>/dev/null || true
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash 2>/dev/null || true

export ASCEND_MF_TRANSFER_PROTOCOL=device_urma
export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=300
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

P_IP=('<your prefill ip>')
D_IP=('<your decode ip>')

export ASCEND_MF_STORE_URL="tcp://<your prefill ip>:24670"

MODEL_PATH=/path/to/model-weights
DRAFT_MODEL_PATH=/path/to/draft-model-weights

LOCAL_HOST1=`hostname -I|awk -F " " '{print$1}'`
LOCAL_HOST2=`hostname -I|awk -F " " '{print$2}'`
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"
# prefill
for i in "${!P_IP[@]}";
do
    if [[ "$LOCAL_HOST1" == "${P_IP[$i]}" || "$LOCAL_HOST2" == "${P_IP[$i]}" ]];
    then
        echo "${P_IP[$i]}"
        export DEEPEP_HCCL_BUFFSIZE=2500
        export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=0
        export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=4096
        export DEEPEP_NORMAL_LONG_SEQ_ROUND=10
        export GLOO_SOCKET_IFNAME=<network-interface>
        export HCCL_SOCKET_IFNAME=<network-interface>

        python3 -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --disaggregation-mode prefill \
        --host ${P_IP[$i]} \
        --port 8000 \
        --disaggregation-bootstrap-port 8998 \
        --attention-backend ascend \
        --device npu \
        --tp-size 8 \
        --chunked-prefill-size 16384 \
        --trust-remote-code \
        --max-running-requests 64 \
        --mem-fraction-static 0.85 \
        --max-total-tokens 800000 \
        --swa-full-tokens-ratio 0.3 \
        --disaggregation-transfer-backend ascend \
        --moe-a2a-backend deepep \
        --deepep-mode normal \
        --disable-radix-cache
        break
    fi
done

# decode
for i in "${!D_IP[@]}";
do
    if [[ "$LOCAL_HOST1" == "${D_IP[$i]}" || "$LOCAL_HOST2" == "${D_IP[$i]}" ]];
    then
        echo "${D_IP[$i]}"
        export DEEPEP_HCCL_BUFFSIZE=1200
        export GLOO_SOCKET_IFNAME=<network-interface>
        export HCCL_SOCKET_IFNAME=<network-interface>
        export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
        export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

        python3 -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --disaggregation-mode decode \
        --host ${D_IP[$i]} \
        --port 8001 \
        --attention-backend ascend \
        --device npu \
        --tp-size 8 \
        --trust-remote-code \
        --max-running-requests 32 \
        --mem-fraction-static 0.9 \
        --swa-full-tokens-ratio 0.1 \
        --cuda-graph-bs-decode 1 2 4 8 12 16 20 24 28 32 \
        --disaggregation-transfer-backend ascend \
        --moe-a2a-backend deepep \
        --deepep-mode low_latency \
        --speculative-algorithm DFLASH \
        --speculative-draft-model-path $DRAFT_MODEL_PATH \
        --speculative-num-draft-tokens 8 \
        --enable-metrics \
        --disable-radix-cache
        break
    fi
done
```

```bash Command
# ============================================================
# Before running, replace the following placeholders:
#   <your prefill ip>: prefill node IP address
#   <your decode ip>: decode node IP address
#   /path/to/model-weights: the MODEL_PATH the workers were launched with
# ============================================================

sgl-router \
    --model-id /path/to/model-weights \
    --no-tokenizer \
    --worker-urls http://<your prefill ip>:8000 http://<your decode ip>:8001 \
    --host 127.0.0.1 \
    --port 6688 \
    --request-timeout-secs 1800 \
    --stale-request-timeout-secs 1800
```

#### Benchmark

We tested it based on the `RANDOM` dataset.

```bash Command
python -m sglang.benchmark.serving \
    --dataset-name random \
    --backend sglang \
    --host 127.0.0.1 \
    --port 6688 \
    --random-input-len 16384 \
    --random-output-len 1024 \
    --num-prompts 100 \
    --random-range-ratio 1 \
    --request-rate inf
```
