---
title: GLM-5.2
description: "Deploy GLM-5.2 with SGLang — Z.ai's DeepSeek-Sparse-Attention (DSA) Mixture-of-Experts model with MTP speculative decoding and 1M context, on H200, B200, B300, GB300, and AMD MI300X/MI325X/MI355X, plus Ascend NPU recipes."
modalities: [text]
capabilities: [moe, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

## Deployment

<a id="install" />

<Accordion title="Install SGLang">

For all methods and hardware platforms, see the [official SGLang installation guide](../../../docs/get-started/install). The two paths below match the **Python / Docker** toggle in the command panel.

<Tabs>

<Tab title="Python (pip / uv)">

```bash Command
pip install --upgrade pip
pip install uv
uv pip install --prerelease=allow sglang
```

Then run the **Python** output of the command panel below in that environment.

</Tab>

<Tab title="Docker">

```bash Command
docker pull lmsysorg/sglang:latest
```

For how to launch the image, see [Install → Method 3: Using Docker](../../../docs/get-started/install#method-3-using-docker). Substitute the inner `sglang serve ...` with what the command generator below produces.

</Tab>

</Tabs>

</Accordion>

<Accordion title="Install and prepare Ascend NPUs">

Use a Linux host with the Ascend driver and a compatible CANN / TorchNPU environment. Follow the
[Ascend installation guide](/docs/hardware-platforms/ascend-npus/getting-started/installation) and the
[GLM-5.2 deployment tutorial](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/glm_5_2#installation) to start a container with the NPU devices, driver mounts, and checkpoint directory. Run the setup and the generated **Python** command inside that container.

<Tabs>
<Tab title="A3">

```bash Command
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B051
```

Run the following setup before copying the generated command (CANN 9.2.0). CPU tuning requires host privileges.

```bash Command
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY ASCEND_LAUNCH_BLOCKING
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

</Tab>
<Tab title="950PR/DT series">

Use the compatible 950PR/DT series SGLang checkout, CANN environment, and custom operators used for your deployment. Set `SGLANG_ROOT` to that checkout; these recipes do not prescribe an image tag.

```bash Command
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY ASCEND_LAUNCH_BLOCKING
unset HCCL_IF_IP HCCL_SOCKET_FAMILY RANK_TABLE_FILE
SGLANG_ROOT=/path/to/sglang
export PYTHONPATH="${SGLANG_ROOT}/python:${PYTHONPATH:-}"
```

</Tab>
</Tabs>

Replace the model path in the generated command with your mounted ModelSlim checkpoint directory. Include its configuration, tokenizer, quantization metadata, and MTP weights.

For A3, use the locally prepared **GLM-5.2-w8a8** checkpoint described in the [model-weight prerequisites](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/glm_5_2#model-weights).
For 950PR/DT series, use your locally prepared GLM-5.2 **W8A8C8_MXFP8** checkpoint, including MTP weights, and replace the model path in the generated command with its mounted path.

Replace network placeholders such as `<network-interface>`, `<prefill-head-ip>`, and `<decode-head-ip>` in the generated NPU command with your cluster settings.

</Accordion>

Pick your hardware + recipe to generate the launch command. The three serving strategies cover the common operating points:

- **Low-Latency** — fastest reply for a single user. Pick for chat.
- **Balanced** — good speed with several users at once. Use for typical multi-user serving.
- **High-Throughput** — most tokens per second across many users. Best for batch jobs.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config }     from "/src/snippets/configs/zai-org/glm-5.2.jsx";
import { benchmarks } from "/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx";

<Deployment config={config} benchmarks={benchmarks} agenticLink="agentic-long-context-deployment" />

<Warning>
  All recipes here run the DSA indexer top-k on the default `--dsa-topk-backend sgl-kernel`. Other top-k backend choices have not been fully validated on GLM-5.2.
</Warning>

<Note>
  Speed numbers are measured with `--random-range-ratio 1.0`, `--flush-cache`, on `main @ 09ca4fc` (H200 FP8 cells: `v0.5.14 @ 49e384ce`). Spec cells pin the EAGLE acceptance length via the serve env `SGLANG_SIMULATE_ACC_LEN` (low-latency 5-1-6 = 3.5; FP8 balanced 1-1-2 = 2; NVFP4 balanced 2-1-3 = 2); high-throughput has no spec.
</Note>

## Playground

The Playground is where you experiment with **SGLang features beyond the verified matrix**. The Deploy panel above only emits combinations the SGLang team has signed off on; the Playground lets you turn on additional knobs on top of whichever cell the Deploy panel is currently showing.

import { Playground } from "/src/snippets/_playground.jsx";

<Playground config={config} />

## Agentic Long-Context Deployment

Agentic workloads, such as coding agents and other multi-turn, tool-using assistants, send long prompts whose prefixes grow and repeat from turn to turn. Serving them well depends on reusing the KV cache across turns, offloading it beyond GPU memory, and keeping each session on the workers that already hold its prefix. This section gives complete launch commands for such deployments, each benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) and linked to the run that measured it. Pick a hardware platform, checkpoint, deployment shape, concurrency, KV cache offloading mechanism and router to get every process of the deployment as a raw command, one tab per process in launch order.

- **Router.** Each configuration was submitted behind one front door: Dynamo (`dynamo.frontend` with `dynamo.sglang` workers) or SGLang (`sglang.launch_server`, behind a router when there are several workers or DP-attention ranks).
- **KV offload.** Choose among these KV cache offloading mechanisms: none (GPU KV only), HiCache (host DRAM), or a Mooncake store attached through the external linker. The Mooncake option needs an image whose SGLang build includes `--enable-unified-cache-external-linker`.
- **Container image.** Run the commands inside the image listed for each configuration. Several are SGLang nightly images, so flag names follow that image.

import { AgentX } from "/src/snippets/_agentx.jsx";
import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2.jsx";

<AgentX data={agentx} />

### MI355X deployment measured with SemiAnalysis InferenceX

MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #5128](https://github.com/SemiAnalysisAI/InferenceX/pull/5128), [validation run](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/RUN_ID)): TP8·EP1 with the Gluon target MoE backend at concurrency 1–2, TP4·EP4 with HiCache at concurrency 4–14, and TP4·EP4 with DCP4 on HiCache at concurrency 16–48.

Image: `lmsysorg/sglang-rocm:v1.0.0-rocm724-mi35x-20261202` (`sha256:f5ef55e362aea027d6fca7a8ac119430f45e2bf0a5b5d0eb47d3cbd4f0bdbdd4`), the first tag used here that carries [sgl-project/sglang#45205](https://github.com/sgl-project/sglang/pull/45205), which lets a DSA DCP decode group run on the hierarchical cache. Set `--max-running-requests` to twice the concurrency and `--cuda-graph-max-bs-decode` to twice the concurrency, capped at 64; the commands below use concurrency 2, 10 and 40.

These commands match the InferenceX runs; the Deploy panel cells above are general-purpose starting points.

```bash TP8·EP1 with Gluon target MoE (concurrency 1–2)
SGLANG_OPT_USE_TOPK_V2=true \
SGLANG_TIMEOUT_KEEP_ALIVE=900 \
sglang serve \
  --trust-remote-code \
  --model-path amd/GLM-5.2-MXFP4 \
  --tp-size 8 \
  --ep-size 1 \
  --moe-runner-backend gluon \
  --speculative-moe-runner-backend auto \
  --kv-cache-dtype fp8_e4m3 \
  --dsa-prefill-backend triton \
  --dsa-decode-backend triton \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --chunked-prefill-size 32768 \
  --mem-fraction-static 0.85 \
  --max-running-requests 4 \
  --cuda-graph-max-bs-decode 4 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --watchdog-timeout 1800 \
  --host 0.0.0.0 \
  --port 30000
```

```bash TP4·EP4 HiCache (concurrency 4–14)
SGLANG_OPT_USE_TOPK_V2=true \
SGLANG_TIMEOUT_KEEP_ALIVE=900 \
sglang serve \
  --trust-remote-code \
  --model-path amd/GLM-5.2-MXFP4 \
  --tp-size 4 \
  --ep-size 4 \
  --kv-cache-dtype fp8_e4m3 \
  --dsa-prefill-backend triton \
  --dsa-decode-backend triton \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --chunked-prefill-size 32768 \
  --mem-fraction-static 0.85 \
  --max-running-requests 20 \
  --cuda-graph-max-bs-decode 20 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --enable-hierarchical-cache \
  --hicache-size 180 \
  --hicache-write-policy write_through \
  --watchdog-timeout 1800 \
  --host 0.0.0.0 \
  --port 30000
```

```bash TP4·EP4 DCP4 on HiCache (concurrency 16–48)
SGLANG_OPT_USE_TOPK_V2=true \
SGLANG_TIMEOUT_KEEP_ALIVE=900 \
sglang serve \
  --trust-remote-code \
  --model-path amd/GLM-5.2-MXFP4 \
  --tp-size 4 \
  --ep-size 4 \
  --dcp-size 4 \
  --kv-cache-dtype fp8_e4m3 \
  --dsa-prefill-backend triton \
  --dsa-decode-backend triton \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --chunked-prefill-size 32768 \
  --mem-fraction-static 0.85 \
  --max-running-requests 80 \
  --cuda-graph-max-bs-decode 64 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --enable-hierarchical-cache \
  --hicache-size 256 \
  --hicache-write-policy write_through \
  --watchdog-timeout 1800 \
  --host 0.0.0.0 \
  --port 30000
```

### MI355X prefill/decode disaggregation with the Infera router

MXFP4 checkpoint with EAGLE MTP on MI355X as prefill/decode disaggregation behind [Infera](https://github.com/AMD-AGI/Infera)'s KV-aware router, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) as `glm5.2-fp4-mi355x-infera-sglang-agentic-disagg` ([InferenceX #5138](https://github.com/SemiAnalysisAI/InferenceX/pull/5138), [validation run](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/44733355916)). Every worker is SGLang's own server, started through Infera's launcher `python3 -m infera.engine.sglang`, which forwards the SGLang flags unchanged and registers the worker in etcd. The router discovers the workers there, routes prefill on the cached prefix each worker reports through SGLang's ZMQ KV events, keeps a session on one prefill worker, and balances the decode DP-attention ranks.

| Shape | Prefill | Decode | GPUs | Concurrency | Router `--decode-request-weight` |
|---|---|---|---|---|---|
| 1P1D | 1 × TP1·PP4 | TP8, DP attention 8 | 12 | 32–88 | `1000000` |
| 1P + 4-GPU decode | 1 × TP1·PP4 | TP4, DP attention 4 | 8 | 64–80 | default (`0`) |

Image: `lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-20261117` (`sha256:e016f33423250be30bde9e0888d159b67b01e00944de1edc11f36dd1f3dd0269`), unpatched. Run every process with the RDMA NICs passed in (`--device /dev/infiniband`, `--network host`, `--ipc host`, `--cap-add IPC_LOCK`, `--ulimit memlock=-1`) on top of the ROCm device flags from the Install panel. Infera is not in the image; install it without touching the image's packages (only `nats-py` is missing):

```bash Install Infera
pip install --no-deps nats-py==2.16.0 amd-infera==0.3.3
```

The `amd-infera` Linux x86_64 wheel bundles the `infera-router` binary that `python3 -m infera.server` runs.

Start the processes in this order: etcd, the prefill worker, the decode worker, then the router. `$ETCD_IP` is the etcd host, `$NODE_IP` the worker's own routable address, `$NIC` its network interface, and `$RDMA_DEVICES` the host's eight RDMA devices as a comma-separated list (for example `ionic_0,ionic_1,...,ionic_7` or `rdma0,rdma1,...,rdma7`, depending on the host's naming).

```bash etcd
etcd --data-dir /tmp/etcd \
  --listen-client-urls http://0.0.0.0:2379 \
  --advertise-client-urls http://$ETCD_IP:2379
```

```bash Environment for both roles
export GLOO_SOCKET_IFNAME=$NIC NCCL_SOCKET_IFNAME=$NIC NCCL_IB_DISABLE=1 NCCL_IGNORE_CPU_AFFINITY=1
export HSA_NO_SCRATCH_RECLAIM=1 HIP_FORCE_DEV_KERNARG=1 SAFETENSORS_FAST_GPU=1 PYTHONHASHSEED=0
export AITER_USE_FLYDSL_MOE_SORTING=1 SGLANG_DP_USE_GATHERV=1
export SGLANG_OPT_USE_TOPK_V2=true SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=0
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800
export SGLANG_TIMEOUT_KEEP_ALIVE=900 INFERA_ENGINE_READY_TIMEOUT=3600
# Mooncake over the ionic NICs: VRAM registered through peer memory in 1 GiB regions.
export MC_DISABLE_HIP=1 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_MAX_MR_SIZE=1073741824
export MC_GID_INDEX=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 RDMAV_FORK_SAFE=1
```

```bash Prefill (TP1·PP4, layers 20/20/20/18)
ROCR_VISIBLE_DEVICES=0,1,2,3 \
SGLANG_PP_LAYER_PARTITION=20,20,20,18 \
SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512 \
python3 -m infera.engine.sglang \
  --discovery-backend etcd --etcd-endpoint http://$ETCD_IP:2379 \
  --advertise-host $NODE_IP --request-transport http --kv-event-transport zmq --kv-events off \
  --model-path amd/GLM-5.2-MXFP4 --served-model-name amd/GLM-5.2-MXFP4 --trust-remote-code \
  --host 0.0.0.0 --port 30000 \
  --disaggregation-mode prefill --disaggregation-bootstrap-port 8998 \
  --disaggregation-transfer-backend mooncake --disaggregation-ib-device $RDMA_DEVICES \
  --kv-events-config '{"publisher": "zmq", "topic": "kv-events", "endpoint": "tcp://*:5557"}' \
  --tp-size 1 --pp-size 4 --ep-size 1 --disable-overlap-schedule \
  --chunked-prefill-size 8192 --max-prefill-tokens 8192 --mem-fraction-static 0.88 \
  --schedule-policy shortest-prefill-first --max-running-requests 256 \
  --enable-hierarchical-cache --hicache-size 250 --hicache-ratio 1.5 \
  --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first \
  --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend triton --dsa-decode-backend triton \
  --json-model-override-args '{"index_share_for_mtp_iteration":false}' \
  --disable-custom-all-reduce --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope \
  --speculative-algorithm EAGLE --speculative-num-steps 5 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --enable-metrics --enable-cache-report --watchdog-timeout 3600 --skip-server-warmup
```

```bash Decode, TP8 + DP attention (1P1D)
python3 -m infera.engine.sglang \
  --discovery-backend etcd --etcd-endpoint http://$ETCD_IP:2379 \
  --advertise-host $NODE_IP --request-transport http --kv-event-transport zmq --kv-events off \
  --no-enable-kv-events \
  --model-path amd/GLM-5.2-MXFP4 --served-model-name amd/GLM-5.2-MXFP4 --trust-remote-code \
  --host 0.0.0.0 --port 30000 \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake --disaggregation-ib-device $RDMA_DEVICES \
  --tp-size 8 --dp-size 8 --enable-dp-attention --ep-size 1 \
  --chunked-prefill-size 32768 --mem-fraction-static 0.92 \
  --max-running-requests 256 --cuda-graph-max-bs-decode 256 --tokenizer-worker-num 4 \
  --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend triton --dsa-decode-backend triton \
  --json-model-override-args '{"index_share_for_mtp_iteration":false}' \
  --disable-custom-all-reduce --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope \
  --speculative-algorithm EAGLE --speculative-num-steps 5 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --enable-metrics --enable-cache-report --watchdog-timeout 3600 --skip-server-warmup
```

```bash Decode, TP4 + DP attention (1P + 4-GPU decode)
ROCR_VISIBLE_DEVICES=0,1,2,3 \
python3 -m infera.engine.sglang \
  --discovery-backend etcd --etcd-endpoint http://$ETCD_IP:2379 \
  --advertise-host $NODE_IP --request-transport http --kv-event-transport zmq --kv-events off \
  --no-enable-kv-events \
  --model-path amd/GLM-5.2-MXFP4 --served-model-name amd/GLM-5.2-MXFP4 --trust-remote-code \
  --host 0.0.0.0 --port 30000 \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake --disaggregation-ib-device $RDMA_DEVICES \
  --tp-size 4 --dp-size 4 --enable-dp-attention --ep-size 1 \
  --chunked-prefill-size 32768 --mem-fraction-static 0.92 \
  --max-running-requests 256 --cuda-graph-max-bs-decode 256 --tokenizer-worker-num 4 \
  --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend triton --dsa-decode-backend triton \
  --json-model-override-args '{"index_share_for_mtp_iteration":false}' \
  --disable-custom-all-reduce --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope \
  --speculative-algorithm EAGLE --speculative-num-steps 5 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --enable-metrics --enable-cache-report --watchdog-timeout 3600 --skip-server-warmup
```

```bash Router (OpenAI API on port 8000)
python3 -m infera.server --router-backend rust \
  --host 0.0.0.0 --port 8000 \
  --discovery-backend etcd --etcd-endpoint http://$ETCD_IP:2379 \
  --request-transport http --kv-event-transport zmq \
  --router-tokenizer-path amd/GLM-5.2-MXFP4 --router-policy kv-aware \
  --kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2 \
  --session-affinity prefill --pd-prefill-guard-release completion \
  --decode-input-demand on \
  --decode-request-weight 1000000  # 1P1D only; omit for the 4-GPU decode
```

Clients pass a session id in the `X-Session-ID` header so the router keeps a session's turns on the prefill worker that holds its prefix.

Settings that matter on this deployment:

- **Decode request weight.** Under DP attention a decode step waits for its busiest rank, so the 8-GPU decode balances the requests each rank holds (`--decode-request-weight 1000000`). The 4-GPU decode is KV-bound and balances on tokens alone.
- **`--disable-custom-all-reduce`.** With the custom all-reduce on, decode output under DP attention with CUDA graphs is garbled.
- **`--disable-overlap-schedule`** is required by pipeline parallelism on the prefill worker.
- **MTP on both roles.** The prefill carries the decode's EAGLE flags so the KV transfer includes the draft layer.
- **HiCache sizing.** `--hicache-size 250` is per PP stage, so the prefill worker pins 1 TB of host memory for KV plus the DSA indexer's host pool (about 23% more).
- **Locked memory.** The ionic RDMA driver charges each KV registration against the soft `RLIMIT_MEMLOCK` before it falls back to peer memory. Without `--ulimit memlock=-1` (or, under Slurm containers without `CAP_IPC_LOCK`, raising the soft limit to the hard limit in the shell that starts the worker), Mooncake's 1 GiB registrations fail with `ENOMEM` and the decode exits before it is ready.
- **GPU driver.** The run used amdgpu-dkms 6.16.13. On DKMS 6.18.4 and later (checked on 6.19.14), KFD charges NIC-pinned VRAM twice, so device allocations fail after the KV cache is registered; the fix is upstream in [torvalds/linux@9131cc85d0de](https://github.com/torvalds/linux/commit/9131cc85d0dedd8ba4cae60dbe5985d081551f30).

### MI355X prefill/decode disaggregation with the SGLang router

MXFP4 checkpoint with EAGLE MTP on MI355X as prefill/decode disaggregation behind SGLang's own router, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) as `glm5.2-fp4-mi355x-sglang-agentic-disagg-sglrouter` ([InferenceX #5403](https://github.com/SemiAnalysisAI/InferenceX/pull/5403), [validation run](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/47764613630)). The workers are started with `python3 -m sglang.launch_server` and the router is given their addresses on its command line; no service discovery is involved.

| Shape | Prefill | Decode | GPUs | Concurrency | Decode `--load-balance-method` |
|---|---|---|---|---|---|
| 1P1D | 1 × TP1·PP4 | TP8, DP attention 8 | 12 | 32–88 | `total_requests` |
| 1P + 4-GPU decode | 1 × TP1·PP4 | TP4, DP attention 4 | 8 | 64–80 | `total_tokens` |

Image: `lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-20261117` (`sha256:e016f33423250be30bde9e0888d159b67b01e00944de1edc11f36dd1f3dd0269`), unpatched. Run every worker with the RDMA NICs passed in (`--device /dev/infiniband`, `--network host`, `--ipc host`, `--cap-add IPC_LOCK`, `--ulimit memlock=-1`) on top of the ROCm device flags from the Install panel.

Start the prefill worker, the decode worker, then the router. `$PREFILL_IP` and `$DECODE_IP` are the workers' routable addresses, `$NIC` a worker's network interface, and `$RDMA_DEVICES` the host's eight RDMA devices as a comma-separated list (for example `ionic_0,ionic_1,...,ionic_7` or `rdma0,rdma1,...,rdma7`, depending on the host's naming).

```bash Environment for both roles
export GLOO_SOCKET_IFNAME=$NIC NCCL_SOCKET_IFNAME=$NIC NCCL_IB_DISABLE=1 NCCL_IGNORE_CPU_AFFINITY=1
export HSA_NO_SCRATCH_RECLAIM=1 HIP_FORCE_DEV_KERNARG=1 SAFETENSORS_FAST_GPU=1 PYTHONHASHSEED=0
export AITER_USE_FLYDSL_MOE_SORTING=1 SGLANG_DP_USE_GATHERV=1
export SGLANG_OPT_USE_TOPK_V2=true SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=0
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800
export SGLANG_TIMEOUT_KEEP_ALIVE=900
# Mooncake over the ionic NICs: VRAM registered through peer memory in 1 GiB regions.
export MC_DISABLE_HIP=1 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_MAX_MR_SIZE=1073741824
export MC_GID_INDEX=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 RDMAV_FORK_SAFE=1
```

```bash Prefill (TP1·PP4, layers 20/20/20/18)
ROCR_VISIBLE_DEVICES=0,1,2,3 \
SGLANG_PP_LAYER_PARTITION=20,20,20,18 \
SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512 \
python3 -m sglang.launch_server \
  --model-path amd/GLM-5.2-MXFP4 --served-model-name amd/GLM-5.2-MXFP4 --trust-remote-code \
  --host 0.0.0.0 --port 30000 \
  --disaggregation-mode prefill --disaggregation-bootstrap-port 8998 \
  --disaggregation-transfer-backend mooncake --disaggregation-ib-device $RDMA_DEVICES \
  --tp-size 1 --pp-size 4 --ep-size 1 --disable-overlap-schedule \
  --chunked-prefill-size 8192 --max-prefill-tokens 8192 --mem-fraction-static 0.88 \
  --schedule-policy shortest-prefill-first --max-running-requests 256 \
  --enable-hierarchical-cache --hicache-size 250 --hicache-ratio 1.5 \
  --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first \
  --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend triton --dsa-decode-backend triton \
  --json-model-override-args '{"index_share_for_mtp_iteration":false}' \
  --disable-custom-all-reduce --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope \
  --speculative-algorithm EAGLE --speculative-num-steps 5 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --enable-metrics --enable-cache-report --watchdog-timeout 3600 --skip-server-warmup
```

```bash Decode, TP8 + DP attention (1P1D)
python3 -m sglang.launch_server \
  --model-path amd/GLM-5.2-MXFP4 --served-model-name amd/GLM-5.2-MXFP4 --trust-remote-code \
  --host 0.0.0.0 --port 30000 \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake --disaggregation-ib-device $RDMA_DEVICES \
  --tp-size 8 --dp-size 8 --enable-dp-attention --ep-size 1 \
  --load-balance-method total_requests \
  --chunked-prefill-size 32768 --mem-fraction-static 0.92 \
  --max-running-requests 256 --cuda-graph-max-bs-decode 256 --tokenizer-worker-num 4 \
  --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend triton --dsa-decode-backend triton \
  --json-model-override-args '{"index_share_for_mtp_iteration":false}' \
  --disable-custom-all-reduce --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope \
  --speculative-algorithm EAGLE --speculative-num-steps 5 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --enable-metrics --enable-cache-report --watchdog-timeout 3600 --skip-server-warmup
```

```bash Decode, TP4 + DP attention (1P + 4-GPU decode)
ROCR_VISIBLE_DEVICES=0,1,2,3 \
python3 -m sglang.launch_server \
  --model-path amd/GLM-5.2-MXFP4 --served-model-name amd/GLM-5.2-MXFP4 --trust-remote-code \
  --host 0.0.0.0 --port 30000 \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake --disaggregation-ib-device $RDMA_DEVICES \
  --tp-size 4 --dp-size 4 --enable-dp-attention --ep-size 1 \
  --load-balance-method total_tokens \
  --chunked-prefill-size 32768 --mem-fraction-static 0.92 \
  --max-running-requests 256 --cuda-graph-max-bs-decode 256 --tokenizer-worker-num 4 \
  --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend triton --dsa-decode-backend triton \
  --json-model-override-args '{"index_share_for_mtp_iteration":false}' \
  --disable-custom-all-reduce --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope \
  --speculative-algorithm EAGLE --speculative-num-steps 5 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --enable-metrics --enable-cache-report --watchdog-timeout 3600 --skip-server-warmup
```

The router ran from its own image, `lmsysorg/sgl-model-gateway:v0.3.2` (`sha256:83711812e5e7dc706a1b71ba67734be4abb332ab44327544c4af9ab0a20f5d00`), on the prefill worker's host:

```bash Router (OpenAI API on port 8000)
python -m sglang_router.launch_router --pd-disaggregation \
  --prefill http://$PREFILL_IP:30000 8998 \
  --decode http://$DECODE_IP:30000 \
  --host 0.0.0.0 --port 8000 \
  --policy cache_aware --request-timeout-secs 3600
```

Settings that matter on this deployment:

- **Decode rank balancing.** Under DP attention a decode step waits for its busiest rank. The router has no setting for the decode's ranks, so the decode worker balances them itself: `--load-balance-method total_requests` on the 8-GPU decode, and `total_tokens` on the KV-bound 4-GPU decode.
- **`--policy cache_aware`** routes on a prefix tree over the request text and needs no session header. With one prefill and one decode worker, as here, there is only one worker of each role to choose; the policy matters once more are added.
- **`--request-timeout-secs 3600`** raises the router's request timeout to one hour for long agentic requests.
- **Router startup warnings.** The router reports conflicting `tp_size` and `load_balance_method` between the prefill and decode workers. That is this deployment's layout; the validation run completed with these warnings present.
- **`--disable-custom-all-reduce`.** With the custom all-reduce on, decode output under DP attention with CUDA graphs is garbled.
- **`--disable-overlap-schedule`** is required by pipeline parallelism on the prefill worker.
- **MTP on both roles.** The prefill carries the decode's EAGLE flags so the KV transfer includes the draft layer.
- **HiCache sizing.** `--hicache-size 250` is per PP stage, so the prefill worker pins 1 TB of host memory for KV plus the DSA indexer's host pool (about 23% more).
- **Locked memory and GPU driver.** The notes on `RLIMIT_MEMLOCK` and the amdgpu-dkms version in the subsection above apply to this deployment as well.

## 1. Model Introduction

**GLM-5.2** is Z.ai's flagship Mixture-of-Experts model built on **DeepSeek Sparse Attention (DSA)**: a lightning indexer selects a sparse set of key tokens per query (top-2048), so attention cost stays near-constant as context grows. It ships in two precisions — **FP8** (`zai-org/GLM-5.2-FP8`) and full **BF16** (`zai-org/GLM-5.2`) — both with **78 transformer layers**, **256 routed experts** (8 active per token), a **1M-token context window**, and a single **MTP (Multi-Token Prediction)** layer for built-in EAGLE-style speculative decoding. FP8 is the recommended deployment; BF16 (~1.5 TB) needs an 8×B300 node or a multi-node setup. For Blackwell, NVIDIA also publishes an **NVFP4** build (`nvidia/GLM-5.2-NVFP4`) that quantizes only the MoE experts' linear weights and activations to 4-bit (the shared expert stays unquantized), holding accuracy within ~1 point of the FP8 baseline on GPQA Diamond, SciCode, and IFBench. For AMD MI355X (gfx950), AMD publishes an **MXFP4** build (`amd/GLM-5.2-MXFP4`, Quark-quantized) — see the AMD GPUs configuration tip below. The exact AgentX recipes in this page are benchmarked on GLM-5.2; the general-purpose GPU Deploy panel cells remain marked unverified when their batch shapes differ from those measured recipes.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left",  padding: "10px 12px", fontWeight: 700}}>Model</th>
      <th style={{textAlign: "left",  padding: "10px 12px", fontWeight: 700}}>Architecture</th>
      <th style={{textAlign: "left",  padding: "10px 12px", fontWeight: 700}}>Context</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/zai-org/GLM-5.2-FP8">GLM-5.2-FP8</a></strong></td>
      <td style={{padding: "9px 12px"}}>MoE · DSA · 256 experts (top-8) · MTP · FP8</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>1,048,576</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/zai-org/GLM-5.2">GLM-5.2</a></strong></td>
      <td style={{padding: "9px 12px"}}>MoE · DSA · 256 experts (top-8) · MTP · BF16</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>1,048,576</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/nvidia/GLM-5.2-NVFP4">GLM-5.2-NVFP4</a></strong></td>
      <td style={{padding: "9px 12px"}}>MoE · DSA · 256 experts (top-8) · MTP · NVFP4</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>1,048,576</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/amd/GLM-5.2-MXFP4">GLM-5.2-MXFP4</a></strong></td>
      <td style={{padding: "9px 12px"}}>MoE · DSA · 256 experts (top-8) · MTP · MXFP4</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>1,048,576</td>
    </tr>
  </tbody>
</table>

**Recommended generation:** `temperature=1.0`, `top_p=0.95` (the checkpoint's `generation_config.json` defaults; informational — do not hardcode in client code).

**Resources:** [GLM-5.2-FP8](https://huggingface.co/zai-org/GLM-5.2-FP8) · [GLM-5.2 (BF16)](https://huggingface.co/zai-org/GLM-5.2) · [GLM-5.2-NVFP4](https://huggingface.co/nvidia/GLM-5.2-NVFP4) · [GLM-5.2-MXFP4](https://huggingface.co/amd/GLM-5.2-MXFP4).

## 2. Configuration Tips

- **DeepSeek Sparse Attention (DSA).** GLM-5.2 uses the `glm_moe_dsa` architecture; SGLang auto-selects the DSA attention backends (`flashmla_sparse` prefill, `fa3` decode, `sgl-kernel` indexer topk). No attention-backend flag is needed on the supported hardware. SGLang also auto-selects the KV-cache dtype for DSA models — `fp8_e4m3` on Blackwell (B200/GB300/B300, which then routes DSA through the TensorRT-LLM backend) and `bf16` on Hopper (H200) — so no `--kv-cache-dtype` flag is required. On Hopper, pairing `--kv-cache-dtype fp8_e4m3` with `--dsa-prefill-backend flashmla_sparse_q8 --dsa-decode-backend flashmla_kv` selects the native FP8 sparse prefill kernel (computes directly on the fp8 KV cache with no fp8→bf16 dequantization round-trip; GLM-5.2's 64 query heads match the kernel's native tile) — see the [DeepSeek-V3.2 page](../DeepSeek/DeepSeek-V3_2) for kernel details; the optional `SGLANG_ENABLE_DSA_Q8KV8_*` performance env vars are documented in `python/sglang/srt/environ.py`.
- **MTP / speculative decoding.** The checkpoint ships one nextn layer. Enable EAGLE MTP for lower latency (`--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6` for low-latency; `1-1-2` for balanced). The config's `index_share_for_mtp_iteration` reuses the DSA indexer's topk across draft steps (effective only at `--speculative-eagle-topk 1`). **Tune the draft length to the accept length.** GLM-5.2's MTP head is strong — accept length runs high (4+ in many workloads, near-saturating at 5–6 in low-latency runs). Watch the server's reported **accept length** and adjust `--speculative-num-steps` / `--speculative-num-draft-tokens` accordingly: while accept length stays close to the draft-token count there is headroom to push them higher (more accepted tokens per step); if it falls well below, lower them — every rejected draft token is wasted verification compute.
- **Memory.** The FP8 weights are large (MoE total, not active params). Start around `--mem-fraction-static 0.8` on H200 (TP8) and tune up; raise it for the 4-GPU GB300 single-node layout (TP4).
- **DP-Attention + DeepEP** for the balanced/high-throughput strategies spreads attention across data-parallel ranks and routes MoE through DeepEP.
- **BF16 weights need more GPUs.** The full-precision build (`zai-org/GLM-5.2`, ~1.5 TB) does not fit a single 8×H200 / 8×B200 / 4×GB300 node. It fits single-node on **8×B300** (TP8, ~2.1 TB HBM) — **verified**; on the smaller GPUs it needs a **multi-node** layout (e.g. 2×8×H200 or 2×8×B200 at TP16, 2×4×GB300 at TP8), and those **multi-node BF16 recipes are still proposed/inferred** (`verified: false`). FP8 is the recommended deployment. Use the same DSA / MTP / chunked-prefill guidance as FP8. On B300, BF16 low-latency matches FP8 (the sm103 FP8 path is not yet optimized), but FP8 wins at the balanced/high-throughput points.
- **PD Disaggregation (prefill/decode).** GLM-5.2 is a DSA model and runs under prefill/decode disaggregation — toggle the **PD Disagg** card in the [Playground above](#playground) (pick a Prefill/Decode role + transfer backend, then front the roles with the `sgl-router` command the card prints). The Mooncake backend **auto-detects the InfiniBand HCA**, so no device flag is needed by default; only add `--disaggregation-ib-device mlx5_0` (your NIC) if auto-detection picks the wrong device or KV transfer fails to connect. On H200 Docker, expose the IB HCAs to the container (`--privileged --ulimit memlock=-1`, or `--device /dev/infiniband:/dev/infiniband --cap-add IPC_LOCK`) — without IB exposure Mooncake silently falls back to TCP.
- **Chunked-prefill size is regime-dependent.** At long input (8K+) the default `--chunked-prefill-size 2048` is too small and leaves the balanced point prefill-bound (queueing dominates TTFT). Raising it to `--chunked-prefill-size 32768` on the balanced recipe gave roughly **+34–78% output throughput and −39–59% TTFT** on 8×H200 and 8×B200 (8K-in / 1K-out) in our testing. It is **neutral for high-throughput** (decode-bound there) — keep the default. `--max-running-requests` tracks KV capacity, not a tuning free-for-all: ~60–90 concurrent 8K+1K FP8 requests fit on a single 8-GPU node, so pin balanced near `--max-running-requests 80` and let high-throughput run wider.

- **AMD GPUs (MI300X / MI325X / MI355X).** FP8 (`zai-org/GLM-5.2-FP8`) runs single-node at `tp=8` on all three. BF16 (`zai-org/GLM-5.2`, ~1.51 TB) only fits single-node on **MI325X** (2 TB HBM) and **MI355X** (2.3 TB); **MI300X** (1.5 TB) cannot hold the BF16 weights plus KV cache on one node, so use FP8 there (or a multi-node BF16 layout once validated). Use the DSA tilelang backend (`--dsa-prefill-backend tilelang --dsa-decode-backend tilelang`) and add `--chunked-prefill-size 131072` plus `--watchdog-timeout 1200` (20 min for weight loading). FP8 uses about half the memory of BF16 (~89 GB/GPU vs ~175 GB/GPU). GLM-5.2 and DeepSeek-V3.2 share the same model structure; for other DSA / HiSparse tips see the [DeepSeek-V3.2 cookbook](../DeepSeek/DeepSeek-V3_2).
- **MI355X MXFP4 (gfx950-only).** AMD publishes a Quark-quantized **`amd/GLM-5.2-MXFP4`** build for MI355X. It needs `--trust-remote-code` (Quark's custom quant config) with `--kv-cache-dtype fp8_e4m3` and the DSA triton backends (`--dsa-prefill-backend triton --dsa-decode-backend triton`, also SGLang's ROCm default). The measured AgentX deployment uses TP8/EP1 with the Gluon target MoE backend at concurrency 1–2, TP4/EP4 with HiCache at concurrency 4–14, and TP4/EP4 with DCP4 on HiCache at concurrency 16–48. The general-purpose MI355X Deploy panel cells use different batch shapes and remain marked unverified.

<Note>
**gfx950 block-FP8 accuracy: fixed as of the pinned MI355X image (`v0.5.13.post1-rocm720-mi35x-20260618`).** Earlier SGLang ROCm images miscompiled AMD aiter's `gemm_a8w8_blockscale_bpreshuffle` GEMM on gfx950 (ROCm 7.2): the error was small per layer but compounded across all 78 layers and silently corrupted output — in-context reasoning broke (GSM8K ≈ 0) while short factual prompts still looked fine. The root cause was a gfx950/ROCm-7.2 miscompile of the CK kernel (a packed illegal-type FMA that relied on an LLVM coercion pass removed in ROCm 7.2; non-deterministic wrong rows near tile boundaries). This is resolved in the pinned image and newer: GLM-5.2-FP8 on MI350X/MI355X (gfx950) was re-validated at TP4 and TP8 — **GSM8K ≈ 0.96 (0% invalid)** and **15/15 needle-in-haystack retrieval to ~118K tokens**. **MI300X / MI325X (gfx942) were never affected.** If you must run an older image, treat gfx950 FP8 output as unverified. Background: [sgl-project/sglang#28685](https://github.com/sgl-project/sglang/issues/28685) (analysis) and the upstream CK fix [ROCm/rocm-libraries#8639](https://github.com/ROCm/rocm-libraries/pull/8639) (scalar FMA + accumulator anchor; restores correctness and determinism at -O3).
</Note>

- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v1.0.0-rocm724-mi35x-20261202`. Choose the TP8/EP1 Gluon recipe for concurrency 1–2, TP4/EP4 with HiCache for concurrency 4–14, or TP4/EP4 with DCP4 (`--dcp-size 4`) on HiCache for concurrency 16–48. The DCP4 arm keeps its own host tier at 256 GB a rank; images before #45205 reject HiCache with DCP and EAGLE. MTP remains unvalidated for GLM-5.2 on MI300X/MI325X and for the other MI355X checkpoint precisions.

- **Ascend NPU (A3 Series) topology.** One A3 node is 8 cards x 2 dies = **16 devices**, so every A3 recipe runs `--tp-size 16` per node. **Single Node** is PD mixed on one node; the **Prefill role** / **Decode role** on the PD Disagg card are one node each, so a 1P1D pair spans two nodes and is fronted by the router command the panel emits below the recipe. Send client traffic to the router, not to either role.
- **Ascend weights and the MTP head.** The msModelSlim W8A8 build is ~774 GB and fits one node's 16 x 64 GB; the BF16 checkpoint (~1.5 TB) needs two. Quantization covers the main model only: in the shard that holds layer 78 the tensors are BF16 and F32 with no INT8, while ordinary layers in the same shard are INT8 plus F32 scales. That is why every A3 recipe passes `--speculative-draft-model-quantization unquant` -- the nextn head is served unquantized.
- **Prepare the Ascend host.** The tutorial's recipes assume the CPUs are in performance mode with the NUMA balancer out of the way. Run this on the host before starting the server:

  ```bash Command
  echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
  sysctl -w vm.swappiness=0
  sysctl -w kernel.numa_balancing=0
  sysctl -w kernel.sched_migration_cost_ns=50000
  ```

- **Wire up the two nodes (A3 PD only).** Set `HCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` to the interface that carries **that node's own** IP, and give both roles the **same** `ASCEND_MF_STORE_URL`, pointing at the prefill node -- it is the rendezvous for the KV transfer. Start the prefill role first, then the decode role.

## 3. Advanced Usage

### 3.1 Reasoning

GLM-5.2 is a hybrid-reasoning model. Enable the `glm45` reasoning parser (toggle **Reasoning Parser** in the **Parsers** card of the [Playground above](#playground)) to separate thinking from the final answer — thinking lands in `message.reasoning_content`, the answer in `message.content`. Thinking is on by default; turn it off with `chat_template_kwargs: {"enable_thinking": False}` (the template variable is `enable_thinking`, not `thinking`).

**Reasoning effort.** Pass `chat_template_kwargs: {"reasoning_effort": ...}` to inject a `Reasoning Effort: <level>` system line (only while thinking is on). **The template wires only two effective levels — `Max` and `High` — and if you don't pass `reasoning_effort` at all you get `Max`, the highest.** `"high"` is the *only* value that lowers effort; every other value (including `"low"` and `"medium"`) falls through to `Max`:

| `reasoning_effort` | Injected system line | Effect |
|---|---|---|
| *(not passed / unset)* | `Reasoning Effort: Max` | **default — highest reasoning** |
| `"high"` | `Reasoning Effort: High` | dials reasoning **down** |
| `"low"`, `"medium"`, any other value | `Reasoning Effort: Max` | falls through to `Max` (not a distinct level) |

<Accordion title="Reasoning Example (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="zai-org/GLM-5.2-FP8",
    messages=[{"role": "user", "content": "What is 15% of 240?"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"}},
)
msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Answer:", msg.content)
```

</Accordion>

<Accordion title="Example Output">

```text Output
Reasoning: 1.  **Identify the core question:** The user wants to find 15% of 240.
2.  **Convert the percentage to a decimal:** 15% = 0.15
3.  **Multiply by the total:** 0.15 * 240 = 36
    (Quick mental math: 10% of 240 = 24; 5% = 12; 24 + 12 = 36.)

Answer: 15% of 240 is **36**.

Here is how you can calculate it:
0.15 × 240 = 36
```

</Accordion>

### 3.2 Tool Calling

Enable the `glm47` tool-call parser (toggle **Tool Call Parser** in the **Parsers** card of the [Playground above](#playground)) to surface structured tool calls via `message.tool_calls`. GLM-5.2 emits the newer `<tool_call>…<arg_key>…<arg_value>…` format, so it needs the **`glm47`** parser — the older `glm45` parser does not parse it (the call would be left as raw text in `content`). On thinking mode the turn also fills `reasoning_content`, so print both fields.

<Accordion title="Tool Calling Example (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]
resp = client.chat.completions.create(
    model="zai-org/GLM-5.2-FP8",
    messages=[{"role": "user", "content": "What's the weather in Paris?"}],
    tools=tools,
)
msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Tool calls:", msg.tool_calls)
```

</Accordion>

<Accordion title="Example Output">

```text Output
Reasoning: The user wants to know the weather in Paris. I'll call the get_weather function with "Paris" as the city.

Tool calls: [
  {
    "id": "call_13fcd52146934b7781d06d4a",
    "type": "function",
    "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}
  }
]
```

</Accordion>

### 3.3 HiCache (Hierarchical KV Caching)

For long-context, prefix-heavy workloads, enable hierarchical KV caching to spill cold KV blocks to host memory (toggle the **Hierarchical KV Cache** card in the [Playground above](#playground)). Useful given GLM-5.2's 1M-token window; pair `--hicache-ratio` with a write policy that matches your reuse pattern.

### 3.4 Claude Code Integration

GLM-5.2's strong reasoning + tool-calling makes it a good backend for [Claude Code](https://code.claude.com/docs/en/overview), Anthropic's agentic CLI. SGLang exposes the Anthropic-compatible `/v1/messages` endpoint on every server, so Claude Code can talk to a GLM-5.2 server with only environment variables — no code change. Launch the server with `--reasoning-parser glm45 --tool-call-parser glm47` (any recipe from the Deployment panel above works), then:

```bash Command
export ANTHROPIC_BASE_URL="http://127.0.0.1:30000"
export ANTHROPIC_AUTH_TOKEN="dummy"
export API_TIMEOUT_MS="3000000"
export CLAUDE_CODE_AUTO_COMPACT_WINDOW="1000000"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
export ANTHROPIC_DEFAULT_HAIKU_MODEL="glm-5.2[1m]"
export ANTHROPIC_DEFAULT_SONNET_MODEL="glm-5.2[1m]"
export ANTHROPIC_DEFAULT_OPUS_MODEL="glm-5.2[1m]"
claude
```

Two of these matter specifically for GLM-5.2:

- **`CLAUDE_CODE_ATTRIBUTION_HEADER=0`** — Claude Code prepends a per-request attribution block to the system prompt. GLM-5.2's chat template renders `tools` **before** `system`, so that per-request hash is the first token to diverge between turns and the radix prefix cache re-prefills the whole system + history every turn. This env removes the block and restores prefix-cache reuse.
- **`glm-5.2[1m]`** as the model name — the `[1m]` suffix is the client-side hint that enables Claude Code's 1M-context beta, matching GLM-5.2's 1,048,576-token window. Without it, context is capped well below 1M. SGLang does not validate the `model` field, so any name is accepted server-side.

For the full setup (streaming, tool-use, count_tokens, persisting env in `~/.claude/settings.json`, troubleshooting), see [Anthropic-Compatible API](../../../docs/basic_usage/anthropic_api).

### 3.5 Context Parallelism

<Warning>
Zigzag prefill CP (`--cp-strategy zigzag`) is temporarily unavailable for GLM-5.2. For prefill CP on CUDA, use `interleave` as shown below. Attention DP is supported: each DP group uses `tp_size / attn_dp_size` CP ranks. Dense FFNs retain the configured TP width; use `--moe-dense-tp-size 1` for local dense computation.
</Warning>

Prefill context parallelism can help with reduction of TTFT under long context. To enable prefill context parallelism for GLM 5.2, please append the following arguments:
```bash
--attn-cp-size 8 \
--enable-prefill-cp \
--cp-strategy interleave \
```
which splits the sequence equally across `--attn-cp-size` ranks during attention forward. The trade off for prefill CP is that it will introduce extra all-gather operation before indexer-topk and attention kernels, so it will increase latency for decode (in unified deployment) or short prefill.

When deploying with PD Disaggregation, the prefill node can choose to enable [LayerSplit](https://z.ai/blog/scaling-pain) technique with
```bash
--enable-dsa-cache-layer-split \
--attn-cp-size 8 \
--cp-strategy interleave \
```
With LayerSplit, the kv cache on each rank can be sharded over the CP attention group, and prefetched when necessary. This can reduce kv cache memory by up to 75%, thus increasing the throughput on prefill side.
