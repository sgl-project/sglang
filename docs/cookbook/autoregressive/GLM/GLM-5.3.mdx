---
title: GLM-5.3
description: "Deploy GLM-5.3 with SGLang — Z.ai's DeepSeek-Sparse-Attention (DSA) Mixture-of-Experts model with MTP speculative decoding and 1M context, on H200, B200, B300, GB300, and AMD MI300X/MI325X/MI355X, plus Ascend NPU recipes."
tag: NEW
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
[GLM-5.3 deployment tutorial](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/glm_5_3#installation) to start a container with the NPU devices, driver mounts, and checkpoint directory. Run the setup and the generated **Python** command inside that container.

<Tabs>
<Tab title="A3">

```bash Command
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B051
```

This CANN 9.2.0 image requires a compatible SGLang build, TorchNPU, ATB, and custom operators before serving. Set `SGLANG_ROOT` to that source checkout.

Run the following setup before copying the generated command (CANN 9.2.0). CPU tuning requires host privileges.

```bash Command
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY ASCEND_LAUNCH_BLOCKING
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/Ascend/cann-9.2.0/opp/vendors/customize/bin/set_env.bash
SGLANG_ROOT=/path/to/sglang
export PYTHONPATH="${SGLANG_ROOT}/python:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/op_api/lib:${LD_LIBRARY_PATH:-}"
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

Use a locally prepared **W8A8** checkpoint for A3. On 950PR/DT series, both unified serving and PD disaggregation use the same **W8A8C8_MXFP8** checkpoint. Both 950PR/DT series recipes explicitly use FP8 E4M3 KV cache and BF16 draft KV cache.

Replace network placeholders such as `<network-interface>`, `<prefill-head-ip>`, and `<decode-head-ip>` in the generated NPU command with your cluster settings.

</Accordion>

Pick your hardware + recipe to generate the launch command. The three serving strategies cover the common operating points:

- **Low-Latency** — fastest reply for a single user. Pick for chat.
- **Balanced** — good speed with several users at once. Use for typical multi-user serving.
- **High-Throughput** — most tokens per second across many users. Best for batch jobs.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config }     from "/src/snippets/configs/zai-org/glm-5.3.jsx";
import { benchmarks } from "/src/snippets/configs/zai-org/glm-5.3-benchmarks.jsx";

<Deployment config={config} benchmarks={benchmarks} agenticLink="agentic-long-context-deployment" />

<Warning>
  All recipes here run the DSA indexer top-k on the default `--dsa-topk-backend sgl-kernel`. Other top-k backend choices have not been fully validated on GLM-5.3.
</Warning>

## Playground

The Playground is where you experiment with **SGLang features beyond the deployment matrix**. It lets you turn on additional knobs on top of whichever cell the Deploy panel is currently showing.

import { Playground } from "/src/snippets/_playground.jsx";

<Playground config={config} />

## Agentic Long-Context Deployment

Agentic workloads, such as coding agents and other multi-turn, tool-using assistants, send long prompts whose prefixes grow and repeat from turn to turn. Serving them well depends on reusing the KV cache across turns, offloading it beyond GPU memory, and keeping each session on the workers that already hold its prefix. This section gives complete launch commands for such deployments, each benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) and linked to the run that measured it. Pick a hardware platform, checkpoint, deployment shape, concurrency, KV cache offloading mechanism and router to get every process of the deployment as a raw command, one tab per process in launch order.

- **Router.** Each configuration was submitted behind one front door: Dynamo (`dynamo.frontend` with `dynamo.sglang` workers) or SGLang (`sglang.launch_server`, behind a router when there are several workers or DP-attention ranks).
- **KV offload.** Choose among these KV cache offloading mechanisms: none (GPU KV only), HiCache (host DRAM), or a Mooncake store attached through the external linker. The Mooncake option needs an image whose SGLang build includes `--enable-unified-cache-external-linker`.
- **Container image.** Run the commands inside the image listed for each configuration. Several are SGLang nightly images, so flag names follow that image.

import { AgentX } from "/src/snippets/_agentx.jsx";
import { agentx } from "/src/snippets/agentx/zai-org/glm-5.3.jsx";

<AgentX data={agentx} />

### MI355X deployment measured with SemiAnalysis InferenceX

MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #5306](https://github.com/SemiAnalysisAI/InferenceX/pull/5306), [sweep run](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/46568710643)): TP4·EP4 with HiCache at concurrency 4–20, and TP8·EP1 with GPU-resident KV and the AMD monokernel at concurrency 1–4.

- **Container image.** `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261120` (`sha256:d548ce1ad6479ec8004521e1964a464ebecd8b1f28b4625cf05b88646264a386`), the image tested in InferenceX. Its sgl-amd-mono ([`32a1220`](https://github.com/sgl-project/sgl-amd-mono/commit/32a1220)) serves the MXFP4 checkpoints on the gfx950 monokernel. Images from 20261121 to 20261130 include SGLang's EAGLE draft capture check ([`2b248971db`](https://github.com/sgl-project/sglang/commit/2b248971db)), which rejects the monokernel's NextN draft at startup (`none of the N captured decode graphs ... runs glm53_nextn_hip's monokernels`); [#53137](https://github.com/sgl-project/sglang/pull/53137) skips that check for draft runners from the 20261201 image on, which these recipes have not been measured with yet. The checkpoint needs [#40776](https://github.com/sgl-project/sglang/pull/40776) to load, which the `v0.5.22` release does not have.
- **Batch limits.** For TP4·EP4, set `--max-running-requests` and `--cuda-graph-max-bs-decode` to twice the concurrency; the command below uses concurrency 10.
- **Monokernel.** `--enable-amd-monokernel` runs the verify step of one or two running requests (4 or 8 tokens) and the NextN draft steps on the gfx950 monokernel; larger steps take the normal forward. It needs the `aiter`/`auto` MoE runner (`--moe-runner-backend auto`; Gluon is rejected) and EAGLE 3/1/4: the NextN draft's row-table Triton kernel uses `tl.arange` over the draft width, which must be a power of two, so 5/1/6 fails to compile at startup. The TP8 command keeps `--max-running-requests` and `--cuda-graph-max-bs-decode` at 80 at every concurrency (1, 2 and 4).
- **HiCache.** `--hicache-size` is the host tier in GB per rank, so 180 GB needs about 720 GB of host memory across the four ranks. With `--hicache-write-policy write_back`, a page reaches the host tier when it leaves the GPU, so the host tier adds to the device KV capacity instead of mirroring it.
- **TreeCore backend.** Set `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python` with write-back. Each rank picks the Rust or the Python TreeCore on its own, and the two fold the write-back reclaim digest differently, so ranks that end up on different cores stop the scheduler with `write_back duplicate-reclaim victims diverged across PP/TP ranks` ([#48112](https://github.com/sgl-project/sglang/pull/48112)).
- **Prefill CUDA graphs.** TP4·EP4 captures prefill with `--cuda-graph-backend-prefill breakable`. TP8·EP1 keeps eager prefill, as in the InferenceX recipe: in the `20261025` image, aiter `gemm_afp4wfp4` returned non-finite rows for the TP8 dense `down_proj` shape under prefill graphs, and the sampler's device assert then stopped the server.

```bash TP4·EP4 (concurrency 4–20)
SGLANG_OPT_USE_TOPK_V2=true \
SGLANG_TIMEOUT_KEEP_ALIVE=900 \
SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
python -m sglang.launch_server \
  --model-path amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --tp-size 4 \
  --ep-size 4 \
  --trust-remote-code \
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
  --cuda-graph-backend-prefill breakable \
  --enable-hierarchical-cache \
  --hicache-size 180 \
  --hicache-write-policy write_back \
  --watchdog-timeout 1800 \
  --host 0.0.0.0 \
  --port 30000
```

```bash TP8·EP1 with the AMD monokernel (concurrency 1–4)
SGLANG_OPT_USE_TOPK_V2=true \
SGLANG_TIMEOUT_KEEP_ALIVE=900 \
SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
python -m sglang.launch_server \
  --model-path amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --tp-size 8 \
  --ep-size 1 \
  --trust-remote-code \
  --moe-runner-backend auto \
  --kv-cache-dtype fp8_e4m3 \
  --dsa-prefill-backend triton \
  --dsa-decode-backend triton \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --chunked-prefill-size 32768 \
  --mem-fraction-static 0.85 \
  --max-running-requests 80 \
  --cuda-graph-max-bs-decode 80 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --enable-amd-monokernel \
  --watchdog-timeout 1800 \
  --host 0.0.0.0 \
  --port 30000
```

### MI355X FP8 deployment with the AMD monokernel

Official FP8 checkpoint `zai-org/GLM-5.3` with EAGLE MTP, an FP8 E4M3 KV cache, and the AMD monokernel on MI355X, measured with the InferenceX AgentX harness ([InferenceX #5168](https://github.com/SemiAnalysisAI/InferenceX/pull/5168), [sweep run](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45896778660)) on `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261119`: TP8·EP1 with GPU-resident KV at concurrency 1–4. Concurrency counts live sessions, not requests, because subagent branches fan out within one session.

- **Checkpoint.** The monokernel serves the FP8 block-128 checkpoint and, from sgl-amd-mono [`b504de5c`](https://github.com/sgl-project/sgl-amd-mono/commit/b504de5c), the Quark MXFP4 one; the [MXFP4 recipe above](#mi355x-deployment-measured-with-semianalysis-inferencex) runs it at TP8·EP1.
- **Monokernel.** `--enable-amd-monokernel` runs the target model's verify step on the gfx950 monokernel when one or two requests are running (4 or 8 tokens a step). Larger steps take the normal forward, so the kernel serves fewer steps as concurrency grows.
- **KV cache.** Keep `--kv-cache-dtype fp8_e4m3`. The monokernel also accepts the BF16 cache, but BF16 KV slows the DSA prefill and raises TTFT on long agentic prompts.
- **Container image.** Use `lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-20261105` or a later MI35x image, except the images from 20261121 to 20261130, whose EAGLE draft capture check rejects the monokernel's NextN draft (see the [MXFP4 recipe](#mi355x-deployment-measured-with-semianalysis-inferencex)). Its SGLang pins sgl-amd-mono [`e52803f9`](https://github.com/sgl-project/sgl-amd-mono/commit/e52803f9d2b7dabff4bfd2f53ec25c03d56af947), which contains the FP8 KV support of [sgl-amd-mono#60](https://github.com/sgl-project/sgl-amd-mono/pull/60) and the GLM-5.3 kernels of [sgl-amd-mono#85](https://github.com/sgl-project/sgl-amd-mono/pull/85) and [#86](https://github.com/sgl-project/sgl-amd-mono/pull/86). With a pin that predates sgl-amd-mono#60, the monokernel does not accept the FP8 KV cache, and the server exits at startup.

`--max-running-requests` and `--cuda-graph-max-bs-decode` stay at 80 at every concurrency.

```bash TP8·EP1 (concurrency 1–4)
SGLANG_OPT_USE_TOPK_V2=false \
SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
HSA_ENABLE_SDMA=0 \
SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1 \
sglang serve \
  --model-path zai-org/GLM-5.3 \
  --trust-remote-code \
  --tp 8 \
  --ep-size 1 \
  --dsa-prefill-backend triton \
  --dsa-decode-backend triton \
  --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --enable-amd-monokernel \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 32768 \
  --cuda-graph-backend-prefill breakable \
  --max-running-requests 80 \
  --cuda-graph-max-bs-decode 80 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --watchdog-timeout 1800
```

### MI355X FP8 deployment with HiCache

Official FP8 checkpoint `zai-org/GLM-5.3` at concurrency 8 and 10 on one 8×MI355X node, measured in the same sweep ([InferenceX #5168](https://github.com/SemiAnalysisAI/InferenceX/pull/5168), [sweep run](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45896778660)) on `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261119`: TP8·EP1 with HiCache and without the monokernel. HiCache adds a host KV pool as large as the GPU pool (`--hicache-ratio 1.0`) with selective write-through.

The braced value `{max-running-requests}` is twice the concurrency and sets both `--max-running-requests` and `--cuda-graph-max-bs-decode`. Throughput and interactivity are defined as in the [DCP4 recipe below](#mi355x-fp8-high-concurrency-deployment-with-dcp4).

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left",  padding: "10px 12px", fontWeight: 700, width: "40%"}}>Concurrency</th>
      <th style={{textAlign: "right", padding: "10px 12px", fontWeight: 700}}>8</th>
      <th style={{textAlign: "right", padding: "10px 12px", fontWeight: 700}}>10</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px"}}>max-running-requests</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>16</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>20</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Throughput (tok/s/GPU)</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>5,779</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>7,193</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>P90 interactivity (tok/s/user)</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>113.5</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>99.0</td>
    </tr>
  </tbody>
</table>

```bash TP8·EP1 with HiCache (concurrency 8–10)
SGLANG_OPT_USE_TOPK_V2=false \
sglang serve \
  --model-path zai-org/GLM-5.3 \
  --trust-remote-code \
  --tp 8 \
  --ep-size 1 \
  --dsa-prefill-backend triton \
  --dsa-decode-backend triton \
  --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 32768 \
  --max-running-requests {max-running-requests} \
  --cuda-graph-max-bs-decode {max-running-requests} \
  --enable-hierarchical-cache \
  --hicache-ratio 1.0 \
  --hicache-write-policy write_through_selective \
  --hicache-io-backend direct \
  --hicache-mem-layout page_first_direct \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --watchdog-timeout 1800
```

### MI355X FP8 high-concurrency deployment with DCP4

Official FP8 checkpoint `zai-org/GLM-5.3` at concurrency 16 and 24 on one 8×MI355X node, measured with the InferenceX AgentX harness ([InferenceX #5168](https://github.com/SemiAnalysisAI/InferenceX/pull/5168), [sweep run](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45896778660)) on `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261119`. Below concurrency 16, use the [monokernel recipe](#mi355x-fp8-deployment-with-the-amd-monokernel) at concurrency 1–4 and the [HiCache recipe](#mi355x-fp8-deployment-with-hicache) at 8–10.

- **Decode context parallelism.** At TP8 every rank holds a full copy of the KV cache, so the pool stays near 3.3M tokens. From concurrency 16, the agentic working set no longer fits: cached prefixes are evicted, the prefix-cache hit rate drops to 93%, and recomputed prefill stalls decode. `--dcp-size 4` shards the KV cache over four ranks, which raises the pool to about 10.5M tokens and the hit rate to 97%. At concurrency 8 and 10 the cache already fits, and DCP4 measured lower than DCP1 because of its extra per-step cost.
- **KV cache.** The GPU pool holds the working set at DCP4, so these commands run without HiCache. Adding `--enable-hierarchical-cache --hicache-ratio 1.0` changed throughput by less than 1% in a local one-hour run.
- **Prefill.** Pass `--cuda-graph-backend-prefill disabled`: breakable prefill CUDA graphs fail with DCP larger than 1 on this image. The prefill delayer batches up to two long prefills instead of interleaving them one at a time with decode. Keep `--chunked-prefill-size 32768`. With 16384-token chunks, the DSA indexer ran out of GPU memory during a cold long-context prefill.
- **MTP.** EAGLE runs 3 steps with 4 draft tokens. 5 steps with 6 draft tokens slowed each decode step enough to cancel the higher acceptance length.

The braced value `{max-running-requests}` is twice the concurrency and sets both `--max-running-requests` and `--cuda-graph-max-bs-decode`. Throughput counts input and output tokens per second per GPU. Interactivity is the output tokens per second each session sees at the P90 inter-token latency. The sweep used synthetic MTP acceptance at the GLM-5.3 golden acceptance length (2.94 for 3 steps).

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left",  padding: "10px 12px", fontWeight: 700, width: "40%"}}>Concurrency</th>
      <th style={{textAlign: "right", padding: "10px 12px", fontWeight: 700}}>16</th>
      <th style={{textAlign: "right", padding: "10px 12px", fontWeight: 700}}>24</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px"}}>max-running-requests</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>32</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>48</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Throughput (tok/s/GPU)</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>9,415</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>13,478</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>P90 interactivity (tok/s/user)</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>62.5</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>40.6</td>
    </tr>
  </tbody>
</table>

```bash TP8·DCP4 (concurrency 16–24)
SGLANG_OPT_USE_TOPK_V2=false \
sglang serve \
  --model-path zai-org/GLM-5.3 \
  --trust-remote-code \
  --tp 8 \
  --ep-size 1 \
  --dcp-size 4 \
  --dsa-prefill-backend triton \
  --dsa-decode-backend triton \
  --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 32768 \
  --max-prefill-tokens 16384 \
  --cuda-graph-backend-prefill disabled \
  --max-running-requests {max-running-requests} \
  --cuda-graph-max-bs-decode {max-running-requests} \
  --enable-prefill-delayer \
  --prefill-delayer-max-delay-ms 800 \
  --prefill-delayer-max-delay-passes 32 \
  --prefill-delayer-queue-min-ratio 0.5 \
  --prefill-max-requests 2 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --watchdog-timeout 1800
```

## 1. Model Introduction

**GLM-5.3** is Z.ai's flagship Mixture-of-Experts model built on **DeepSeek Sparse Attention (DSA)**: a lightning indexer selects a sparse set of key tokens per query (top-2048), so attention cost stays near-constant as context grows. It keeps the same base architecture while updating post-training for complex coding and long-horizon tasks. It ships in two precisions — **FP8** (`zai-org/GLM-5.3`) and full **BF16** (`zai-org/GLM-5.3-BF16`) — both with **78 transformer layers**, **256 routed experts** (8 active per token), a **1M-token context window**, and a single **MTP (Multi-Token Prediction)** layer for built-in EAGLE-style speculative decoding. FP8 is the recommended deployment; BF16 (~1.5 TB) needs an 8×B300 node or a multi-node setup. For Blackwell, RadixArk publishes an **experimental NVFP4** build (`RadixArk/GLM-5.3-NVFP4`, Model Optimizer) that quantizes only the routed experts' linear weights and activations to 4-bit (attention, shared experts, dense layers, MTP, embeddings, and the LM head stay unquantized), cutting the weight footprint to ~0.45 TB so a 4-GPU GB300 node can serve it with TP4. **The NVFP4 cells are experimental** — benchmark data (accuracy / throughput) is still pending; treat them as provisional until the benchmark cards fill in.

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
      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/zai-org/GLM-5.3">GLM-5.3</a></strong></td>
      <td style={{padding: "9px 12px"}}>MoE · DSA · 256 experts (top-8) · MTP · FP8</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>1,048,576</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/zai-org/GLM-5.3-BF16">GLM-5.3-BF16</a></strong></td>
      <td style={{padding: "9px 12px"}}>MoE · DSA · 256 experts (top-8) · MTP · BF16</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>1,048,576</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/RadixArk/GLM-5.3-NVFP4">GLM-5.3-NVFP4</a></strong></td>
      <td style={{padding: "9px 12px"}}>MoE · DSA · 256 experts (top-8) · MTP · NVFP4</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>1,048,576</td>
    </tr>
  </tbody>
</table>

**Recommended generation:** `temperature=1.0`, `top_p=0.95` (the checkpoint's `generation_config.json` defaults; informational — do not hardcode in client code).

**Resources:** [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) · [GLM-5.3-BF16](https://huggingface.co/zai-org/GLM-5.3-BF16) · [GLM-5.3-NVFP4](https://huggingface.co/RadixArk/GLM-5.3-NVFP4).

## 2. Configuration Tips

- **DeepSeek Sparse Attention (DSA).** GLM-5.3 uses the `glm_moe_dsa` architecture; SGLang auto-selects the DSA attention backends (`flashmla_sparse` prefill, `fa3` decode, `sgl-kernel` indexer topk). No attention-backend flag is needed on the supported hardware. SGLang also auto-selects the KV-cache dtype for DSA models — `fp8_e4m3` on Blackwell (B200/GB300/B300, which then routes DSA through the TensorRT-LLM backend) and `bf16` on Hopper (H200) — so no `--kv-cache-dtype` flag is required. On Hopper, pairing `--kv-cache-dtype fp8_e4m3` with `--dsa-prefill-backend flashmla_sparse_q8 --dsa-decode-backend flashmla_kv` selects the native FP8 sparse prefill kernel (computes directly on the fp8 KV cache with no fp8→bf16 dequantization round-trip; GLM-5.3's 64 query heads match the kernel's native tile) — see the [DeepSeek-V3.2 page](../DeepSeek/DeepSeek-V3_2) for kernel details; the optional `SGLANG_ENABLE_DSA_Q8KV8_*` performance env vars are documented in `python/sglang/srt/environ.py`.
- **MTP / speculative decoding.** The checkpoint ships one nextn layer. Enable EAGLE MTP for lower latency (`--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6` for low-latency; `1-1-2` for balanced). The config's `index_share_for_mtp_iteration` reuses the DSA indexer's topk across draft steps (effective only at `--speculative-eagle-topk 1`). Watch the server's reported **accept length** and adjust `--speculative-num-steps` / `--speculative-num-draft-tokens`: lower the draft length when rejected draft tokens create excess verification work.
- **DFlash2 (block-diffusion draft).** The **Speculative** card in the [Playground above](#playground) also offers **DFlash2**, which replaces the in-checkpoint MTP layer with the separately trained block-diffusion drafter [`incoai/GLM-5.3-DFlash2`](https://huggingface.co/incoai/GLM-5.3-DFlash2). It proposes a whole block per step and the target verifies the block in one forward pass, so output quality stays the target's. The block size — 8, i.e. 7 draft tokens per verification step — comes from the draft checkpoint's own `dflash_config`, so no `--speculative-num-draft-tokens` is passed; the draft is a small dense model and runs on `fa4` instead of the target's DSA backends. Note that DFLASH runs on **CUDA/NPU only** and rejects **DP-Attention**, so turn DP-Attention off in the **Attention** card before selecting it on a high-throughput base. The draft repository is public but licensed CC BY-NC-ND 4.0 for research and evaluation.
- **Memory.** The FP8 weights are large (MoE total, not active params). Start around `--mem-fraction-static 0.8` on H200 (TP8) and tune up; raise it for the 4-GPU GB300 single-node layout (TP4).
- **DP-Attention + DeepEP** for the balanced/high-throughput strategies spreads attention across data-parallel ranks and routes MoE through DeepEP.
- **BF16 weights need more GPUs.** The full-precision build (`zai-org/GLM-5.3-BF16`, ~1.5 TB) does not fit a single 8×H200 / 8×B200 / 4×GB300 node. It fits single-node on **8×B300** (TP8, ~2.1 TB HBM); on the smaller GPUs it needs a **multi-node** layout (e.g. 2×8×H200 or 2×8×B200 at TP16, 2×4×GB300 at TP8). FP8 is the recommended deployment. Use the same DSA / MTP / chunked-prefill guidance as FP8.
- **PD Disaggregation (prefill/decode).** GLM-5.3 is a DSA model and runs under prefill/decode disaggregation — toggle the **PD Disagg** card in the [Playground above](#playground) (pick a Prefill/Decode role + transfer backend, then front the roles with the `sgl-router` command the card prints). The Mooncake backend **auto-detects the InfiniBand HCA**, so no device flag is needed by default; only add `--disaggregation-ib-device mlx5_0` (your NIC) if auto-detection picks the wrong device or KV transfer fails to connect. On H200 Docker, expose the IB HCAs to the container (`--privileged --ulimit memlock=-1`, or `--device /dev/infiniband:/dev/infiniband --cap-add IPC_LOCK`) — without IB exposure Mooncake silently falls back to TCP.
- **Chunked-prefill size is regime-dependent.** For long-input balanced workloads, start with `--chunked-prefill-size 32768` and tune it together with `--max-running-requests` for your input length and KV capacity. Keep the default chunked-prefill size for the high-throughput recipe unless profiling shows that prefill is the bottleneck.

- **AMD GPUs (MI300X / MI325X / MI355X).** FP8 (`zai-org/GLM-5.3`) runs single-node at `tp=8` on all three. BF16 (`zai-org/GLM-5.3-BF16`, ~1.51 TB) only fits single-node on **MI325X** (2 TB HBM) and **MI355X** (2.3 TB); **MI300X** (1.5 TB) cannot hold the BF16 weights plus KV cache on one node, so use FP8 there. Use the DSA tilelang backend (`--dsa-prefill-backend tilelang --dsa-decode-backend tilelang`) and add `--chunked-prefill-size 131072` plus `--watchdog-timeout 1200` (20 min for weight loading). GLM-5.3 and DeepSeek-V3.2 share the same model structure; for other DSA / HiSparse tips see the [DeepSeek-V3.2 cookbook](../DeepSeek/DeepSeek-V3_2).
- **MTP / EAGLE speculative decoding on AMD.** On MI355X, the FP8 low-latency Deploy cell serves EAGLE with 3 steps, top-k 1, and 4 draft tokens, as the [MI355X FP8 agentic recipe](#mi355x-fp8-deployment-with-the-amd-monokernel) does. The Playground's 1-1-2 and 5-1-6 presets also run on the MI355X FP8 cells, except 5-1-6 on the high-throughput cell, which runs out of memory at startup. The [MI355X MXFP4 AgentX commands](#mi355x-deployment-measured-with-semianalysis-inferencex) run five-step EAGLE at TP4·EP4 and EAGLE 3/1/4 with the monokernel at TP8·EP1, on `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261120`. The other AMD Deploy cells serve without MTP, and MTP is not validated with the BF16 checkpoint or on MI300X / MI325X.

## 3. Advanced Usage

### 3.1 Reasoning

GLM-5.3 is a reasoning model, and generated commands enable `--reasoning-parser auto` (which resolves to `glm45` for GLM-5.3) by default so thinking is separated from the final answer — thinking lands in `message.reasoning_content`, the answer in `message.content`. Without the parser the server returns the thinking and the answer as one `content` string with a stray `</think>` between them, because the chat template opens `<think>` in the generation prompt. You can disable **Reasoning Parser** in the **Parsers** card of the [Playground above](#playground) when an integration needs that raw format. The chat template defaults `clear_thinking` to `false`; for multi-turn chat, pass `chat_template_kwargs: {"clear_thinking": True}` so previous reasoning is cleared before the next response.

**Reasoning effort.** Pass `chat_template_kwargs: {"reasoning_effort": ...}` to select `low`, `high`, or `max`. If you omit it or pass another value, the template uses `max`.

| `reasoning_effort` | Injected system line | Effect |
|---|---|---|
| *(not passed / unset)*, `"max"` | `Reasoning Effort: Max` | default — highest reasoning effort |
| `"high"` | `Reasoning Effort: High` | high reasoning effort |
| `"low"` | `Reasoning Effort: Low` | low reasoning effort |
| any other value | `Reasoning Effort: Max` | falls back to the default |

<Accordion title="Reasoning Example (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="zai-org/GLM-5.3",
    messages=[{"role": "user", "content": "What is 15% of 240?"}],
    extra_body={"chat_template_kwargs": {"clear_thinking": True, "reasoning_effort": "high"}},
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

Generated commands enable `--tool-call-parser auto` by default, so structured calls are returned in `message.tool_calls` with `finish_reason: "tool_calls"`. `auto` resolves to **`glm47`** for GLM-5.3: the model emits the newer `<tool_call>…<arg_key>…<arg_value>…` format, which the older `glm` parser does not parse (the call would be left as raw text in `content`). Running with no tool-call parser fails the same way, and `finish_reason` stays `"stop"`, so an agent loop never sees the call. You can disable **Tool Call Parser** in the **Parsers** card of the [Playground above](#playground) when tool calling is not needed. On thinking mode the turn also fills `reasoning_content`, so print both fields.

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
    model="zai-org/GLM-5.3",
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

For long-context, prefix-heavy workloads, enable hierarchical KV caching to spill cold KV blocks to host memory (toggle the **Hierarchical KV Cache** card in the [Playground above](#playground)). Useful given GLM-5.3's 1M-token window; pair `--hicache-ratio` with a write policy that matches your reuse pattern.

### 3.4 Claude Code Integration

GLM-5.3's strong reasoning + tool-calling makes it a good backend for [Claude Code](https://code.claude.com/docs/en/overview), Anthropic's agentic CLI. SGLang exposes the Anthropic-compatible `/v1/messages` endpoint on every server, so Claude Code can talk to a GLM-5.3 server with only environment variables — no code change. Launch the server with `--reasoning-parser auto --tool-call-parser auto` (any recipe from the Deployment panel above works), then:

```bash Command
export ANTHROPIC_BASE_URL="http://127.0.0.1:30000"
export ANTHROPIC_AUTH_TOKEN="dummy"
export API_TIMEOUT_MS="3000000"
export CLAUDE_CODE_AUTO_COMPACT_WINDOW="1000000"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
export ANTHROPIC_DEFAULT_HAIKU_MODEL="glm-5.3[1m]"
export ANTHROPIC_DEFAULT_SONNET_MODEL="glm-5.3[1m]"
export ANTHROPIC_DEFAULT_OPUS_MODEL="glm-5.3[1m]"
claude
```

Two of these matter specifically for GLM-5.3:

- **`CLAUDE_CODE_ATTRIBUTION_HEADER=0`** — Claude Code prepends a per-request attribution block to the system prompt. GLM-5.3's chat template renders `tools` **before** `system`, so that per-request hash is the first token to diverge between turns and the radix prefix cache re-prefills the whole system + history every turn. This env removes the block and restores prefix-cache reuse.
- **`glm-5.3[1m]`** as the model name — the `[1m]` suffix is the client-side hint that enables Claude Code's 1M-context beta, matching GLM-5.3's 1,048,576-token window. Without it, context is capped well below 1M. SGLang does not validate the `model` field, so any name is accepted server-side.

For the full setup (streaming, tool-use, count_tokens, persisting env in `~/.claude/settings.json`, troubleshooting), see [Anthropic-Compatible API](../../../docs/basic_usage/anthropic_api).

### 3.5 Context Parallelism

<Warning>
Zigzag prefill CP (`--cp-strategy zigzag`) is temporarily unavailable for GLM-5.3. For prefill CP on CUDA, use `interleave` as shown below.
</Warning>

Prefill context parallelism can help with reduction of TTFT under long context. To enable prefill context parallelism for GLM 5.3, please append the following arguments:
```bash
--attn-cp-size 8 \
--enable-prefill-cp \
--cp-strategy interleave \
```
which splits the sequence equally across `--attn-cp-size` ranks during attention forward. The trade off for prefill CP is that it will introduce extra all-gather operation before indexer-topk and attention kernels, so it will increase latency for decode (in unified deployment) or short prefill.

You can combine interleave CP with attention DP. Each attention-DP group owns
`tp_size / attn_dp_size` CP ranks; for example, `--tp 8 --attn-dp-size 2`
uses CP4 within each DP group. Dense FFNs retain their configured TP width:
the default runs them over the full TP group, while `--moe-dense-tp-size 1`
runs them independently on local token shards.

When deploying with PD Disaggregation, a **prefill worker using the Mooncake transfer backend** can enable the [LayerSplit](https://z.ai/blog/scaling-pain) technique with
```bash
--enable-dsa-cache-layer-split \
--enable-prefill-cp \
--attn-cp-size 8 \
--cp-strategy interleave \
```
With LayerSplit, the kv cache on each rank can be sharded over the CP attention group, and prefetched when necessary. This can reduce kv cache memory by up to 75%, thus increasing the throughput on prefill side.
