---
title: GLM-5.3-Flash
description: "Deploy GLM-5.3-Flash with SGLang using recipes for H100, H200, B200, B300, GB200, GB300, MI300X, MI325X, MI355X, and TPU7x, with MTP and multimodal serving, plus Ascend A3 and 950PR/DT series NPU recipes."
tag: NEW
modalities: [text]
capabilities: [vlm, mllm, video-understanding, moe, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-modality?tag=mllm">MLLM</a><a href="/cookbook/browse/by-modality?tag=video-understanding">Video Understanding</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

## Deployment

<a id="install" />

<Accordion title="Install SGLang">

Use an SGLang build that includes GLM-5.3-Flash support (v0.5.20 or later).

```bash Command
docker pull lmsysorg/sglang:latest
```

For the listed NVIDIA hardware, the deployment panel can render a complete `docker run` command. See [Install SGLang with Docker](/docs/get-started/install#method-3-using-docker) for host setup.

For MI355X, follow the [AMD GPU installation guide](/docs/hardware-platforms/amd_gpu) and run the generated **Python** command on four GPUs. Select FP8 or [MXFP4](https://huggingface.co/OneNexus/GLM-5.3-Flash-MXFP4); SGLang downloads the model and tokenizer automatically.

For MI300X and MI325X, use the `lmsysorg/sglang:v0.5.22-rocm10-mi30x` image and the launch commands in [MI300X and MI325X deployment measured with SemiAnalysis InferenceX](#mi300x-and-mi325x-deployment-measured-with-semianalysis-inferencex). The deployment panel does not list these GPUs.

For TPU7x, install [sglang-torchtpu](https://github.com/sgl-project/sglang-torchtpu) from source (its `main` branch; the `v0.1.0-tpu` image predates the GLM-5.3-Flash MTP fixes) and run the generated **Python** command on one TPU7x host with 4 chips:

```bash Command
git clone https://github.com/sgl-project/sglang-torchtpu.git
cd sglang-torchtpu
cp python/pyproject_tpu.toml python/pyproject.toml
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e python/
pip install --no-deps -e .
```

</Accordion>

<Accordion title="Install and prepare Ascend NPUs">

Use a Linux host with the Ascend driver and a compatible CANN / TorchNPU environment. Follow the
[Ascend installation guide](/docs/hardware-platforms/ascend-npus/getting-started/installation) and the
[GLM-5.3-Flash deployment tutorial](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/glm_5_3_flash#installation) to start a container with the NPU devices, driver mounts, and checkpoint directory. Run the setup and the generated **Python** command inside that container.

<Tabs>
<Tab title="A3">

```bash Command
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B051
```

Run the following setup before copying the generated command (CANN 9.2.0). CPU tuning requires host privileges.

```bash Command
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY ASCEND_LAUNCH_BLOCKING
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/Ascend/cann-9.2.0/opp/vendors/customize/bin/set_env.bash
```

</Tab>
<Tab title="950PR/DT series">

Use a CANN 9.2.0 SGLang image with the custom operators and MemFabric runtime required by the tutorial; PD mode also requires DP-attention support.

```bash Command
NPU_IMAGE="swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B051"
docker pull "$NPU_IMAGE"
```

```bash Command
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY ASCEND_LAUNCH_BLOCKING
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash
source /usr/local/memfabric_hybrid/set_env.sh
```

</Tab>
</Tabs>

Replace the model path in the generated command with your mounted ModelSlim checkpoint directory. Include its configuration, tokenizer, quantization metadata, and MTP weights.

Use [W8A8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) for A3 and [W8A8_MXFP8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) for 950PR/DT series.

Replace network placeholders such as `<network-interface>`, `<prefill-head-ip>`, and `<decode-head-ip>` in the generated NPU command with your cluster settings.

</Accordion>

The cookbook opens on **B300**. Choose your hardware, then choose the operating point that matches your workload:

- **Low Latency** starts with MTP 5/1/6 speculative decoding and tensor parallelism to shorten interactive responses.
- **High Throughput** starts with speculative decoding off, which avoids draft-and-verify overhead under sustained batches.

Every listed GPU platform exposes both strategies; TPU7x has a Low Latency recipe only. A **Verified** badge means that exact hardware and command were tested. **Final Verification In Progress** means the recipe runs and is queued for measurement on the final weights. **Not Verified** means the command is a supported starting point that still needs workload validation. A choice is disabled only when the underlying runtime combination is known to be unsupported.

The recommended selection is only a starting point. The same panel also lets you override the KV/DSA pairing, multimodal feature transport, Breakable Cuda Graph, and HiCache tiers. The MI355X commands are marked **Not Verified** because the selector defaults to HiCache off, whereas the measured AgentX configuration adds the host tier described in [Extend the cache hierarchy](#extend-the-cache-hierarchy). Do not treat the CUDA benchmark rows as MI355X measurements.

**Breakable Cuda Graph** defaults to **Off**. On NVIDIA, select **On** to add `--cuda-graph-backend-prefill breakable` to the generated command. This requires a build that includes [PR #38522](https://github.com/sgl-project/sglang/pull/38522); the option is disabled on MI355X.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config } from "/src/snippets/configs/zai-org/glm-5.3-flash.jsx";
import { benchmarks } from "/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx";

<Deployment config={config} benchmarks={benchmarks} agenticLink="agentic-long-context-deployment" />

<Note>
GLM-5.3-Flash defaults to `--mamba-full-memory-ratio 0.25` with `--mamba-radix-cache-strategy extra_buffer_lazy`: a small KDA state pool and a large KV pool, so multi-turn agent sessions stay resident between turns. High Throughput commands on GPUs where that small state pool would cap running requests below the benchmarked concurrency (GB300 FP8, GB200, H200, H100) pin `--mamba-full-memory-ratio 0.9`, because many short concurrent requests need more KDA states than KV. Neither is a workload-tuned split: too low starves the KDA state pool and clamps `max_running_requests`, too high shrinks the KV pool. Use the repo-local [`compute-mamba-ratio`](https://github.com/sgl-project/sglang/blob/main/.claude/skills/compute-mamba-ratio/SKILL.md) skill to compute the balanced ratio — or the `--max-mamba-cache-size` pin to use instead — from your average request length and the two pool sizes printed in one boot log. See [Size both memory pools](#size-both-memory-pools) for what each pool caps.
</Note>

## Playground

Use the Playground for lower-level tuning such as attention parallelism, MoE communication, PD disaggregation, speculative decoding, and reasoning or tool parsers. It inherits every selection from the deployment panel and shows only the command-line diff. The MoE backend defaults to `flashinfer_trtllm` on B300, B200, GB300 and GB200, to DeepGemm on Hopper, and to AITER on MI355X.

import { Playground } from "/src/snippets/_playground.jsx";

<Playground config={config} />

## Agentic Long-Context Deployment

Agentic workloads, such as coding agents and other multi-turn, tool-using assistants, send long prompts whose prefixes grow and repeat from turn to turn. Serving them well depends on reusing the KV cache across turns, offloading it beyond GPU memory, and keeping each session on the workers that already hold its prefix. This section gives complete launch commands for such deployments, each benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) and linked to the run that measured it. Pick a hardware platform, checkpoint, deployment shape, concurrency, KV cache offloading mechanism and router to get every process of the deployment as a raw command, one tab per process in launch order.

- **Router.** Each configuration was submitted behind one front door: Dynamo (`dynamo.frontend` with `dynamo.sglang` workers) or SGLang (`sglang.launch_server`, behind a router when there are several workers or DP-attention ranks).
- **KV offload.** Choose among these KV cache offloading mechanisms: none (GPU KV only), HiCache (host DRAM), or a Mooncake store attached through the external linker. The Mooncake option needs an image whose SGLang build includes `--enable-unified-cache-external-linker`.
- **Container image.** Run the commands inside the image listed for each configuration. Several are SGLang nightly images, so flag names follow that image.

import { AgentX } from "/src/snippets/_agentx.jsx";
import { agentx } from "/src/snippets/agentx/zai-org/glm-5.3-flash.jsx";

<AgentX data={agentx} />

### MI300X and MI325X deployment measured with SemiAnalysis InferenceX

FP8 checkpoint with EAGLE MTP on four MI300X or MI325X GPUs (TP4·EP4), benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #5117](https://github.com/SemiAnalysisAI/InferenceX/pull/5117), [run 44072959411](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/44072959411)): GPU-resident KV at concurrency 1–16 on MI300X and 1–12 on MI325X, and HiCache at concurrency 24–40 on MI300X and 16–32 on MI325X. GSM8K strict-match accuracy is 0.9735 on MI300X and 0.9742 on MI325X (1,319 questions, HiCache at concurrency 40 and 32).

- **Container image.** `lmsysorg/sglang:v0.5.22-rocm10-mi30x` (`sha256:5658cd0d8de0c68de10d2e349296f55ceff98053182fa87b2a7e942e5e7f3c2a`, the image tested in InferenceX).
- **Block-FP8 GEMM.** `SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK=1` runs the block-FP8 linear layers on the AITER CK GEMM instead of the AITER Triton GEMM. In this image, four of the model's six linear shapes at TP4 have no gfx942 Triton config and run the default tile. Compared with the same commands without the variable ([InferenceX #4721](https://github.com/SemiAnalysisAI/InferenceX/pull/4721) and [#4722](https://github.com/SemiAnalysisAI/InferenceX/pull/4722)), it raised throughput per GPU by 5–17% and lowered median TPOT by 11–23% at every measured point. Images built from `main` after [#43815](https://github.com/sgl-project/sglang/pull/43815) use the CK GEMM on gfx942 by default.
- **gfx942 kernels.** `SGLANG_OPT_FUSE_MHC_POST_PRE=0` keeps the unfused mHC path, because gfx942 HIP cannot compile the fused TileLang lane-index operation. `SGLANG_DSA_FUSE_TOPK=0` and `SGLANG_OPT_USE_TOPK_V2=0` select the portable top-k path instead of the CUDA-header JIT kernels; `--dsa-topk-backend torch` requires `SGLANG_DSA_FUSE_TOPK=0`.
- **All-reduce.** `ROCM_QUICK_REDUCE_QUANTIZATION=NONE` overrides the image's `ROCM_QUICK_REDUCE_QUANTIZATION=INT8` default.
- **Batch limits.** Set `--max-running-requests` and `--cuda-graph-max-bs-decode` to twice the concurrency. The commands below use concurrency 8.
- **HiCache.** At the higher concurrencies, add `--enable-hierarchical-cache`. On MI300X, the host tier keeps its default size of twice the device KV pool, about 118–131 GiB per rank. On MI325X, also add `--hicache-host-memory-fraction 0.60 --hicache-io-backend direct --hicache-mem-layout page_first_direct`, and leave `--hicache-size` and `--hicache-ratio` unset so that the host pools of all ranks stay within 60% of the available host memory.
- **Differences between the GPUs.** The MI300X command uses an FP8 E4M3 KV cache, `--prefill-decode-interval 0`, `--min-free-slots-delay 1`, and `SGLANG_OPT_FUSED_KDA_VERIFY=1`. The MI325X command uses a BF16 KV cache and the default scheduling settings.

<Tabs>
<Tab title="MI300X">

```bash MI300X TP4·EP4 (concurrency 8)
SGLANG_USE_AITER=1 \
SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK=1 \
AITER_ONLINE_TUNE=0 \
ROCM_QUICK_REDUCE_QUANTIZATION=NONE \
SGLANG_OPT_FUSE_MHC_POST_PRE=0 \
SGLANG_OPT_FUSED_KDA_VERIFY=1 \
SGLANG_DSA_FUSE_TOPK=0 \
SGLANG_OPT_USE_TOPK_V2=0 \
SGLANG_TIMEOUT_KEEP_ALIVE=900 \
python -m sglang.launch_server \
  --model-path zai-org/GLM-5.3-Flash \
  --trust-remote-code \
  --tp-size 4 \
  --ep-size 4 \
  --quantization fp8 \
  --context-length 1048576 \
  --page-size 256 \
  --mem-fraction-static 0.82 \
  --chunked-prefill-size 8192 \
  --max-prefill-tokens 8192 \
  --prefill-decode-interval 0 \
  --min-free-slots-delay 1 \
  --attention-backend dsa \
  --dsa-prefill-backend tilelang \
  --dsa-decode-backend tilelang \
  --dsa-topk-backend torch \
  --linear-attn-backend triton \
  --linear-attn-verify-backend triton \
  --kv-cache-dtype fp8_e4m3 \
  --moe-runner-backend aiter \
  --cuda-graph-backend-prefill disabled \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --speculative-attention-mode prefill \
  --speculative-moe-a2a-backend none \
  --max-running-requests 16 \
  --cuda-graph-max-bs-decode 16 \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --watchdog-timeout 1800 \
  --dist-timeout 600 \
  --host 0.0.0.0 \
  --port 30000
```

</Tab>
<Tab title="MI325X">

```bash MI325X TP4·EP4 (concurrency 8)
SGLANG_USE_AITER=1 \
SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK=1 \
AITER_ONLINE_TUNE=0 \
ROCM_QUICK_REDUCE_QUANTIZATION=NONE \
SGLANG_OPT_FUSE_MHC_POST_PRE=0 \
SGLANG_DSA_FUSE_TOPK=0 \
SGLANG_OPT_USE_TOPK_V2=0 \
SGLANG_TIMEOUT_KEEP_ALIVE=900 \
python -m sglang.launch_server \
  --model-path zai-org/GLM-5.3-Flash \
  --trust-remote-code \
  --tp-size 4 \
  --ep-size 4 \
  --quantization fp8 \
  --context-length 1048576 \
  --page-size 256 \
  --mem-fraction-static 0.82 \
  --chunked-prefill-size 8192 \
  --max-prefill-tokens 8192 \
  --attention-backend dsa \
  --dsa-prefill-backend tilelang \
  --dsa-decode-backend tilelang \
  --dsa-topk-backend torch \
  --linear-attn-backend triton \
  --linear-attn-verify-backend triton \
  --kv-cache-dtype bfloat16 \
  --moe-runner-backend aiter \
  --cuda-graph-backend-prefill disabled \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --speculative-attention-mode prefill \
  --speculative-moe-a2a-backend none \
  --max-running-requests 16 \
  --cuda-graph-max-bs-decode 16 \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --watchdog-timeout 1800 \
  --dist-timeout 600 \
  --host 0.0.0.0 \
  --port 30000
```

</Tab>
</Tabs>

## 1. Model introduction

GLM-5.3-Flash is a natively multimodal Mixture-of-Experts model built around a hybrid attention architecture — 320B total parameters with 18B active. Its 45 text layers combine MLA attention, DSA sparse attention, and KDA linear attention, and a 24-layer vision encoder handles image and video input. The checkpoint uses 288 routed experts with 8 active experts per token and includes a native MTP draft layer for speculative decoding. See the [GLM-5.3-Flash blog](https://z.ai/blog/glm-5.3-flash) and the [GLM-5 technical report](https://arxiv.org/abs/2602.15763) for training details.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "28%"}} />
    <col style={{width: "72%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Attribute</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>Architecture</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>MoE with hybrid attention (MLA, DSA, KDA), mHC, and MTP — 320B total / 18B active parameters</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Precision</td>
      <td style={{padding: "9px 12px"}}>FP8 weights (<a href="https://huggingface.co/zai-org/GLM-5.3-Flash"><code>zai-org/GLM-5.3-Flash</code></a>); MXFP4 on MI355X (<a href="https://huggingface.co/OneNexus/GLM-5.3-Flash-MXFP4"><code>OneNexus/GLM-5.3-Flash-MXFP4</code></a>); NVFP4 on Blackwell from <a href="https://huggingface.co/RadixArk/GLM-5.3-Flash-NVFP4"><code>RadixArk/GLM-5.3-Flash-NVFP4</code></a> and <a href="https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4"><code>nvidia/GLM-5.3-Flash-NVFP4</code></a>; FP8 KV cache by default on Blackwell and MI355X, BF16 KV cache on H100 and H200</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>Context</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>1M tokens</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Inputs</td>
      <td style={{padding: "9px 12px"}}>Text, image, and video</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>Generation defaults</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><code>temperature=1.0</code>, <code>top_p=0.95</code>, thinking enabled</td>
    </tr>
  </tbody>
</table>

The deployment recipes inherit the checkpoint's 1,048,576-token context limit and generation configuration. Override sampling only when your application has its own evaluated settings.

## 2. Configuration tips

### Choose a strategy

Start with **Low Latency** for chat and agent workloads. It drafts from the checkpoint's MTP head at a fixed depth (5 steps, top-k 1, 6 draft tokens) with natural acceptance. Measure **High Throughput** for heavily batched traffic where disabling speculative decoding can be more efficient. SGLang serves MTP through `--speculative-algorithm EAGLE` (upstream folds the older NEXTN spelling into EAGLE), so generated commands use that flag value.

Strategy labels describe the workload goal, not a hardware restriction. Both strategies stay available when you switch hardware; only the verification badge changes. On MI355X, the measured AgentX frontier used Low Latency (EAGLE 5/1/6); High Throughput is an unmeasured speculation-off starting point.

### Change the speculative algorithm

The **Speculative** card in the Playground changes the algorithm without leaving the selected strategy:

- **EAGLE / MTP 5-1-6** is exactly what Low Latency serves, so a Low Latency base starts on this chip. Pick it from a High Throughput base to keep that recipe's other settings and add the MTP head.
- **Off (greedy)** strips the whole `--speculative-*` family, which is what High Throughput already starts from.
- **DFlash2** swaps the in-checkpoint MTP head for the trained block-diffusion draft in [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2). The draft proposes a whole block per step and the target verifies it in one forward pass, so output quality stays the target's. Its block size comes from the draft checkpoint, and the draft runs on `fa4` rather than the target's DSA backends. The hidden-state capture it needs ([PR #36708](https://github.com/sgl-project/sglang/pull/36708)) shipped with the GLM-5.3-Flash support in v0.5.20, so the image pinned above is enough. The draft repository is access-gated: request access on its model page, then download it alongside the target before serving. This combination is not yet measured on the cookbook hardware, so treat it as a starting point.

Neither algorithm runs with DP-Attention; the card disables the affected chips and names the reason. DFlash2's FA4 draft path is also disabled on MI355X.

### Serve on TPU7x

The TPU7x recipe serves the language model with DeepSeek Sparse Attention on the Pallas sparse MLA kernels and MTP 3/1/4 on the experimental chain speculative worker (`SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER=1`). On TPU7x, 3/1/4 decodes faster than 5/1/6 at the same accept length, because each extra draft row widens the target verify. It is sized for one request with 8K input and 1K output: `--context-length 10240`, `--max-running-requests 1`, and a 20,480-token KV pool. Raise `--context-length`, `--max-total-tokens`, `--max-running-requests` and `--max-mamba-cache-size` together for longer or concurrent requests; those settings are outside the verified command. The first start compiles every decode and prefill shape listed in `--tpu-compile-bs` and `--tpu-compile-tokens`, so it takes longer than later starts that reuse the compilation cache.

### Size both memory pools

GLM-5.3-Flash maintains a paged KV pool for attention and a separate KDA state pool. The KDA state pool can limit concurrency before the KV pool is full. If startup reduces `max_running_requests` because of KDA state capacity, increase `--mamba-full-memory-ratio` or set `--max-mamba-cache-size` for the expected concurrency, then tune `--max-running-requests` to the workload.

Keep the prefix cache enabled for every strategy.

Keep the checkpoint's KDA lower-bound setting unchanged. In particular, do not override `linear_lower_bound` through `--json-model-override-args`.

### Tune B300 TP4 for long-context agent traffic

For long-context agent workloads with prefix reuse, tune the prefill interval together with the KV/KDA memory split. On **four NVIDIA B300 GPUs with TP4 and FP8 weights**, the configuration below increased AgentX S19 total throughput by **26.3%** and output throughput by **35.6%** at client concurrency 64.

| Parameter | Baseline | Tuned |
| --- | --- | --- |
| `--prefill-decode-interval` | `0` | `1` |
| `--chunked-prefill-size` | `16384` | `16384` |
| `--cuda-graph-max-bs-prefill` | `8192` | `8192` |
| `--mamba-max-states-per-path` | `-1` (unlimited) | `2` |
| `--mamba-full-memory-ratio` | `0.9` | `0.5` |

Reducing the memory ratio shifts capacity from KDA states to KV tokens. KV capacity increased from 13.92M to 17.62M tokens, while KDA checkpoint capacity decreased from 1,626 to 1,144 states. At C64, the input cache-hit rate rose from 87.00% to 92.12%.

<Accordion title="Benchmark server command">

Measured on Linux with SGLang revision `3fa242f27c5e6caca28ccd2538f2043eec654740`, FlashInfer 0.7.2, and PyTorch 2.14.1+cu130. Set `MODEL_PATH` to the public model identifier or your local FP8 checkpoint.

The benchmark pins speculative acceptance to 3.5 with the three `SGLANG_SIMULATE_ACC_*` variables below. Omit these variables for normal serving and accuracy evaluation.

```bash
MODEL_PATH="zai-org/GLM-5.3-Flash"
CUDA_VISIBLE_DEVICES=0,1,2,3 \
SGLANG_SIMULATE_ACC_LEN=3.5 \
SGLANG_SIMULATE_ACC_METHOD=match-expected \
SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token \
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name zai-org/GLM-5.3-Flash \
  --tp-size 4 \
  --dsa-prefill-backend trtllm \
  --dsa-decode-backend trtllm \
  --kv-cache-dtype fp8_e4m3 \
  --moe-runner-backend flashinfer_trtllm \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --enable-linear-replayssm-spec \
  --max-running-requests 32 \
  --cuda-graph-max-bs-decode 32 \
  --cuda-graph-backend-prefill breakable \
  --cuda-graph-max-bs-prefill 8192 \
  --mem-fraction-static 0.9 \
  --prefill-decode-interval 1 \
  --chunked-prefill-size 16384 \
  --mamba-max-states-per-path 2 \
  --mamba-full-memory-ratio 0.5 \
  --random-seed 316023864 \
  --weight-loader-prefetch-checkpoints \
  --weight-loader-prefetch-num-threads 16 \
  --watchdog-timeout 3600 \
  --enable-metrics --enable-cache-report \
  --host 127.0.0.1 --port 30000
```

For the baseline, change the interval to `0`, the path-state cap to `-1`, and the memory ratio to `0.9`. Both configurations use 16,384-token prefill chunks and explicitly pin the prefill graph capacity to 8,192 tokens to match the measured configuration rather than rely on version-dependent defaults.

</Accordion>

The same configuration was also measured at C4. Total throughput increased by 2.9% and output throughput by 1.1%; median TTFT increased from 125.6 to 136.2 ms. C4 and C64 are client concurrency levels; the server's `max_running_requests` remains 32.

| Client concurrency | Configuration | Total tokens/s | Output tokens/s | TTFT p50 (ms) | TPOT p99 (ms) |
| --- | --- | --- | --- | --- | --- |
| 4 | Baseline | 29,078.6 | 190.8 | 125.6 | 4.68 |
| 4 | Tuned | 29,929.3 | 192.8 | 136.2 | 4.37 |
| 64 | Baseline | 179,693.8 | 1,210.9 | 1,744.2 | 163.25 |
| 64 | Tuned | 227,018.8 | 1,642.5 | 642.4 | 65.77 |

Total throughput includes cached input tokens. TPOT p99 is the 99th percentile of per-request average time per output token.

Tune the cap and memory ratio together: with interval `1` and ratio `0.9`, adding `cap=2` reduced C64 total throughput from 184,053.1 to 166,257.3 tokens/s. A follow-up at ratio `0.5` with an unlimited path-state cap measured 190,658.5 total tokens/s and 1,292.1 output tokens/s, compared with 227,018.8 and 1,642.5 with `cap=2`.

<Accordion title="Measurement details">

Each C4/C64 point is one 900-second AgentX send window after graph/kernel warmup, snapshot primers, and one additional warmup request per client lane. Each point used a fresh server, client seed 42, and corpus revision `23f152f6f0f9399a85901b89a6458def0ef16729`. Native full-run metrics include a final drain of up to 30 seconds.

The C64 baseline completed 1,344 requests and cancelled 5 at the measurement boundary; the tuned configuration completed 1,644 with no cancellations. Both passed the native submission checks with no request errors. The sweep covers C4 and C64 with simulated acceptance; repeated runs and natural-acceptance performance are separate follow-ups.

</Accordion>

### Keep the KV and DSA backends paired

On Blackwell, the recipes default to an FP8 KV cache with TRT-LLM DSA: on GB300 this pairing measured 2.9–5.7% higher throughput and about 1.8x the KV token capacity at identical pool bytes, with GSM8K accuracy within noise of BF16. BF16 KV with TileLang DSA remains selectable in the deployment panel and is the default on H100 and H200, where FP8 KV with TRT-LLM DSA is disabled. MI355X instead uses FP8 KV with TileLang DSA in the recorded ROCm recipe. Switch the dtype and both DSA backends together. On CUDA, TileLang FP8 KV uses raw rows rather than the scaled layout of `flashmla_kv`: use TileLang for both backends, or the Hopper Q8 prefill pairing below. TRT-LLM DSA is not the MI355X backend.

On Hopper, BF16 KV can also run the sparse prefill in FP8 with `--dsa-prefill-backend flashmla_sparse_q8` (decode stays on `tilelang` and the cache stays BF16): on H200 this pairing measured 5.8–12.1% higher throughput on prefill-only requests, with GSM8K accuracy within noise of BF16 + TileLang. It is SM90-only and requires a build that includes [PR #41790](https://github.com/sgl-project/sglang/pull/41790).

With the raw FP8 KV support in [PR #42957](https://github.com/sgl-project/sglang/pull/42957) and [PR #44217](https://github.com/sgl-project/sglang/pull/44217), you can also pair Q8 prefill with `--kv-cache-dtype fp8_e4m3` and TileLang decode on CUDA H100/H200 (SM90). This path requires NoPE MLA (`qk_rope_head_dim=0`, `kv_lora_rank=512`) and gathers only the requested prefix rows from the raw FP8 pool. It does not use the scaled/packed FP8 layout. HiSparse and `--dcp-size > 1` are not supported with this pairing. The BF16 benchmark results above do not measure this FP8 KV configuration.

```bash
sglang serve --model-path zai-org/GLM-5.3-Flash \
  --tp-size 4 --ep-size 4 \
  --kv-cache-dtype fp8_e4m3 \
  --dsa-prefill-backend flashmla_sparse_q8 \
  --dsa-decode-backend tilelang
```

### Extend the cache hierarchy

Keep **HiCache** off when GPU memory is sufficient. Select **L1 + L2** to spill reusable cache entries into host memory. Select **+ L3** only after configuring Mooncake on every serving node; the generated command exposes the required configuration path. These options remain selectable but are marked **Not Verified** until the resulting command is validated on the chosen hardware.

For agentic MXFP4 serving on MI355X, select **Low Latency** with **L1 + L2**. The host tier uses `--hicache-size 180` (about 190 GB of host memory per rank once the KDA state and DSA indexer pools are included, 750 GB per node) and requires a build that includes [PR #42178](https://github.com/sgl-project/sglang/pull/42178). With less free host memory, keep HiCache off; the server does not start when the host tier does not fit.

### Multimodal memory

All strategies enable multimodal serving. Image and video input use `Glm5NextProcessor`, which the pinned Transformers release ships (the MI355X checks predate that release and used commit `e4052f55`). On MI355X, text, image, and an image-bearing follow-up were qualified with that build; video was not evaluated. The processor samples video at 2 FPS and caps video input at 240,000 visual tokens. Install `torchcodec` in the serving environment before sending video requests. For very long videos on 4x GB300, use encoder disaggregation to isolate the vision encoder's memory spikes from language decoding.

The default multimodal feature transport is automatic, and on a single CUDA node auto resolves to CPU transport. The MI355X selection explicitly emits CPU transport, matching its image-serving check. CUDA IPC is opt-in: select **CUDA IPC** or pass `--mm-feature-transport cuda_ipc` when lower transfer latency matters more than the GPU memory the IPC pool reserves (1 GiB on the base GPU by default, set by `SGLANG_MM_FEATURE_CACHE_MB`). On 2x H200 (TP2/EP2, no MTP, no tool-call parser) with a pruned checkpoint that keeps half of the routed experts and the same vision tower, an agent replay with one 1920x1080 screenshot and about 19,000 prompt tokens per request at 4 concurrent sessions measured a 4.7% lower median TTFT with CUDA IPC (448.6 ms against 470.8 ms, mean of two runs each) and a 3.8% smaller KV cache. The p99 did not improve consistently, and the 8x H200 recipe was not measured. CUDA VMM transport applies only to multi-node GB200/GB300 systems on the MNNVL fabric, where auto selects it.

## 3. Advanced usage

### 3.1 Reasoning

Thinking is enabled by the checkpoint's generation configuration, and generated commands enable `--reasoning-parser auto` (which resolves to `glm45` for GLM-5.3-Flash) by default. The OpenAI-compatible API then places thinking in `message.reasoning_content` and the final answer in `message.content`. You can disable **Reasoning Parser** in the Playground when an integration needs the raw response format.

To disable thinking for a request, pass `chat_template_kwargs: {"thinking": false}` in the request body.

### 3.2 Tool calling

Generated commands enable `--tool-call-parser auto` (which resolves to `glm47` for GLM-5.3-Flash) by default, so structured calls are returned in `message.tool_calls`. You can disable **Tool Call Parser** in the Playground when tool calling is not needed. On follow-up turns, read both `reasoning_content` and `content` because a thinking model can use either field around tool execution.

### 3.3 Multimodal serving

The base recipes accept image and video content through the OpenAI-compatible chat API. Keep the processor defaults unless you have measured a different sampling or resize policy. Inputs above the video token budget are clamped to the processor's limit rather than rejected.

### 3.4 Encoder disaggregation

Encoder disaggregation separates vision preprocessing from language inference. The verified topology uses one 4x GB300 node shared by an encoder-only TP4 process on port 30001 and a language-only TP4 process on port 30000. Start the encoder first.

<Accordion title="Encoder server (GB300)">

```bash Command
sglang serve \
  --model-path zai-org/GLM-5.3-Flash \
  --tp-size 4 \
  --encoder-only \
  --host 0.0.0.0 \
  --port 30001
```

</Accordion>

{/* TODO: re-validate encoder disaggregation with this language-server command; the 238,080-visual-token run used the earlier TP4/EP4 deep_gemm command with adaptive MTP. */}
<Accordion title="Language server (GB300)">

```bash Command
sglang serve \
  --model-path zai-org/GLM-5.3-Flash \
  --tp-size 4 \
  --attention-backend dsa \
  --dsa-prefill-backend tilelang \
  --dsa-decode-backend tilelang \
  --linear-attn-backend triton \
  --kv-cache-dtype bfloat16 \
  --quantization fp8 \
  --moe-runner-backend flashinfer_trtllm \
  --max-running-requests 64 \
  --chunked-prefill-size 8192 \
  --max-prefill-tokens 8192 \
  --disable-prefill-cuda-graph \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --language-only \
  --encoder-urls http://localhost:30001 \
  --mem-fraction-static 0.78 \
  --host 0.0.0.0 \
  --port 30000
```

</Accordion>

This topology served image requests and videos up to 238,080 visual tokens. In a concurrent long-video workload, the largest observed decode gap fell from 5.53 seconds in unified serving to 1.79 seconds with encoder disaggregation. Keep `--mem-fraction-static 0.78` on the language process so the encoder retains room for vision workspaces.

Install `torchcodec` for video and see the [encoder disaggregation guide](/docs/advanced_features/epd_disaggregation) for the generic architecture and operational model.

### 3.5 Prefill Context Parallelism

Use prefill context parallelism (CP) to distribute DSA prefill computation for long prompts, including multimodal inputs. This hybrid model uses **interleave CP for DSA layers** and **head-wise tensor parallelism for KDA layers**, sharing the same communication group. Layer boundaries all-gather the context shards before KDA and reduce-scatter its output back onto those shards. The mHC residual streams and their coefficients stay local, with each output's reduction completed before the residual update.

In the Playground's **Attention** card, select **TP=8** and **CP=8** on B300 or B200 to add `--attn-cp-size 8 --enable-prefill-cp --cp-strategy interleave`. For CP4, set TP=4 and CP=4. With CP enabled, the **MoE** card restricts EP to **1** or the CP size; an incompatible EP selection falls back to 1. Choosing EP=CP also adds `--moe-dense-tp-size` with the CP size. Prefill CP and PD disaggregation cannot be enabled together for this model.

<Accordion title="Example of launching with Prefill CP on Blackwell GPU">

```bash Command
sglang serve \
  --model-path zai-org/GLM-5.3-Flash \
  --tp-size 4 \
  --attn-cp-size 4 \
  --enable-prefill-cp \
  --cp-strategy interleave \
  --moe-dense-tp-size 4 \
  --ep-size 1 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --dsa-prefill-backend trtllm \
  --dsa-decode-backend trtllm \
  --kv-cache-dtype fp8_e4m3 \
  --moe-runner-backend flashinfer_trtllm \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --host 0.0.0.0 \
  --port 30000
```

</Accordion>

### 3.6 PD disaggregation (preview)

PD splits prefill and decode into separate server groups behind a router. For this hybrid model, the transfer moves both the paged DSA KV and the KDA recurrent state.

The Playground's **PD Disagg** card defaults to **Off**, with **Mooncake** as its only transfer backend. Select **Prefill** or **Decode** to add `--disaggregation-mode prefill` or `--disaggregation-mode decode`, respectively, together with `--disaggregation-transfer-backend mooncake`. Selecting either role disables prefill CP. The generated prefill and decode commands use ports 30000 and 30100, respectively.

<Warning>
PD serving is mechanically validated with dummy weights only — startup, bootstrap, state transfer, and request flow all work on 4x GB300. It has not been load- or accuracy-tested. Treat it as a preview until the real-weight gate completes.
</Warning>

<Accordion title="PD serving on 4x GB300 (single node)">

```bash Prefill (GPU 0-1)
sglang serve \
  --model-path zai-org/GLM-5.3-Flash \
  --tp-size 2 \
  --dsa-prefill-backend tilelang \
  --dsa-decode-backend tilelang \
  --kv-cache-dtype bfloat16 \
  --moe-runner-backend triton \
  --disaggregation-mode prefill \
  --disaggregation-bootstrap-port 8998 \
  --disaggregation-transfer-backend nixl \
  --host 0.0.0.0 \
  --port 31000
```

```bash Decode (GPU 2-3)
sglang serve \
  --model-path zai-org/GLM-5.3-Flash \
  --tp-size 2 \
  --base-gpu-id 2 \
  --dsa-prefill-backend tilelang \
  --dsa-decode-backend tilelang \
  --kv-cache-dtype bfloat16 \
  --moe-runner-backend triton \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend nixl \
  --host 0.0.0.0 \
  --port 32000
```

```bash Router
sgl-router \
  --model-id zai-org/GLM-5.3-Flash \
  --no-tokenizer \
  --worker-urls http://127.0.0.1:31000 http://127.0.0.1:32000 \
  --host 0.0.0.0 \
  --port 30000
```

</Accordion>

Operational notes:

- Give each role a distinct `--nccl-port` when both share one node.
- Single-node NIXL needs `UCX_NET_DEVICES=lo` and `UCX_TLS=tcp,cuda_copy,cuda_ipc,self,sm` in both server environments.
- The validated arm used the triton MoE runner; the flashinfer_trtllm runner from the deployment recipes is untested under PD.

Known limitations:

- Speculative decoding does not start under PD at the current cut (draft-graph capture width assert on the prefill role; decode-side memory pressure at TP2). Run PD without speculative flags.
- Prefill and decode with different TP sizes transfer state through slice paths, but numeric correctness is unverified. Keep both roles at the same TP size.
