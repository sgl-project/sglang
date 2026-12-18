---
title: Qwen4-35B-A3B
description: "Deploy Qwen4-35B-A3B with SGLang — day-0 recipes for Qwen's next-generation hybrid GDN + QSA Mixture-of-Experts model on NVIDIA, AMD, PPU, and local devices."
modalities: [text]
capabilities: [vlm, mllm, vqa, video-understanding, moe, reasoning, tool-calling]
tag: NEW
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-modality?tag=mllm">MLLM</a><a href="/cookbook/browse/by-modality?tag=vqa">VQA</a><a href="/cookbook/browse/by-modality?tag=video-understanding">Video Understanding</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

## Deployment

<a id="install" />

<Accordion title="Install SGLang">

For all methods and hardware platforms, see the [official SGLang installation guide](../../../docs/get-started/install). The **Python** and **Docker** tabs match the toggle in the command panel; Zhenwu PPU runs the **Python** command inside the SAIL container. Ascend NPU uses the **Python** source flow in its own tab.

<Tabs>

<Tab title="Python (source)">

For the day-zero source build, check out the [Qwen4 support PR](https://github.com/sgl-project/sglang/pull/55182).

```bash Command
git clone https://github.com/sgl-project/sglang.git
cd sglang
git fetch origin refs/pull/55182/head
git checkout --detach FETCH_HEAD
pip install --upgrade pip
pip install -e "python"
```

Then run the **Python** output of the command panel below in that environment.

</Tab>

<Tab title="Docker">

```bash NVIDIA
docker pull lmsysorg/sglang:qwen4
```

```bash AMD (MI350X / MI355X)
docker pull lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4
```

For how to launch the image, see [Install → Method 3: Using Docker](../../../docs/get-started/install#method-3-using-docker). Substitute the inner `sglang serve ...` with what the command generator below produces.

</Tab>

<Tab title="PPU (M890 / 810E)">

Use the PPU image `egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun-tmp/sglang:sail-qwen4-35b-a3b-ppu2.2.1` with a prepared [SAIL environment](/docs/hardware-platforms/sail), and run the command panel's **Python** output inside the container.

</Tab>

<Tab title="Ascend NPU (A5 / A3)">

The steps below set up **A5**. The **A3** recipe is in progress and depends on changes that are not upstream yet; see the [tracking issue](https://github.com/sgl-project/sglang/issues/55298).

Apply [PR #55182](https://github.com/sgl-project/sglang/pull/55182) and [PR #54155](https://github.com/sgl-project/sglang/pull/54155) to one SGLang branch, and build [`sgl-kernel-npu` #1134](https://github.com/sgl-project/sgl-kernel-npu/pull/1134). The two PRs do not merge cleanly yet, so the merge below needs manual conflict resolution.

Prepare CANN, PyTorch/torch-npu, and Triton-Ascend per the [Ascend installation guide](/docs/hardware-platforms/ascend-npus/getting-started/installation). A5 validation: CANN 9.2.0, PyTorch 2.13, Triton-Ascend 3.6.0.

```bash Command
# 1. SGLang with PRs #55182 + #54155 on one local branch.
git clone https://github.com/sgl-project/sglang.git
cd sglang
git fetch origin refs/pull/55182/head:qwen4-day0 refs/pull/54155/head:qwen4-npu
git checkout qwen4-day0
git merge --no-edit qwen4-npu   # on conflicts: resolve, then git commit
mv python/pyproject_npu.toml python/pyproject.toml
pip install -e "python[all_npu]"
cd ..

# 2. sgl-kernel-npu from PR #1134: build and install the wheel.
git clone https://github.com/sgl-project/sgl-kernel-npu.git
cd sgl-kernel-npu
git fetch origin refs/pull/1134/head
git checkout --detach FETCH_HEAD
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh -a kernels Ascend950PR_9599
pip install output/sgl_kernel_npu*.whl
```

Set `SGLANG_PYTHON_DIR` to `sglang/python` and `KERNEL_PYTHON_DIR` to `sgl-kernel-npu/python/sgl_kernel_npu` in the command panel; the generated command puts both on `PYTHONPATH`.

</Tab>

</Tabs>

</Accordion>

Pick your hardware, checkpoint precision, and strategy to generate a single-node launch command. NVIDIA, AMD, and Zhenwu PPU recipes cover the BF16 and FP8 checkpoints (on PPU, FP8 is available on M890 only), and NVFP4 recipes cover data-center Blackwell, DGX Spark, and the RTX cards. **NVFP4 (NVIDIA)** selects NVIDIA's ModelOpt export `nvidia/Qwen4-35B-A3B-NVFP4` on the same NVFP4 recipes; see [Two NVFP4 checkpoints](#two-nvfp4-checkpoints). **Ascend NPU** is Python-only (no Day-0 image) and offers **MTP**. **Strategy** selects speculative decoding: **None**, **MTP** (the in-checkpoint multi-token-prediction head), or **DFlash2** (block-diffusion draft `RadixArk/Qwen4-35B-A3B-Dflash2`). With **NVFP4**, the [RTX PRO 6000 recipes](#nvfp4-on-rtx-pro-6000) keep all weights on the GPU, and the [desktop RTX 5090 recipes](#nvfp4-on-rtx-5090) keep all experts on the GPU while offloading only the PLE table to host RAM.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config }     from "/src/snippets/configs/Qwen/qwen4.jsx";

<Deployment config={config} />

For a system with 16 GB of VRAM and 64 GB of host RAM, see the [experimental paged experts recipe](#paged-experts-16gb).

## Playground

The Deploy panel shows the verification status of the selected recipe. Use the Playground to try additional SGLang features with that configuration.

import { Playground } from "/src/snippets/_playground.jsx";

<Playground config={config} />

## 1. Model Introduction

**Qwen4-35B-A3B** is a model from Qwen4, the next generation of the Qwen model family. It continues the hybrid architecture line previewed by [Qwen3.8-Flash-Next](/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next): Gated DeltaNet (GDN) linear attention interleaved with full attention using Qwen Sparse Attention (QSA), hyper-connections, n-gram embeddings, and in-checkpoint multi-token prediction (MTP) layers.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "26%"}} />
    <col style={{width: "24%"}} />
    <col style={{width: "50%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Variant</th>
      <th style={{textAlign: "right", padding: "10px 12px", fontWeight: 700}}>Total / active params</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Architecture</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/Qwen/Qwen4-35B-A3B">Qwen4-35B-A3B</a></strong></td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>35B / ~3B</td>
      <td style={{padding: "9px 12px"}}>MoE, 256 routed experts (top-8) plus a shared expert</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8">Qwen4-35B-A3B-FP8</a></strong></td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>35B / ~3B</td>
      <td style={{padding: "9px 12px"}}>FP8 checkpoint of Qwen4-35B-A3B</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4">RadixArk/Qwen4-35B-A3B-NVFP4</a></strong></td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>35B / ~3B</td>
      <td style={{padding: "9px 12px"}}>NVFP4 checkpoint of Qwen4-35B-A3B (NVFP4 routed experts + FP8 PLE)</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4">nvidia/Qwen4-35B-A3B-NVFP4</a></strong></td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>35B / ~3B</td>
      <td style={{padding: "9px 12px"}}>NVIDIA's ModelOpt NVFP4 export of Qwen4-35B-A3B (NVFP4 routed experts + FP8 PLE)</td>
    </tr>
  </tbody>
</table>

The approximate checkpoint weight sizes, including the PLE embedding table, are **106 GiB for BF16**, **56 GiB for FP8**, and **44 GiB for NVFP4** (either export). The amount that occupies VRAM depends on where you place the experts and PLE. Allow additional memory for the KV cache, runtime workspaces, and any separate draft model.

**Architecture details:** 40 layers with a 3:1 GDN / full-attention cadence, QSA on the full-attention layers (indexer budget 2048, compress ratio 4), hyper-connections (4 streams), head dimension 256, and MoE intermediate size 512.

**Context length:** up to 1,048,576 tokens natively. Set `--context-length` lower to cap it when your workload does not need the full window.

**License:** Apache 2.0.

**Supported platforms:** NVIDIA H200, B200, B300, and GB300; AMD MI350X and MI355X; Zhenwu PPU M890 and 810E; Huawei Ascend 950PR/DT (A5) and A3 Series (in progress); and the local devices DGX Spark, RTX PRO 6000, and RTX 5090.

**Recommended generation:** follow the sampling defaults in the checkpoint's `generation_config.json`; leave sampling unset in requests to inherit them.

**Resources:** HuggingFace — [BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B), [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), [NVFP4 (NVIDIA)](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4), [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

## 2. Configuration Tips

### 2.1 BF16 and FP8 on NVIDIA H200 / B200 / B300 / GB300 / RTX PRO 6000

- **QSA indexer.** `--qsa-indexer-dtype fp8_e4m3` stores the compressed QSA indexer cache in FP8 and scores blocks with FP8 GEMMs. It requires CUDA SM90, SM100, or SM12x; the main KV cache is unaffected.
- **GDN backends.** `--linear-attn-prefill-backend flashinfer` and `--linear-attn-decode-backend flashinfer` run the Gated DeltaNet layers on FlashInfer; `--mamba-ssm-dtype bfloat16` keeps the recurrent state in BF16.
- **Speculative decoding.** **MTP** uses the in-checkpoint MTP head through `--speculative-algorithm NEXTN` (3 steps / top-k 1 / 4 draft tokens); **DFlash2** uses `RadixArk/Qwen4-35B-A3B-Dflash2` (`block_size=8`, `--speculative-draft-kv-cache-dtype bf16`, `--speculative-use-block-verification`); **None** runs without speculative decoding.

### 2.2 NVIDIA DGX Spark (GB10)

- **Unified memory sizing.** DGX Spark shares a single 128 GB unified memory pool between GPU allocations and the offloaded n-gram PLE table.
  - **BF16** (~106 GiB total weights including the ~38 GiB PLE table) adds `--ple-offload-backend file` to map the sparse PLE table from local NVMe (with an 8 GiB resident-set cap) alongside `--mem-fraction-static 0.70`.
  - **FP8** (~56 GiB total weights including the ~19 GiB PLE table) keeps PLE in unified memory with `--mem-fraction-static 0.60` for **None** / **MTP** and `--mem-fraction-static 0.65` for **DFlash2** (leaving ~29 GiB free RAM headroom).
  - **NVFP4** (~44 GiB total weights including the ~19 GiB PLE table) passes `--no-ple-offload-embedding` to keep PLE directly in GPU memory alongside `--mem-fraction-static 0.65` across **None**, **MTP**, and **DFlash2** (~27–31 GiB free RAM headroom).
- **Same QSA / GDN / speculative stack.** All quantizations use `--qsa-indexer-dtype fp8_e4m3`, FlashInfer GDN prefill/decode with `--mamba-ssm-dtype bfloat16`, optional NEXTN `3/1/4` MTP, and (for FP8 and NVFP4) optional DFlash2 (`block_size=8`, `--speculative-draft-kv-cache-dtype bf16`, `--speculative-use-block-verification`).

### 2.3 AMD MI350X / MI355X

- **AITER stack.** The recipe sets `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_FLYDSL_FORCE=1`, `AITER_ONLINE_TUNE=0`, and `HSA_COREDUMP_PATTERN=/dev/null`, plus `--attention-backend aiter` and `--linear-attn-verify-backend aiter`, so both the full-attention and GDN verify paths run on AITER. `SGLANG_MAMBA_SSM_DTYPE=bfloat16` keeps the GDN recurrent state in BF16.
- **Tuned MoE / FlyDSL tables.** If you have a tuned AITER fused-MoE table and a precompiled FlyDSL cache for this checkpoint's BF16 MoE shape, point `AITER_CONFIG_FMOE` and `FLYDSL_RUNTIME_CACHE_DIR` at them. Without them, AITER falls back to its online defaults, which can pick slightly different MoE GEMM kernels.
- **Serving limits.** The recipe sets `--max-running-requests 32` with a matching CUDA-graph decode batch of 32, disables the radix cache, and caps the context at 262,144 tokens. Drop `--disable-radix-cache` if your workload reuses prefixes.
- **Working directory.** A working directory that contains an `aiter/` or `sglang/` checkout shadows the installed packages. Start the server from an empty directory such as `/tmp`.
- **Speculative decoding.** The recipe ships with the **MTP** strategy only, using the in-checkpoint MTP head through `--speculative-algorithm EAGLE` (3 steps / top-k 1 / 4 draft tokens).
- **Launching the image.** [Install → Method 3: Using Docker](../../../docs/get-started/install#method-3-using-docker) covers NVIDIA hosts (`--gpus all`). On AMD, copy the **Docker** output of the command generator above instead: it already adds `--device=/dev/kfd --device=/dev/dri --group-add video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined`, `--ipc=host`, and the `sglang serve` command.

### 2.4 Zhenwu PPU (M890 / 810E)

- **Container & SAIL environment.** Run inside `egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun-tmp/sglang:sail-qwen4-35b-a3b-ppu2.2.1` on a host with a prepared [SAIL environment](/docs/hardware-platforms/sail). Use single-device serving (`--tp-size 1`) for `Qwen/Qwen4-35B-A3B` (BF16) on either device or `Qwen/Qwen4-35B-A3B-FP8` (FP8) on M890.
- **Runtime environment & backends.** `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0` and `SGLANG_SAIL_PLA_CUDA=1` configure the SAIL runtime; `--attention-backend fa3` selects the attention backend and `--reasoning-parser auto` enables reasoning parsing.
- **Speculative decoding.** The recipe ships with the **MTP** strategy only, using the in-checkpoint MTP head through `--speculative-algorithm NEXTN` (3 steps / top-k 1 / 4 draft tokens).
- **FP8 validation.** The M890 recipe is verified. The 810E FP8 option is disabled pending verification.
- **Accuracy.** Verified on `Qwen/Qwen4-35B-A3B` (BF16) with GSM8K 5-shot at temperature 0: **96.51%** on both M890 and 810E.

<a id="nvfp4-on-rtx-pro-6000" />

### 2.5 NVFP4 and DFlash2 on RTX PRO 6000

On a 96 GB RTX PRO 6000 Blackwell, keep all NVFP4 experts and the FP8 PLE embedding table on the GPU (`--no-ple-offload-embedding`, `--mem-fraction-static 0.85`, `--chunked-prefill-size 8192`). All three NVFP4 strategies (**None**, **MTP**, and **DFlash2**) and **FP8 + DFlash2** use FlashInfer GDN (`--linear-attn-prefill-backend flashinfer`, `--linear-attn-decode-backend flashinfer`), `--qsa-indexer-dtype fp8_e4m3`, radix cache enabled, and full decode CUDA graphs; both DFlash2 cells enable `--speculative-use-block-verification`.

On SM12x, SGLang auto-selects **Marlin** for ModelOpt NVFP4 routed experts (NVFP4 weights, BF16 activations), which delivers the highest single-request and DFlash2 decode throughput (320.3 tok/s at `temp=0.6` `c=1`, 1,167.8 tok/s at `c=8`, and 1,757.2 tok/s at `c=32` on ShareGPT with NVFP4 + DFlash2). For long-prompt TTFT (-9 to 10% at 8K input) or high-concurrency NEXTN (`c=32`), you can pass `--moe-runner-backend flashinfer_cutlass` to run W4A4 NVFP4 activations as well as weights.

<a id="nvfp4-on-rtx-5090" />

### 2.6 NVFP4 on RTX 5090 (32 GB)

RTX 5090 (32 GB) serves the **NVFP4** checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`) across **None**, **MTP**, and **DFlash2** (BF16 and FP8 weights do not fit in 32 GB VRAM and are disabled). All routed experts stay on the GPU while only the FP8 PLE embedding table is offloaded to host RAM (`--ple-offload-embedding`, ~25 GiB host RAM required; allow extra host RAM for startup and the OS).

- **None** and **DFlash2** (with `--speculative-use-block-verification`) run with `--mem-fraction-static 0.90`, `--max-total-tokens 32768`, and radix cache enabled (`~27.9–29.6 GiB` VRAM).
- **MTP** with FlashInfer GDN + NEXTN `3/1/4` peaks at `~28.8 GiB` VRAM and sets `--mem-fraction-static 0.93 --disable-radix-cache --max-total-tokens 16384 --max-running-requests 4 --cuda-graph-max-bs-decode 4`.

### 2.7 NVFP4 throughput with 8K input and 1K output

Each row below uses the NVFP4 checkpoint on one GPU with Triton attention/GDN backends (`c=1`, NEXTN 3/1/4). After one full-length warmup, each configuration served the same ten synthetic prompts one at a time. The SGLang benchmark used `--dataset-name random-ids --tokenize-prompt --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1 --num-prompts 10 --max-concurrency 1 --seed 42`. Each timed request used 8,192 input tokens and generated 1,024 output tokens. On the PRO 6000, the measured command also ran its default 32-output-token warmup before timing.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "19%"}} />
    <col style={{width: "13%"}} />
    <col style={{width: "13.6%"}} />
    <col style={{width: "13.6%"}} />
    <col style={{width: "13.6%"}} />
    <col style={{width: "13.6%"}} />
    <col style={{width: "13.6%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 8px", fontWeight: 700, whiteSpace: "normal"}}>GPU</th>
      <th style={{textAlign: "left", padding: "10px 8px", fontWeight: 700, whiteSpace: "normal"}}>PLE placement</th>
      <th style={{textAlign: "right", padding: "10px 8px", fontWeight: 700, whiteSpace: "normal"}}>End-to-end output (tok/s)</th>
      <th style={{textAlign: "right", padding: "10px 8px", fontWeight: 700, whiteSpace: "normal"}}>Accept length (tokens/step)</th>
      <th style={{textAlign: "right", padding: "10px 8px", fontWeight: 700, whiteSpace: "normal"}}>Median decode (tok/s)</th>
      <th style={{textAlign: "right", padding: "10px 8px", fontWeight: 700, whiteSpace: "normal"}}>Median TTFT (s)</th>
      <th style={{textAlign: "right", padding: "10px 8px", fontWeight: 700, whiteSpace: "normal"}}>Peak VRAM (GiB)</th>
    </tr>
  </thead>
  <tbody>
    <tr style={{background: "rgba(255,255,255,0.02)"}}>
      <td style={{padding: "9px 8px"}}>RTX PRO 6000 (96 GB)</td>
      <td style={{padding: "9px 8px"}}>GPU</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>204.17</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>3.49</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>400.91</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>2.096</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>46.89</td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.05)"}}>
      <td style={{padding: "9px 8px"}}>RTX PRO 6000 (96 GB)</td>
      <td style={{padding: "9px 8px"}}>Host RAM</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>199.75</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>3.37</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>381.53</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>2.094</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>27.86</td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.02)"}}>
      <td style={{padding: "9px 8px"}}>Desktop RTX 5090 (32 GB)</td>
      <td style={{padding: "9px 8px"}}>Host RAM</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>248.74</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>3.30</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>—</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>1.381</td>
      <td style={{padding: "9px 8px", textAlign: "right"}}>27.72</td>
    </tr>
  </tbody>
</table>

End-to-end output throughput divides 10,240 generated tokens by total elapsed time, including prefill. Median decode speed measures generation after the first streamed token for each request. Accept length is the stock SGLang benchmark’s `Accept length` field, the average number of output tokens advanced per speculative verification step, including the target token. It uses the server’s cumulative reported counters, which can include warmup. The RTX 5090 benchmark also reported a median time per output token of **2.25 ms**. The synthetic prompts often produced repetitive output, which can affect speculative decoding speed.

<a id="paged-experts-16gb" />

### 2.8 Paged experts on a 16 GB GPU (Experimental)

In the **Local Devices** row of the [Deployment](#deployment) panel, select **16 GB GPU (Experimental)** to get the NVFP4 MTP command. The target is one NVIDIA GPU with 16 GB of VRAM and a system with 64 GB of host RAM. The FP8 QSA indexer in this command requires CUDA SM90, SM100, or SM120. The installation also needs Marlin for NVFP4 experts and FlashInfer for GDN prefill and decode. Validation on a physical 16 GB GPU is pending.

The command keeps 32 of 256 routed experts per layer on the GPU. The backing store for the experts has a 24 GiB host RAM budget. The PLE embedding, the rest of the server, and the OS also use host RAM. One request can use up to 16,384 tokens of KV cache. NEXTN `3/1/4` can route four verification positions to as many as 32 distinct experts per layer. With 32 GPU slots, those experts fit in a single pass, so the decode CUDA graph stays enabled.

**Measured on an RTX PRO 6000.** On December 8, 2026, this command ran on one 96 GB RTX PRO 6000 with `RadixArk/Qwen4-35B-A3B-NVFP4` and the `lmsysorg/sglang:qwen4` image. The run used the 16 GB command on a 96 GB GPU, so it does not validate the recipe on a physical 16 GB GPU. Requests ran one at a time with thinking disabled and the non-thinking sampling parameters from section 3.3. Each of two passes sent 12 prompts with 45–83 input tokens and up to 512 output tokens. Decode speed counts the tokens after the first streamed chunk.

- **32 resident experts with the decode CUDA graph enabled** (this command): **98–99 tok/s median decode** (99.5 and 98.2 tok/s in the two passes). Of the 24 requests, 23 ran at 85–107 tok/s and one reached 121 tok/s. After the first pass, `nvidia-smi` reported **12,549 MiB (12.25 GiB)** of GPU memory and `docker stats` reported **60.87 GiB** of container memory. The host had 499 GiB of RAM and the container had no memory limit, so this run does not show that the server fits in 64 GB of host RAM.
- **30 resident experts with `--cuda-graph-backend-decode disabled`** (the earlier version of this command): 12.9–20.4 tok/s across 19 requests from the same prompts. GPU memory peaked at 12,363 MiB (12.07 GiB).

**Preliminary performance.** On one 96 GB RTX PRO 6000, an earlier NVFP4 checkpoint with 30 resident experts reached **101.62 tok/s median decode** after the first output chunk. Three warmed requests each used 17–18 input tokens and generated 160 tokens. GPU memory peaked at **11.86 GiB** during those requests, and the server process tree used **43.53 GiB of host RAM** after warmup (proportional set size). This run used one NEXTN step (`1/1/2`), a BF16 QSA indexer, and Triton GDN.

<a id="two-nvfp4-checkpoints" />

### 2.9 Two NVFP4 checkpoints

`RadixArk/Qwen4-35B-A3B-NVFP4` and `nvidia/Qwen4-35B-A3B-NVFP4` are both ModelOpt `MIXED_PRECISION` exports with the same layout: the routed experts are NVFP4 (W4A4, group size 16), the n-gram PLE table is FP8 E4M3, and everything else, including the MTP head and the vision tower, stays BF16. Neither export quantizes the KV cache. SGLang resolves both to `modelopt_mixed`, so do not pass `--quantization`. The two exports carry the same tensors and differ only in their calibrated scales, so the **NVFP4 (NVIDIA)** option uses the same flags as **NVFP4** on every platform.

## 3. Advanced Usage

<Note>
The `model` argument in the examples below is the BF16 repo id. Each precision is a **separate repo**, so `model` has to be the checkpoint the server was actually launched with (for example `Qwen/Qwen4-35B-A3B-FP8`). The Deploy panel's cURL snippet always shows the right id for the cell you have selected.
</Note>

### 3.1 Reasoning

Qwen4-35B-A3B **thinks by default** (`reasoning_effort=high`, `preserve_thinking` on). Launch with `--trust-remote-code` and `--reasoning-parser auto` (toggle **Reasoning Parser** in the **Parsers** card of the [Playground above](#playground)) to separate thinking into `reasoning_content`; explicit `--reasoning-parser qwen4` resolves to the same dedicated Qwen4 parser.

**Why `qwen4` and not `qwen3` / `qwen3-thinking`.** Qwen4-35B-A3B needs its own parser:

- `</think>` is a special token in Qwen4's tokenizer. The `qwen4` parser keeps special tokens in the decoded output (`skip_special_tokens=False` is applied for you), so the end of the thinking block is never stripped before parsing.
- The generation prompt already opens the thinking block, so the output never opens one itself. The model may also judge a task simple enough to skip thinking and emit `</think>` right away; the answer then lands in `content` and `reasoning_content` is empty.
- Only `</think>` ends the thinking. A literal `<tool_call>` or `<think>` written inside the reasoning stays reasoning text instead of closing it early.

**Reasoning effort.** Set the depth per request with the top-level `reasoning_effort` field, or with `"chat_template_kwargs": {"reasoning_effort": ...}`. Qwen4-35B-A3B defines four levels, and the OpenAI-compatible tiers are mapped onto them:

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "22%"}} />
    <col style={{width: "50%"}} />
    <col style={{width: "28%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Qwen4 level</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Meaning</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Also accepted as</th>
    </tr>
  </thead>
  <tbody>
    <tr style={{background: "rgba(255,255,255,0.02)"}}>
      <td style={{padding: "9px 12px"}}><code>xhigh</code></td>
      <td style={{padding: "9px 12px"}}>Complex tasks where quality matters most</td>
      <td style={{padding: "9px 12px"}}><code>max</code>, <code>ultra</code></td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.05)"}}>
      <td style={{padding: "9px 12px"}}><code>high</code></td>
      <td style={{padding: "9px 12px"}}>Common tasks (default)</td>
      <td style={{padding: "9px 12px"}}><code>medium</code></td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.02)"}}>
      <td style={{padding: "9px 12px"}}><code>low</code></td>
      <td style={{padding: "9px 12px"}}>Fast responses with minimal thinking</td>
      <td style={{padding: "9px 12px"}}><code>minimal</code></td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.05)"}}>
      <td style={{padding: "9px 12px"}}><code>off</code></td>
      <td style={{padding: "9px 12px"}}>Thinking disabled</td>
      <td style={{padding: "9px 12px"}}><code>none</code></td>
    </tr>
  </tbody>
</table>

**Disabling thinking.** Any of these turns thinking off for a request: `reasoning_effort="off"`, `"chat_template_kwargs": {"enable_thinking": false}`, or `"thinking": {"type": "disabled"}`. Use one of them per request. If a request does combine them, the inputs are resolved rather than ranked: a top-level `thinking` only fills `chat_template_kwargs.enable_thinking` when the request did not set it there (so `"thinking": {"type": "disabled"}` does not override an explicit `enable_thinking: true`), and server defaults from `--default-chat-template-kwargs` only fill what the request leaves unset. The resolved `enable_thinking` is then checked against a `reasoning_effort` given in `chat_template_kwargs`, and a contradictory pair — one that resolves to `enable_thinking: false` with `reasoning_effort: "high"`, for example — is rejected with an error, whether both were written there or the toggle was filled from a top-level field. With no effort in `chat_template_kwargs`, a resolved `enable_thinking: false` turns thinking off even if a top-level `reasoning_effort` tier is also sent.

**Preserving thinking across turns.** `preserve_thinking` defaults to `true`, so the thinking of earlier assistant turns is carried forward in the prompt, which is what multi-turn agentic workloads want. Send the previous assistant turn back with its reasoning — `reasoning_content` on Chat Completions, `thinking` blocks on the Anthropic-compatible `/v1/messages` — and it is rendered as that turn's thinking block. Set `"chat_template_kwargs": {"preserve_thinking": false}` to opt out of carrying historical thinking forward; SGLang passes the flag to the tokenizer unchanged.

<Accordion title="Reasoning Example (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
messages = [{"role": "user", "content": "What is 15% of 240?"}]

# Thinking mode (default). reasoning_effort: "xhigh" | "high" (default) | "low" | "off"
resp = client.chat.completions.create(
    model="Qwen/Qwen4-35B-A3B",
    messages=messages,
    reasoning_effort="high",
    temperature=1.0,
    top_p=0.95,
    presence_penalty=0.0,
    extra_body={
        "top_k": 20,
        "chat_template_kwargs": {"preserve_thinking": True},  # on by default
    },
)
msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Answer:", msg.content)

# Multi-turn: send the reasoning back so it is preserved in the next prompt.
messages.append(
    {
        "role": "assistant",
        "content": msg.content,
        "reasoning_content": getattr(msg, "reasoning_content", None),
    }
)
messages.append({"role": "user", "content": "And 15% of 360?"})

# Non-thinking mode: the whole output is the answer.
resp = client.chat.completions.create(
    model="Qwen/Qwen4-35B-A3B",
    messages=messages,
    reasoning_effort="off",  # same as chat_template_kwargs={"enable_thinking": False}
    temperature=0.7,
    top_p=0.8,
    presence_penalty=1.5,
    extra_body={"top_k": 20},
)
print("Answer:", resp.choices[0].message.content)
```

</Accordion>

<Accordion title="Example Output">

```text Output
Pending update...
```

</Accordion>

<Note>
**Tokenizer.** The checkpoint ships a native `Qwen4Tokenizer`, loaded with `--trust-remote-code`, and it is the recommended path: prompts are built directly in token space, so control-token text typed inside a message (for example a literal `<think>`) stays ordinary text and can never become a control token. A conventional Jinja chat template is also provided under `tokenizer-compat/` for backward compatibility only; it is intended to render the same text apart from a few documented exceptions (tool results are only reordered to match the call order when every result in a run is text-only and carries a matching `tool_call_id`; runs with media or missing/unknown ids keep their input order, and there is no fallback to a legacy `id` field), and even where the text matches, the resulting token ids can differ. See the tokenizer README in the model repository for details. When serving with that template, `--reasoning-parser auto` / `qwen4` and `--tool-call-parser auto` / `qwen4` still resolve to the Qwen4 parsers and keep `</think>` intact.
</Note>

### 3.2 Tool Calling

Launch with `--tool-call-parser auto` alongside `--reasoning-parser auto` and `--trust-remote-code` (toggle **Tool Call Parser** in the **Parsers** card of the [Playground above](#playground)) to surface structured tool calls via `message.tool_calls`; explicit `--tool-call-parser qwen4` resolves to the same dedicated Qwen4 parser.

The dedicated `qwen4` tool-call parser reads Qwen4's native XML call format:

```text Format
<tool_call>
<function=NAME>
<parameter=KEY>
VALUE
</parameter>
</function>
</tool_call>
```

- **Streaming and non-streaming parity.** One scanner serves both paths. Markers only count on their own line, so `<function=...>`, `<parameter=...>`, or `</tool_call>` appearing in prose or inside a parameter value (for example an XML snippet in a code string) stay text. A call is emitted whole once its closing lines arrive.
- **Schema-aware arguments.** Each parameter value is decoded with its JSON Schema in view, including type unions, `enum` / `const`, `anyOf` / `oneOf` / `allOf`, and local `$ref`. A pure `type: "string"` parameter keeps its wire text verbatim, so the literal string `"null"` or `"123"` is not turned into `null` or a number. For a function that is not strict, a value that does not parse to its declared type is returned as the raw string rather than rejected; validation against the schema is only guaranteed for strict tools (below).
- **`tool_choice` and parallel calls.** `"auto"`, `"none"`, `"required"`, and a named function are supported, along with multiple calls in one turn (`parallel_tool_calls`). `"required"` and named choices are enforced with an XGrammar structural tag written for Qwen4's own format, so constrained calls look exactly like unconstrained ones: zero-argument calls have no blank line, and parameters need not follow the schema's order.
- **Strict tools.** With `"strict": true` on a function, the same grammar also applies under `tool_choice="auto"`: each required parameter is written exactly once, values follow the schema, and a call is only returned when its decoded arguments validate against that schema. Parameters may come in any order while the grammar stays within its size budget; for larger schemas (many required parameters) the grammar falls back to the schema's declaration order.
- **Fail-closed on broken calls.** A closing-tag slip that can be recovered without losing anything — a missing `</parameter>` line, or a misspelled one such as `</parameter1>` — is repaired and the call is returned. An unclosed or otherwise unrecoverable `<tool_call>` block is never returned as a tool call and never leaks as raw markup into `content`. If the output was cut by `max_tokens`, the response keeps `finish_reason="length"` and the content before the call. If the model ended the turn itself, the request fails with a typed error — `incomplete_tool_call` or `malformed_tool_call` (HTTP 500, or an error event when streaming) — instead of silently returning a turn with no call, so clients can retry.

With thinking on (the default), a generation that stops inside the reasoning block — for example at the `max_tokens` cap — leaves `content` empty and puts the partial reasoning in `reasoning_content`. Print both so a bare `None` doesn't mislead you.

<Accordion title="Tool Calling Example (Python)">

```python Example
import json

from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a location",
            "strict": True,  # optional: enforce the schema on the generated call
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "The city name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["location"],
                "additionalProperties": False,
            },
        },
    }
]
sampling = dict(
    temperature=1.0,
    top_p=0.95,
    presence_penalty=0.0,
    extra_body={"top_k": 20},
)
messages = [{"role": "user", "content": "What's the weather in Beijing?"}]

resp = client.chat.completions.create(
    model="Qwen/Qwen4-35B-A3B",
    messages=messages,
    tools=tools,
    tool_choice="auto",  # "auto" | "required" | "none" | {"type": "function", "function": {"name": "get_weather"}}
    **sampling,
)
msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Content:", repr(msg.content))
print("Tool calls:", [
    (tc.function.name, tc.function.arguments)
    for tc in (msg.tool_calls or [])
])

# Run the tools, then return the results together with the assistant turn
# (including its reasoning, so preserve_thinking can keep it).
if msg.tool_calls:
    messages.append(
        {
            "role": "assistant",
            "content": msg.content,
            "reasoning_content": getattr(msg, "reasoning_content", None),
            "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
        }
    )
    for tc in msg.tool_calls:
        args = json.loads(tc.function.arguments)
        result = {"location": args["location"], "temperature": 22, "unit": "celsius"}  # your tool here
        messages.append(
            {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)}
        )
    final = client.chat.completions.create(
        model="Qwen/Qwen4-35B-A3B", messages=messages, tools=tools, **sampling
    )
    print("Answer:", final.choices[0].message.content)
```

</Accordion>

<Accordion title="Example Output">

```text Output
Pending update...
```

</Accordion>

### 3.3 Recommended Sampling Parameters

The Qwen team recommends different sampling settings for the two modes:

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "44%"}} />
    <col style={{width: "26%"}} />
    <col style={{width: "30%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Parameter</th>
      <th style={{textAlign: "right", padding: "10px 12px", fontWeight: 700}}>Thinking (default)</th>
      <th style={{textAlign: "right", padding: "10px 12px", fontWeight: 700}}>Non-thinking<br /><code>{"reasoning_effort=\"off\""}</code></th>
    </tr>
  </thead>
  <tbody>
    <tr style={{background: "rgba(255,255,255,0.02)"}}>
      <td style={{padding: "9px 12px"}}><code>temperature</code></td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>1.0</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>0.7</td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.05)"}}>
      <td style={{padding: "9px 12px"}}><code>top_p</code></td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>0.95</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>0.80</td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.02)"}}>
      <td style={{padding: "9px 12px"}}><code>top_k</code></td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>20</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>20</td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.05)"}}>
      <td style={{padding: "9px 12px"}}><code>min_p</code></td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>0.0</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>0.0</td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.02)"}}>
      <td style={{padding: "9px 12px"}}><code>presence_penalty</code></td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>0.0</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>1.5</td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.05)"}}>
      <td style={{padding: "9px 12px"}}><code>repetition_penalty</code></td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>1.0</td>
      <td style={{padding: "9px 12px", textAlign: "right"}}>1.0</td>
    </tr>
  </tbody>
</table>

- `temperature`, `top_p`, and `presence_penalty` are standard Chat Completions fields. `top_k`, `min_p`, and `repetition_penalty` are SGLang extensions; with the OpenAI Python SDK, pass them through `extra_body`, for example `extra_body={"top_k": 20}`.
- `presence_penalty` can be adjusted between 0 and 2 to reduce endless repetition; higher values may occasionally cause language mixing and a slight drop in quality.
- Leave enough output budget for agentic tasks: thinking tokens and the final answer both count toward `max_tokens`.
- In multi-turn agentic tasks, a lower `reasoning_effort` does not always reduce total completion time: faster turns can come with more failures and retries.

<Accordion title="Sampling Example (Python)">

```python Example
resp = client.chat.completions.create(
    model="Qwen/Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "Write a Python function to merge two sorted linked lists."}],
    temperature=1.0,
    top_p=0.95,
    presence_penalty=0.0,
    extra_body={"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0},
)
```

</Accordion>

<Accordion title="Example Output">

```text Output
Pending update...
```

</Accordion>

## Community notes

Tips and workarounds from readers who ran this model. Every note is reviewed before it appears; notes are not verified by SGLang.

import { CommunityNotes } from "/src/snippets/_community.jsx";

<CommunityNotes />
