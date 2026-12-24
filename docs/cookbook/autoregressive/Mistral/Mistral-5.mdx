---
title: Mistral 5
description: "Deploy Mistral 5 Nano (95B/7B) and Flash (422B/24B) with SGLang — multimodal hybrid GDP + DSA MoE models in MXFP4 with 1M context and built-in MTP on GB300, B300, B200, and H200."
tag: NEW
modalities: [text]
capabilities: [vlm, mllm, vqa, moe, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-modality?tag=mllm">MLLM</a><a href="/cookbook/browse/by-modality?tag=vqa">VQA</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

## Deployment

<Accordion title="Install SGLang">

```bash Command
docker pull lmsysorg/sglang:mistral5
```

`lmsysorg/sglang:mistral5` is the Day-0 multi-arch image (`aarch64` GB300 and `x86_64` B300/B200/H200), built on `lmsysorg/sglang:dev` (CUDA `13.4.1` `-devel`, `torch==2.15.0+cu134`) with `nvcc` and all verified Mistral 5 dependencies preinstalled. Once Mistral 5 support is merged upstream, `lmsysorg/sglang:dev` or the next release tag can be used directly. If overlaying `lmsysorg/sglang:v1.0.0` (CUDA `13.0.3`, `torch==2.14.1+cu130`), install the pinned packages below:

- `mistral-common>=1.13.1` (Tekken v15 262K vocab, OpenAI `developer` role mapping, Pixtral image encoder)
- `sglang-kernel==0.4.12` (`torch==2.15.0` ABI on `sglang:dev`); legacy `lmsysorg/sglang:v1.0.0` (`torch==2.14.1+cu130`, `sglang-kernel==0.4.11`) overlays must keep `sglang-kernel==0.4.11` and run with `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1`
- `flashinfer-python>=0.7.7` (`0.7.7` required by startup check, with matching `flashinfer-cubin==0.7.7` from `https://flashinfer.ai/whl` and `flashinfer-jit-cache==0.7.7+{cu130,cu134}` + `sm100a`/`sm103a` providers from `https://flashinfer.ai/whl/{cu130,cu134}`) + `nvidia-cudnn-frontend>=1.33.0` (enables native cuDNN GDP prefill — 7.5–8× faster than the Triton fallback — and `enable_pdl=True` on CuTe-DSL W4A8 MoE)
- `sgl-deep-gemm>=0.2.9` (`0.3.0` recommended; `fp8_paged_mqa_logits`, W4A8 `m_grouped_fp8_fp4_gemm_nt_*`)
- `meteorjson>=3.13.0,<4`, `nvidia-cutlass-dsl[cu13]>=4.8.0`, `apache-tvm-ffi>=0.1.11,<0.2`, `triton>=3.8.0`, `transformers>=5.19.0`

For Docker launch options, see [Install → Method 3: Using Docker](/docs/get-started/install#method-3-using-docker) and substitute the `sglang serve ...` command generated below.

</Accordion>

Pick your hardware, model variant (**Nano** or **Flash**), and serving strategy to generate the launch command:

- **Low Latency** — single-user and interactive chat, enabling built-in **MTP (`NEXTN`, `depth=3`)** speculative decoding via `--speculative-algorithm NEXTN` (SGLang automatically resolves `--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` and BF16 draft KV cache from the draft weights bundled inside each checkpoint).
- **High Throughput** — aggregate token throughput at higher concurrency without speculative decoding.

On Blackwell datacenter GPUs (`GB300`, `B300`, `B200`), SGLang automatically selects `--dtype bfloat16`, `--attention-backend trtllm_mha --page-size 64` (native DeepGEMM paged FP8 DSA indexer + FlashInfer TRT-LLM sparse MQA), `--kv-cache-dtype fp8_e4m3` (block-128 power-of-two scaled FP8 KV cache, `1.75–1.97×` KV capacity; MTP draft stays BF16), and packed W4A8 MoE (`--moe-runner-backend flashinfer_cutedsl`) with **zero custom environment variables**. Pass `--kv-cache-dtype bfloat16` if you want to override to BF16 KV cache for maximum single-stream MTP3 decode speed. All single-node **4× GB300** (Nano & Flash TP4) and **8× B300** (Nano TP4 & Flash TP8) cells (`8/8`) are live-verified; `B200` and `H200` cells are badged **Not Verified** (not yet live-verified on native B200/H200 hardware).

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config }     from "/src/snippets/configs/mistralai/mistral-5.jsx";
import { benchmarks } from "/src/snippets/configs/mistralai/mistral-5-benchmarks.jsx";

<Deployment config={config} benchmarks={benchmarks} />

## Playground

Use the Playground to test SGLang knobs beyond the zero-flag base recipe — including TP overrides (such as TP1/TP2 for Nano on GB300/B300), `--moe-runner-backend deep_gemm` (zero-autotune native Blackwell W4A8 MoE), Expert Parallelism (`--ep`), `--context-length` caps, and `--kv-cache-dtype bfloat16` (override from the default `fp8_e4m3` KV cache).

import { Playground } from "/src/snippets/_playground.jsx";

<Playground config={config} />

## 1. Model Introduction

**Mistral 5** is a family of multimodal hybrid Mixture-of-Experts models combining **Gated Delta Product (GDP)** linear attention (`num_householder=3`), **DeepSeek-style Sparse Attention (DSA)** over NoPE Multi-Query Attention (`head_dim=256`, `n_kv_heads=1`, `topk=2048`), **3-stream Wide Residual** connections, **Latent Shortcut MoE** (512 routed experts, top-10, plus 1 shared expert using soft-clamped squared ReLU `relu(16 * tanh(x / 16))^2`), a **30-layer Pixtral vision encoder**, and **built-in Multi-Token Prediction (MTP, `depth=3`)**. Both checkpoints support a native **1,048,576-token (1M)** context window and use Tekken v15 (`vocab_size=262,144`).

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "30%"}}>Variant & Checkpoint</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "22%"}}>Parameters & Size</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "26%"}}>Quantization & Key Diffs</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "22%"}}>Architecture</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px"}}>**Nano**<br />[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)</td>
      <td style={{padding: "9px 12px"}}>95B total / 7B active (~59 GiB on disk, 4 shards)</td>
      <td style={{padding: "9px 12px"}}>MXFP4 routed experts + MXFP8 (`1×32` UE8M0) dense DSA/FFN/shared/MTP-linear + BF16 GDP/vision; router bias in `score` space; no GDP decay floor; MTP `shortcut_moe=true`</td>
      <td style={{padding: "9px 12px"}}>72 slots → 44 blocks (32 GDP, 8 DSA, 28 MoE, 4 dense); `dim=3072`, `n_heads=16`, GDP `24` heads, indexer `4` heads</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>**Flash**<br />[`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)</td>
      <td style={{padding: "9px 12px"}}>422B total / 24B active (~241 GiB on disk, 13 shards)</td>
      <td style={{padding: "9px 12px"}}>MXFP4 routed experts + BF16 dense/attention/GDP/vision; router bias in `logit` space; GDP `decay.lower_bound=-20.0`; MTP `shortcut_moe=false`</td>
      <td style={{padding: "9px 12px"}}>92 slots → 56 blocks (40 GDP, 12 DSA, 36 MoE, 4 dense); `dim=5632`, `n_heads=32`, GDP `40` heads, indexer `8` heads</td>
    </tr>
  </tbody>
</table>

**Shared capabilities:**

- **Vision (VLM):** 30-layer Pixtral ViT (`hidden_size=2048`, `patch_size=14`, `max_image_size=1540`, `spatial_merge_size=2` patch merger, `pre_mm_projector_norm`, and tanh-approximated GELU projector).
- **Reasoning & tool calling:** Native Tekken v15 `[THINK]`/`[/THINK]` reasoning and `[TOOL_CALLS]` function calling; `reasoning_effort` supports `low`, `high` (default), and `max`.
- **Context length:** Native 1,048,576 tokens (1M) with FP8 DSA KV cache on main attention layers and BF16 KV cache on the MTP draft layer.
- **License:** See the HuggingFace model cards for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).

## 2. Benchmarks

Accuracy uses `reasoning_effort="low"` on 100-sample GSM8K (`openai/gsm8k`), 100-sample stratified MMLU-Pro (`TIGER-Lab/MMLU-Pro`, `max_tokens=4096`), and deterministic Needle-in-a-Haystack up to 1M tokens (`1,026,679` Nano / `1,026,676` Flash). Speed numbers below are measured with the zero-flag default recipes in `lmsysorg/sglang:mistral5` (auto-enabling `fp8_e4m3` KV cache and `flashinfer_cutedsl` W4A8 MoE with `flashinfer==0.7.7`, `ISL=1024, OSL=256`, P50 TTFT/TPOT, and aggregate output tok/s). See the interactive **Deployment** panel above for the full per-cell speed and accuracy matrix.

Beyond single-node TP4/TP8: on 4× GB300, **`4× DP` of `TP=1` Nano** reaches **25,982 agg tok/s** (`346 tok/s/u` at `c=1`). Across two GB300 nodes (`8× GB300` MNNVL), **Flash `TP=8`** reaches **343.7 tok/s/u** (`41.6 ms` TTFT, **330.3 tok/s/u** at `128K`, **8,414 agg** at `c=64`) with MTP off and **655.6 tok/s/u** (**672.5 tok/s/u** peak, `8.13M` KV tokens) with MTP3; two-node `1P1D` Mooncake RoCE v2 RDMA (`TP4 → TP4`, FP8 KV + MTP3 / HiCache L2 `99.84%` restore) passes `34K` needles in `704.0 ms` (`0` RDMA errors).

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "14%"}}>Variant</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "14%"}}>Hardware</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "22%"}}>Recipe</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "24%"}}>Accuracy (GSM8K / MMLU-Pro / 1M NIAH)</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, width: "26%"}}>Headline Speed (`1K / 256` & `128K`)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px"}}>Nano (95B/7B)</td>
      <td style={{padding: "9px 12px"}}>4× GB300</td>
      <td style={{padding: "9px 12px"}}>TP4, High Throughput (zero-flag defaults)</td>
      <td style={{padding: "9px 12px"}}>GSM8K **97.00%**, MMLU-Pro **80.00%**, 4K–1M NIAH **100%** (measured at TP2)</td>
      <td style={{padding: "9px 12px"}}>`c=1`: **35.2 ms** Token-0 (**41.5 ms** raw), **492.6 tok/s/u**; `c=64`: **307.5 ms**, **12,484 agg**; `128K`: **799.0 ms**, **490.2 tok/s/u** (`4× DP` TP1: **25,982 agg**)</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Nano (95B/7B)</td>
      <td style={{padding: "9px 12px"}}>4× GB300</td>
      <td style={{padding: "9px 12px"}}>TP4, Low Latency (MTP3 `NEXTN`)</td>
      <td style={{padding: "9px 12px"}}>100% lossless greedy parity vs MTP off (`64/64` golden, VLM/tool/reasoning)</td>
      <td style={{padding: "9px 12px"}}>`c=1`: **34.9–36.5 ms** Token-0 (**52.4 ms** Chunk-1), **455.1 tok/s/u**; `8K c=1`: **521.0 tok/s/u**; `c=64`: **327.1 ms**, **9,147 agg**</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Flash (422B/24B)</td>
      <td style={{padding: "9px 12px"}}>4× GB300</td>
      <td style={{padding: "9px 12px"}}>TP4, High Throughput (zero-flag defaults)</td>
      <td style={{padding: "9px 12px"}}>GSM8K **97.00%**, MMLU-Pro **85.00%**, 4K–1M NIAH **100%** (`113.0s`)</td>
      <td style={{padding: "9px 12px"}}>`c=1`: **44.9 ms**, **327.3 tok/s/u**; `c=64`: **490.2 ms**, **6,440 agg**; `128K`: **1,487 ms**, **316.5 tok/s/u** (2-node `8× GB300` TP8: **343.7 tok/s/u**, **8,414 agg**)</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Flash (422B/24B)</td>
      <td style={{padding: "9px 12px"}}>4× GB300</td>
      <td style={{padding: "9px 12px"}}>TP4, Low Latency (MTP3 `NEXTN`)</td>
      <td style={{padding: "9px 12px"}}>4/4 top-1 golden parity; `34K` sparse DSA exact</td>
      <td style={{padding: "9px 12px"}}>`c=1`: **44.9 ms**, **412.9 tok/s/u** (**524.0** BF16 KV); `8K c=1`: **484.3 tok/s/u** (**3.60** AL); `c=16`: **108.5 ms** (2-node `8× GB300` TP8: **655.6 tok/s/u**)</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Nano (95B/7B)</td>
      <td style={{padding: "9px 12px"}}>4× B300 (`x86_64`)</td>
      <td style={{padding: "9px 12px"}}>TP4, HT & MTP3 (zero-flag defaults)</td>
      <td style={{padding: "9px 12px"}}>64/64 exact golden, `125.9K` needle (`2.27s`), 7/7 live smoke</td>
      <td style={{padding: "9px 12px"}}>HT `c=1`: **36.3 ms** / **454.5 tok/s/u**, `c=64`: **13,932 agg**, `128K`: **821.2 ms** / **440.3 tok/s/u**; MTP3 `c=1`: **43.3 ms** / **434.2 tok/s/u** (`2.12` AL), `c=64`: **8,816 agg**</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Flash (422B/24B)</td>
      <td style={{padding: "9px 12px"}}>8× B300 (`x86_64`)</td>
      <td style={{padding: "9px 12px"}}>TP8, HT & MTP3 (zero-flag defaults)</td>
      <td style={{padding: "9px 12px"}}>4/4 top-1 golden, `125.9K` needle (`4.43s`), 7/7 live smoke</td>
      <td style={{padding: "9px 12px"}}>HT `c=1`: **41.7 ms** / **372.4 tok/s/u**, `c=64`: **8,241 agg**, `128K`: **1,368 ms** / **356.9 tok/s/u**; MTP3 `c=1`: **56.7 ms** / **532.7 tok/s/u** (**4.00** AL), `c=64`: **7,623 agg**</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}>Nano / Flash</td>
      <td style={{padding: "9px 12px"}}>B200 / H200</td>
      <td style={{padding: "9px 12px"}}>TP4 (Nano) / TP8 (Flash)</td>
      <td style={{padding: "9px 12px"}}>Not yet live-verified</td>
      <td style={{padding: "9px 12px"}}>Not yet live-verified</td>
    </tr>
  </tbody>
</table>

## 3. Configuration Tips

- **Auto parsers.** `--reasoning-parser auto --tool-call-parser auto` automatically resolves to the `mistral` reasoning and tool-call parsers (`--reasoning-parser mistral --tool-call-parser mistral` is equivalent). Without these flags, `[THINK]…[/THINK]` and `[TOOL_CALLS]…` appear raw inside `message.content`.
- **Tekken v15 and `reasoning_effort`.** Mistral 5 uses Tekken v15 (`vocab_size=262,144`) with `reasoning_effort` values `low`, `high` (default), and `max`. **There is no `"none"` effort mode** — passing `reasoning_effort="none"` or disabling reasoning via `chat_template_kwargs` returns an error (HTTP 400). Use `reasoning_effort="low"` when you want shorter reasoning traces.
- **Zero-flag SM100 auto-defaults (`attention`, `kv_cache_dtype`, `moe_runner_backend`).** On Blackwell datacenter GPUs (`GB300`, `B300`, `B200`), launching with just `--model-path ... --tp-size 4` (or `8`) automatically resolves `--dtype bfloat16`, `--attention-backend trtllm_mha --page-size 64`, `--kv-cache-dtype fp8_e4m3` (block-128 pow2 scaled FP8 KV cache; MTP draft auto-stays BF16), and `--moe-runner-backend flashinfer_cutedsl` with **zero custom environment variables**.
- **1M context and KV/state sizing.** Leave `--context-length` unset to expose the native 1,048,576-token window. Because only 8 of 44 physical layers on Nano (12 of 56 on Flash) allocate DSA KV cache with `n_kv_heads=1` (528 bytes/token/layer in the default FP8 KV format), while the remaining 32 (Nano) / 40 (Flash) mixer layers hold fixed-size GDP recurrent states (`[H/TP, 64, 128]` + conv1d buffers), KV memory scales gently with context length. For memory-constrained GPUs or quick bringup smoke tests, cap `--context-length` (for example, `32768` or `131072`).
- **Built-in MTP (`depth=3`).** Both checkpoints bundle a single physical DSA+MoE draft layer (`mtp_layers.0`, BF16 KV cache) rolled out for `depth=3` steps. Passing `--speculative-algorithm NEXTN` loads the bundled draft from `--model-path` and automatically sets `--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`, `--speculative-draft-kv-cache-dtype bfloat16`, `--speculative-moe-runner-backend` (inheriting `flashinfer_cutedsl` on SM100), and `--max-running-requests 128` (no separate `--speculative-draft-model-path` is needed).
- **MoE runner and Nano dense precision.** On Blackwell (`GB300`, `B300`, `B200`), SGLang defaults to packed W4A8 MoE via **`--moe-runner-backend flashinfer_cutedsl`** (~15 GiB/GPU for Nano and ~62 GiB/GPU for Flash at TP4; persist `SGLANG_CACHE_DIR` across restarts to cache the one-time ~3–7 min startup autotune). Pass **`--moe-runner-backend deep_gemm`** for instant zero-autotune startup. Nano's default MXFP8 dense path runs with zero custom environment variables; `SGLANG_MISTRAL5_NANO_DENSE_BF16=1` is only needed on Hopper (`H200`) or as an optional BF16 fallback. On SM120/SM121 (`SM12x`) Blackwell GPUs, Nano's native MXFP8 dense linear layers automatically dispatch to FlashInfer's `b12x` kernel whenever `K % 128 == 0` (falling back to CUTLASS for `K % 128 != 0`), delivering `4.3×–12.3×` kernel-level speedup over CUTLASS with exact numerical parity (`0.00000` max diff); full end-to-end SM12x serving with packed MXFP4 MoE is a follow-up.
- **Breakable Prefill CUDA Graphs (BCG) & startup warmup.** SGLang enables `--cuda-graph-backend-prefill breakable` automatically on Mistral 5, emits Token 0 before MTP `draft_extend` launches on small prefills, and runs a brief linear-attention warmup at boot — keeping single-stream TTFT down to `34.9–36.5 ms` on Nano and `44.9 ms` on Flash (`4× GB300`). Pass `--cuda-graph-backend-prefill disabled` only if debugging eager prefill.
- **FP8 KV cache (default) & BF16 override.** On SM90/SM100 GPUs, SGLang defaults to `--kv-cache-dtype fp8_e4m3` (block-128 power-of-two scaled FP8 KV on main DSA layers; MTP draft stays BF16), providing `1.97×` KV token capacity on Nano and `1.75–1.95×` on Flash with `100%` needle recall up to `156K` while matching or beating BF16 decode latency (`3.16 ms` at `128K` on Flash; `5.884 ms` Flash MTP3 step ITL). Pass `--kv-cache-dtype bfloat16` to override to BF16 KV cache.
- **HiCache (L2 Host DRAM, L3 storage & Mooncake Direct External Linker).** Both default `fp8_e4m3` and `bfloat16` KV modes work end-to-end with `--enable-hierarchical-cache` (L2 Host DRAM, L3 File Storage, and host-staged `--hicache-storage-backend mooncake`) and `--enable-unified-cache-external-linker` (Mooncake Direct External Linker), including mixed-dtype MTP3 and `128K–256K` L2 eviction/restore workloads. Note that `--enable-hierarchical-cache` and `--enable-unified-cache-external-linker` are mutually exclusive.
- **`1P1D` Prefill–Decode disaggregation.** `--disaggregation-mode prefill` / `decode` is supported over both **Mooncake RDMA** and **NIXL RDMA** across homogeneous (such as `TP2 → TP2` and cross-node Flash `TP4 → TP4`) and heterogeneous (`TP2 → TP1`, `TP1 → TP2`) TP topologies, covering sparse DSA KV (`>2048` / `34K` needles), GDP recurrent states, MTP3, and `1P1D` + HiCache L2 (`--disaggregation-decode-enable-radix-cache`, `99.84%` restore). Pass `--mem-fraction-static 0.85` on Decode nodes.
- **Tensor parallelism and multi-replica throughput.** Both variants divide cleanly by TP1, TP2, TP4, and TP8 (`n_heads=16/32`, GDP heads `24/40`, `n_kv_heads=1` replicated). Single-node 4× GB300 serves both Nano and Flash at `--tp-size 4` for lowest latency; for maximum Nano aggregate throughput on 4× GB300, run **`4× DP` replicas of `--tp-size 1`** (`25,982 agg tok/s` node-wide, `3.37×` vs TP4, while still achieving `346 tok/s/u` at `c=1`). On 8-GPU B300/B200/H200 nodes, serve Flash at `--tp-size 8` and Nano at `--tp-size 4` (or `2× DP` of TP4 / `8× DP` of TP1).

## 4. Advanced Usage

### 4.1 Reasoning (`reasoning_effort`)

Reasoning lands in `message.reasoning_content` and the final answer in `message.content`. Valid `reasoning_effort` values are `"low"`, `"high"` (default when omitted), and `"max"`. Passing `"none"` is rejected by Tekken v15 with HTTP 400.

<Accordion title="Reasoning Example (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
    messages=[
        {"role": "user", "content": "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Answer briefly."}
    ],
    reasoning_effort="low",  # "low", "high" (default), or "max" — "none" is unsupported
)
msg = resp.choices[0].message
print("Reasoning:", msg.reasoning_content)
print("Answer:", msg.content)
```

</Accordion>

<Accordion title="Example Output">

```text Output
Reasoning: I'll respond briefly. Speed = distance/time =120/1.5=80 km/h. Respond concise.
Answer: 80 km/h
```

</Accordion>

### 4.2 Vision (Image + Text Input)

Mistral 5 includes a 30-layer Pixtral vision encoder (`max_image_size=1540`, `patch_size=14`, `spatial_merge_size=2`). Pass one or more images via OpenAI-compatible `image_url` content parts (HTTP URLs or base64 data URLs).

<Accordion title="Image + Text Example (Python)">

```python Example
import base64
import io
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont

img = Image.new("RGB", (448, 448), "white")
draw = ImageDraw.Draw(img)
draw.ellipse((60, 60, 388, 388), fill="red")
draw.text((150, 140), "42", fill="white", font=ImageFont.load_default(size=140))
buf = io.BytesIO()
img.save(buf, format="PNG")
url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What number is written in the image, and what color is the circle? Answer briefly."},
                {"type": "image_url", "image_url": {"url": url}},
            ],
        }
    ],
    reasoning_effort="low",
)
msg = resp.choices[0].message
print("Reasoning:", msg.reasoning_content)
print("Answer:", msg.content)
```

</Accordion>

<Accordion title="Example Output">

```text Output
Reasoning: I'll respond briefly. Image red circle white 42. "42; the circle is red." Make sure.
Answer: The number is **42**, and the circle is **red**.
```

</Accordion>

### 4.3 Tool Calling

With `--tool-call-parser auto --reasoning-parser auto`, tool invocations are returned in `message.tool_calls` with `finish_reason="tool_calls"`, and reasoning (if emitted before the call) is separated into `message.reasoning_content`.

<Accordion title="Tool Calling Example (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
    }
]
resp = client.chat.completions.create(
    model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
    messages=[{"role": "user", "content": "What is the weather in Paris?"}],
    tools=tools,
    reasoning_effort="low",
)
choice = resp.choices[0]
print("finish_reason:", choice.finish_reason)
if choice.message.reasoning_content:
    print("Reasoning:", choice.message.reasoning_content)
for call in choice.message.tool_calls or []:
    print(call.function.name, call.function.arguments)
```

</Accordion>

<Accordion title="Example Output">

```text Output
finish_reason: tool_calls
Reasoning: I should respond to user weather Paris. I'll call get_weather. Then respond based tool.
get_weather {"city": "Paris"}
```

</Accordion>

### 4.4 Built-in MTP (`depth=3`) Verification

When running a **Low Latency** recipe (`--speculative-algorithm NEXTN`, which automatically resolves `steps=3`, `topk=1`, `draft=4`), SGLang reports mean accepted tokens per verify step in server logs and `/metrics` (for example, `sglang:spec_accept_length = 3.5` / `sglang:spec_accept_rate = 0.8333` on the code-generation smoke request below). Because Tekken v15 always emits a reasoning trace before `message.content`, set `max_tokens >= 2048` to avoid truncating long code + reasoning responses (the recorded smoke check below used `max_tokens=1024`, completing the function body before hitting the token limit during the trailing usage examples).

<Accordion title="MTP Acceptance Smoke Check (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
    messages=[{"role": "user", "content": "Write a Python binary search function with docstring and edge-case checks."}],
    reasoning_effort="low",
    max_tokens=1024,
)
print("finish_reason:", resp.choices[0].finish_reason)
print("completion_tokens:", resp.usage.completion_tokens)
print(resp.choices[0].message.content)
```

</Accordion>

<Accordion title="Example Output">

````text Output
finish_reason: length
completion_tokens: 1024
```python
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def binary_search(items: Sequence[T], target: T) -> int:
    """
    Find a target value in a sequence sorted in ascending order.

    This iterative binary search returns the index of one matching element.
    If duplicate values exist, it does not guarantee the first matching index.

    Args:
        items: A sequence sorted in ascending order.
        target: The value to search for.

    Returns:
        The zero-based index of the target, or -1 if it is not found.

    Raises:
        ValueError: If items is None.
        TypeError: If items has no length or its values cannot be compared.

    Time complexity:
        O(log n)

    Space complexity:
        O(1)
    """
    if items is None:
        raise ValueError("items must not be None")

    # Edge case: an empty sequence cannot contain the target.
    if len(items) == 0:
        return -1

    left, right = 0, len(items) - 1

    while left <= right:
        # Avoids potential integer overflow in languages with fixed-size ints.
        mid = left + (right - left) // 2
        mid_value = items[mid]

        if mid_value == target:
            return mid
        elif mid_value < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1
```
# ... (truncated at max_tokens=1024)
````

</Accordion>

## 5. Known Limitations

- **Hardware verification scope:** Single-node `4× GB300` (`aarch64`, Nano & Flash TP4), 2-node `8× GB300` (Flash `TP=8` & cross-node `1P1D` Mooncake RoCE v2 RDMA), and single-node `8× B300` (`x86_64`, Nano TP4 & Flash TP8) are live-verified; `B200` and native `H200` recipes are not yet live-verified. On SM120/SM121 (`SM12x`), FlashInfer `b12x` MXFP8 dense linear dispatch is kernel-verified; full end-to-end SM12x serving with packed MXFP4 MoE is a follow-up.
- **No `"none"` reasoning effort:** Tekken v15 defines `reasoning_effort` values `["low", "high", "max"]` only; disabling thinking or passing `"none"` returns HTTP 400.
- **Hopper (H200) backend:** `--attention-backend trtllm_mha` and packed Blackwell W4A8 MoE (`flashinfer_cutedsl` / `deep_gemm`) require SM100/SM103 GPUs. On Hopper (`H200`), use `--attention-backend flashinfer` (`Mistral5DsaTritonBackend` enables full `>2048` / 1M sparse DSA without `trtllm_mha`) with Triton BF16-dequant MoE and `SGLANG_MISTRAL5_NANO_DENSE_BF16=1` for Nano (not yet live-verified on native SM90 hardware).
- **KV cache precision & PD decode sizing:** On SM90/SM100 GPUs, main DSA layers default to block-128 pow2-scaled `--kv-cache-dtype fp8_e4m3` (`1.97×` Nano / `1.75–1.95×` Flash KV capacity; MTP draft stays BF16), with `--kv-cache-dtype bfloat16` (`~9.03 GiB` Nano / `~13.55 GiB` Flash per 1M tokens) available as an explicit override. Both modes support HiCache L2/L3, Mooncake Direct External Linker, and `1P1D` PD disaggregation. On PD Decode workers, pass `--mem-fraction-static 0.85` so `index_k_packed` and scale sidecars leave ample CUDA/RDMA headroom.
- **First-boot CuTe-DSL autotune:** `--moe-runner-backend flashinfer_cutedsl` takes ~3–7 minutes on first boot per unseen `(model, tp)` shape; mount a persistent `SGLANG_CACHE_DIR` to reuse cached tactics across restarts (or use `--moe-runner-backend deep_gemm` for instant startup).
