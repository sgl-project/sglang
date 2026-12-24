---
title: Qwen3.8-Flash-Next
description: "Deploy Qwen3.8-Flash-Next with SGLang — day-0 recipes for Qwen's 176B-parameter (6B active) GDN + QSA hybrid Mixture-of-Experts preview of the Qwen4 architecture, on NVIDIA and AMD."
modalities: [text]
capabilities: [vlm, mllm, vqa, video-understanding, moe, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-modality?tag=mllm">MLLM</a><a href="/cookbook/browse/by-modality?tag=vqa">VQA</a><a href="/cookbook/browse/by-modality?tag=video-understanding">Video Understanding</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

## Deployment

<a id="install" />

<Accordion title="Install SGLang">

Use an SGLang build that includes Qwen3.8-Flash-Next support (v0.5.22 or later).

```bash Command
docker pull lmsysorg/sglang:latest
```

The deployment panel can render a complete `docker run` command for the selected hardware and options. See [Install SGLang with Docker](/docs/get-started/install#method-3-using-docker) for host setup.

</Accordion>

Pick your hardware + quantization to generate the launch command.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config }     from "/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx";
import { benchmarks } from "/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx";

<Deployment config={config} benchmarks={benchmarks} agenticLink="agentic-long-context-deployment" />

<a id="spark-note" />

<Accordion title="DGX Spark notes (1x GB10 with the N-gram table on NVMe, or 2x GB10 TP=2)">

The NVFP4 checkpoint is 126 GiB (78 GiB of experts and dense weights plus a 47.7 GiB FP8 N-gram table), so it does not fit one DGX Spark's 128 GB of unified memory, and `--ple-offload-embedding` does not help there: on GB10 the "offloaded" pinned-host table comes out of the same pool as the GPU weights. The two-node shape is TP=2 across two Sparks over the ConnectX-7 200GbE link, with `--no-ple-offload-embedding` keeping the table GPU-resident and sharded (~65 GB of weights per node). A single Spark works only with the table file-backed on NVMe (see the Single Spark bullet below).

- **Launch order.** Start rank 1 first, then rank 0 within a few seconds. When re-launching, stop both ranks and confirm nothing listens on the rendezvous port before starting again: a new rank 1 attaching to a stale rank 0 store fails with a gloo "Connection reset by peer".
- **NCCL.** The cross-node decode CUDA-graph deadlock seen on an earlier DGX Spark stack was on NCCL 2.28.x; both builds these images load have been verified here for TP=2 across two Sparks: `dev-qwen38-next-local` runs its pip NCCL 2.29.7 (a system 2.28.3 is also present but not loaded), `qwen38flashnext` its 2.30.7. Confirm with the startup log line `sglang is using nccl==…`, which reports the library actually loaded. If your Sparks also have a slower management NIC, pin `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` to the 200GbE interface; with `--dist-init-addr` on the 200GbE address the verified runs picked it without pinning.
- **Memory.** Both cells run `--mem-fraction-static 0.85`, which leaves ~8–12 GiB of host memory free per node under load (measured through GSM8K at full concurrency and a 100k-token prefill). Two precautions for long-context work beyond that: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` stops variable-shape chunked-prefill buffers from fragmenting the caching allocator at 200k+ contexts, and a host-side watchdog that kills the server when `MemAvailable` drops below a few GiB, because a unified-memory exhaustion can take the whole box down and needs a power cycle to recover.
- **Concurrency.** The hybrid GDN/QSA model reserves mamba state slots per running request (5 with the default `extra_buffer` radix strategy, 4 with `extra_buffer_lazy`), and the scheduler caps `--max-running-requests` to what the mamba pool admits; read the effective value from the startup log, not from `/get_server_info`. The cells pin `--max-mamba-cache-size` to requests × slots (24 × 5 = 120 for low latency, 96 × 4 = 384 for high throughput); raising concurrency further takes memory from the KV pool one-for-one.
- **Flags.** The cells are the model card's TP=2 recipe without `--mamba-track-interval 64`: the default of 256 tokens satisfies the constraints (a multiple of the 64-token page, at least the 4 draft tokens) and leaves a ~40% larger KV pool (1.48M tokens at 24 concurrent with MTP, 1.07M at 96 without), at the cost of coarser prefix-cache reuse of the recurrent state. `--trust-remote-code` is not needed; the architecture is native to SGLang.
- **Measured.** 100k-token prefill at 2,400–2,840 tok/s; MTP accept length 3.5–3.7 of 4 draft tokens on non-thinking output (lower, ~2.5, on thinking output).
- **Single Spark (file-backed PLE table).** One GB10 holds the checkpoint only if the 47.7 GiB FP8 N-gram table leaves memory entirely: with **PLE Offload = On (NVMe file)** (`--ple-offload-embedding --ple-offload-backend file`, from [#37068](https://github.com/sgl-project/sglang/pull/37068), merged into `qwen4-main-squashed`) SGLang creates a sparse 47.7 GiB file under `$SGLANG_CACHE_DIR/ple/<model>` (relocate with `--ple-offload-dir`; put it on the local NVMe and mount that directory into the container), fills it on boot, and the gather kernel reads rows through the host page tables; the table's resident set stays at 0 while serving, with hot pages in page cache (capped at 8 GiB by `SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB`). The 78.3 GiB of experts and dense weights stay resident (the server logs ~80 GB after load, which also counts the CUDA context and allocator overhead) and `--mem-fraction-static 0.85` leaves ~12–18 GB for the pools, so concurrency is pinned low: **8 requests with MTP** (40 fp32 mamba slots of ~113 MB each) or **24 without** (96 slots on `extra_buffer_lazy`). Measured on `4ccff141db`: MTP cell 27.5 tok/s single-stream (TPOT 33.6 ms) and 71.7 tok/s output at 8; no-MTP cell 15.9 tok/s single-stream and 83 tok/s output at 24; host memory never below 10 GiB. **Boot-time caveat:** every boot rewrites the whole table through the mapping; on an already-populated file that is a read-modify-write per 4 KiB page with readahead disabled (`MADV_RANDOM`), ~17 MB/s and ~55 minutes; on a fresh sparse file it fills at GB/s and the boot takes ~10 minutes. Until that is fixed upstream, delete the previous `ple_table_*.bin` before each boot.
- **NVIDIA export (NVFP4 (NVDA)).** `nvidia/Qwen3.8-Flash-Next-NVFP4` is a ModelOpt MIXED_PRECISION checkpoint (NVFP4 experts, FP8 N-gram table, FP8 block-scaled MTP experts) and needs the loader from [#38121](https://github.com/sgl-project/sglang/pull/38121), merged into `qwen4-main-squashed` (the branch the Python install path builds and the `lmsysorg/sglang:dev-qwen38-next-local` image ships); the `qwen38flashnext` image predates it and cannot load this export. Do not pass `--quantization` for it (it resolves to `modelopt_mixed`), and pass `--moe-runner-backend flashinfer_cutlass` explicitly: the mixed-precision auto-default picks `flashinfer_trtllm` on GB10, which the NVFP4 MoE method rejects at autotune. Its MTP experts are FP8 block-scaled with 128-wide blocks, which two ranks split mid-block (640 / 2 = 320); SGLang refines their block scales to a finer grid so each rank loads its 320 rows, but the two-node low-latency cell was measured with the MTP draft from the RadixArk export, the same trained head kept in BF16 there. On a single Spark (TP=1, file-backed table) nothing is sharded, so the export's own MTP head loads directly. The single-Spark NVDA cells use the same pins as the RDXA ones (8 requests with MTP, 24 without); the smaller fp8 draft leaves a 174k-token KV pool with MTP, against 93k for the RadixArk cell. Measured on the `qwen4-main-squashed` tip `4ccff141db` (#38121 merged) at TP=2: 47.4 tok/s single-stream with MTP, 253 tok/s output at 96 concurrent without, the same as the RadixArk export.

</Accordion>

<a id="rtx6000-note" />

<Accordion title="RTX PRO 6000 notes (1x 96 GB, TP=1)">

The NVFP4 checkpoint fits a single 96 GB RTX PRO 6000 Blackwell (SM120) only with the 47.7 GiB FP8 N-gram table in **CPU pinned memory** (`--ple-offload-embedding`, the forced setting of the PLE Offload row on this hardware): the other 78 GiB of the checkpoint loads onto the card. After the loader's temporaries are collected, 74.7 GiB stays resident without speculative decoding and 81.8 GiB with it (the draft head is 0.5 GiB; the rest is memory the loader still holds), leaving 19.4 GiB and 12.3 GiB of the 94.2 GiB the process can use. `--mem-fraction-static` keeps (1 − fraction) × 94.2 GiB of that as runtime slack and the pools take the rest: 6.6 GiB of slack and 12.8 GiB of pools at 0.93, 3.8 GiB and 8.3 GiB at 0.96. (The 81 GiB "mem usage" in the load log is the delta before that collection.) The host needs ≥ 64 GB of free RAM for the locked table (plus page cache for the checkpoint) and Docker needs `--ulimit memlock=-1`, or the pinned allocation fails.

- **Concurrency.** The hybrid model reserves mamba state slots per running request, and the scheduler caps `--max-running-requests` to what the state pool admits: with the default `extra_buffer` strategy (5 fp32 slots per request at 0.109 GiB) that is 3 requests with MTP and 12 without on this card. The cells keep prefix caching on and get to 16 / 64 with three levers: `--mamba-radix-cache-strategy extra_buffer_lazy` (4 slots per request), `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1` (3; a running request's prefix state is no longer pinned in the radix tree during decode, so it can be evicted, which trades cache retention, not numerics), and `--mamba-ssm-dtype bfloat16` (0.055 GiB per slot). `--max-mamba-cache-size` is pinned to requests × 3 (48 / 192). The ceilings from the pool arithmetic are ~20 requests with MTP (each request carries 4 intermediate draft states) and ~70 without; turning prefix caching off (`--disable-radix-cache`, 1 slot per request) reaches 24 / 96 on this card and was verified too, but re-prefills every prompt.
- **Linear-attention kernels.** Left on auto. On SM120 the server resolves decode, prefill and verify to triton — the same GDN kernels the fp32 runs and the DGX Spark cells use; the bf16-state FlashInfer GDN auto-default applies only to SM100. An explicit `--linear-attn-decode-backend flashinfer` also runs on this card and measured the same TPOT (within 0.3 ms) and accuracy, so there is nothing to gain from pinning either.
- **Memory headroom.** With the state pool pinned, the KV pool absorbs the rest of the static budget, so `--mem-fraction-static` is what sets the activation headroom. 4096-token prefill chunks of ShareGPT-length prompts peak 1.5–2.6 GB above the post-graph-capture level, and cells left with 2.4 GB free OOMed in the GDN short-conv during prefill. The cells keep ≥ 4 GB free after graph capture and ≥ 2.3 GB at the measured peak: 0.96 with MTP (78k-token KV pool, ~4.9k per request at 16) and 0.93 without (98k tokens, ~1.5k per request at 64; 0.94 gives 138k tokens with 2.3 GB at peak). `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set on both.
- **Accuracy.** Full GSM8K, 1,319 questions, on the `lmsysorg/sglang:dev-qwen38-next-local` image, in two protocols. Chat completions API with thinking off, greedy, an 8,192-token budget, answer parsed from a final "The answer is N" line (the protocol of the DGX Spark rows, and the figure on the benchmark card): 96.9% for the MTP cell and 96.9% for the no-MTP cell (RadixArk export); 97.3% and 97.0% for the NVIDIA export. `python -m sglang.test.run_eval --eval-name gsm8k --num-examples 1319 --max-tokens 16384` (5-shot, greedy, last-number scorer, chat template with thinking on): 97.72% / 97.79% (RadixArk), 97.41% / 97.72% (NVIDIA). Measured on the `4ccff141db` build, which carries the #36811 and #38290 router fixes.
- **Measured (1024-in / 256-out random prompts, `ignore_eos`).** MTP vs no-MTP at 1 request: TTFT 115 vs 116 ms median, TPOT 5.9 vs 11.4 ms, 148 vs 83 tok/s. At 16: TPOT 19.3 vs 25.6 ms, 613 vs 524 tok/s. No-MTP at 64: TPOT 55 ms, 861 tok/s, 3.4 req/s. ShareGPT chat (thinking off, ≤ 512 output tokens): 785 tok/s at 16-way with MTP, 1,258 tok/s at 64-way without. MTP accept length 3.3 of 4 on GSM8K / random prompts, 2.9 on long-form ShareGPT answers. On the `dev-qwen38-next-local` image (`4ccff141db`): 6.0 / 11.44 ms TPOT at 1 request (MTP / no MTP), 685 / 561 tok/s at 16, 909 tok/s at 64 without MTP, accept length 3.16.

- **NVIDIA export (NVFP4 (NVDA)).** `nvidia/Qwen3.8-Flash-Next-NVFP4` runs on this card with the same shape, pools and flags as the RadixArk cells on the `lmsysorg/sglang:dev-qwen38-next-local` image (it carries the loader from [#38121](https://github.com/sgl-project/sglang/pull/38121); `qwen38flashnext` cannot load this export). Do not pass `--quantization`: the checkpoint resolves to `modelopt_mixed`. Low latency keeps the in-checkpoint MTP head: at TP=1 its fp8 block-scaled experts need no sharding, and #38121 runs them on triton under the `flashinfer_cutlass` pin. The RadixArk BF16 draft measured the same here (accept 3.33 vs 3.31, TPOT 18.5 vs 19.1 ms at 16), so the cell stays single-checkpoint. Verified on that image (`4ccff141db`): full GSM8K in the Accuracy bullet above; 6.02 ms TPOT at 1 request with MTP, 675 output tok/s at 16; 906 output tok/s at 64 without, the same as the RadixArk export. The smaller fp8 draft leaves a ~170k-token KV pool at 16 concurrent. To shrink the draft further, add `--speculative-draft-model-quantization modelopt_fp4` (needs a build that includes [#48295](https://github.com/sgl-project/sglang/pull/48295); the `dev-qwen38-next-local` image ignores this flag): it converts the 512 block-FP8 MTP experts to NVFP4 while they load (the online path `--quantization modelopt_fp4` uses for FP8 checkpoints), and the draft then runs on the same `flashinfer_cutlass` NVFP4 MoE path as the target. In a TP=1 test on upstream main with 8 running requests (`--mem-fraction-static 0.94 --max-mamba-cache-size 40 --disable-radix-cache`), free memory after the draft load rose from 14.7 to 15.7 GB and the KV pool from 24,320 to 64,064 tokens, with GSM8K (200 questions, thinking off) at 97.0% vs 96.5% and MTP accept length 3.50 in both. The conversion is verified on RTX PRO 6000 and GB200; it is untested on GPUs without native NVFP4 MoE kernels, such as H100.

</Accordion>

## Playground

The Playground is where you experiment with **SGLang features beyond the verified matrix**. The Deploy panel above only emits combinations the SGLang team has signed off on; the Playground lets you turn on additional knobs on top of whichever cell the Deploy panel is currently showing.

import { Playground } from "/src/snippets/_playground.jsx";

<Playground config={config} />

## Agentic Long-Context Deployment

Agentic workloads reuse long prompt prefixes across turns. Select hardware, checkpoint, deployment shape, and concurrency to see the linked [InferenceX](https://inferencex.semianalysis.com/) run and copyable commands in process launch order.

- **Router.** Choose SGLang or Dynamo where available.
- **KV offload.** Keep KV on the GPU or offload it to host RAM with HiCache or to an external store with Mooncake. Mooncake requires `--enable-unified-cache-external-linker` support.
- **Container image.** Use the listed image; some flags are build-specific.
- **Coding agents.** Add `--enable-strict-thinking` when serving Codex or another agent over `/v1/responses` or `/v1/chat/completions`. Without it, the model can emit `<|im_end|>` partway through its reasoning, typically just before it would quote a control marker such as `</think>` (for example while reading code or review comments about chat templates). The reasoning never closes, the response completes with no answer or tool call, and the agent sits idle until the user types again. The flag blocks `<|im_end|>`, `<|endoftext|>` and the tool-call tokens until reasoning closes; the reasoning parser that `auto` selects for this checkpoint supplies that list. It needs a grammar backend that filters tokens (`xgrammar`, the default). On a Codex request that reproduced the stall, it took stalls from 9 of 16 replays to 0 of 16, with single-stream decode unchanged (measured on two Intel GPUs with NEXTN MTP; not yet measured on the cells below).

import { AgentX } from "/src/snippets/_agentx.jsx";
import { agentx } from "/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx";
import { agentxMi355x } from "/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx";

<AgentX data={[agentx, agentxMi355x]} />

### MI355X deployment measured with SemiAnalysis InferenceX

Select **MI355X** and the [Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8). The [sweep](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/47581187386) measured NEXTN MTP on one GPU (TP1) at concurrency 1, 2, 12, 24, 48, and 80.

- **Image and checkpoint.** The unpatched nightly uses SGLang [`00112d6981`](https://github.com/sgl-project/sglang/commit/00112d6981e1494a7256324de789ad630c23eb04), AITER [`581579ab`](https://github.com/ROCm/aiter/commit/581579ab51ca26ddd4a08a6aa6aa983a78aaf276), and `sgl-amd-mono` [`48b650ef`](https://github.com/sgl-project/sgl-amd-mono/commit/48b650ef3c794c4872a83048d5158932e9ac0356). It sets `SGLANG_USE_AITER=1` and includes FlyDSL [QSA sparse decode](https://github.com/sgl-project/sglang/pull/45196) and [causal conv1d prefill](https://github.com/sgl-project/sglang/pull/41879) on gfx950. The 116 GiB checkpoint has MXFP4 experts (including the MTP head), FP8 attention, and an FP8 N-gram table.
- **Monokernel (concurrency 1 and 2).** `--enable-amd-monokernel` uses FlyDSL for MTP target verify (13 persistent launches per step) and draft (one launch per step). Other steps use the standard forward. It requires the Quark checkpoint and NEXTN with three steps, eagle-topk 1, and four draft tokens. Leave PLE offload and ReplaySSM off: the kernel reads PLE on the GPU and writes its own intermediate SSM states. Leave `SGLANG_AITER_K3_OPT` unset because it reads padded experts. This experimental path supports up to eight running requests on one MI355X. The listed image includes the [MTP draft graph-capture fix](https://github.com/sgl-project/sglang/pull/53137).
- **PLE offload and FP8 KV (concurrency 12–80).** On ROCm, `--ple-offload-embedding` pins the 47.7 GiB table in host memory, leaving about 82 GB of weights on the GPU. Keep the FP8 storage declaration in `--json-model-override-args` to avoid `fp8 PLE auto-switch is unsupported with ple_offload_embedding` at startup. These points use FP8 E4M3 KV for target and draft, ReplaySSM, and AITER unified attention. `SGLANG_AITER_K3_OPT=1` keeps experts at width 640 instead of 768 so AITER uses its tuned fused-MoE kernels.
- **Batch limits and prefill.** The picker sets `--max-running-requests` and `--cuda-graph-max-bs-decode` to the client concurrency at 1 and 2, twice that at 12 and 24, and 128 at 48 and 80. The extra headroom keeps bursts in a captured decode graph. At 12–80, `--cuda-graph-backend-prefill breakable` captures GDN prefill in supported buckets; other batches run eagerly.
- **Memory and Mamba states.** Above 8,192 context tokens, the AITER attention backend scales `--mem-fraction-static` by 0.85 unless `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1` is set. The recipe keeps 0.9 at 1 and 2 and 0.88 at 12–80. At 12–80, `extra_buffer_lazy` and a 262,144-token tracking interval avoid interior Mamba checkpoints. The pool holds 960 slots at 12 and 24, 720 at 48, and 640 at 80.
- **HiCache (concurrency 48 and 80).** KV stays on the GPU through concurrency 24. At 48 and 80, HiCache uses another 298 GB of host RAM beyond PLE offload, with kernel I/O, page-first layout, and write-back. At 80, `--strip-thinking-cache` caches only the prompt on completion and `--mamba-max-states-per-path 2` caps each path at two Mamba states.
- **Thinking.** Thinking is on by default. Pass `--default-chat-template-kwargs '{"enable_thinking": false}'` for replies that start with an empty `<think></think>` block, or set `enable_thinking` per request in `chat_template_kwargs`.

### MI355X FP8 deployment measured with SemiAnalysis InferenceX

Select **MI355X** and **Qwen/Qwen3.8-Flash-Next-FP8**. The [sweep](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/47747832097) measured NEXTN MTP on one GPU (TP1) at concurrency 1, 2, 4, 8, 12, 16, 24, and 48.

- **Shared settings.** Expose one MI355X to the [container](/docs/get-started/install#method-3-using-docker). `--linear-attn-prefill-backend flydsl` selects FlyDSL for GDN prefill only. `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1` preserves `--mem-fraction-static 0.88`. The picker sets `--max-running-requests` and `--cuda-graph-max-bs-decode` to twice the concurrency.
- **BF16 KV and checkpoints (concurrency 1, 2, and 4).** `--kv-cache-dtype auto` uses BF16 KV. `--hybrid-cache-checkpoints-level 3` retains more prompt checkpoints, raising the GPU prefix-cache hit rate at concurrency 2 from 88.3% to 93.5% versus [level 2 on the same image](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/47607046066).
- **FP8 KV and ReplaySSM (concurrency 8–48).** The draft inherits the target's `--kv-cache-dtype fp8_e4m3`. These points use `--enable-linear-replayssm-spec` instead of checkpoint level 3.
- **HiCache and Mamba states (concurrency 24 and 48).** Reserve 298 GB of host RAM for HiCache beyond other allocations. At 48, `--max-mamba-cache-size 448` frees GPU memory for KV. See [hybrid model memory](/docs/advanced_features/hybrid_model_memory) for sizing guidance.

At concurrency 48, compared with the [baseline sweep](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/47282915100), throughput rose from 1,012 to 1,094 output tok/s and median time to first token fell from 13.28 s to 5.69 s. P90 inter-token latency rose from 32.5 ms to 40.3 ms.

### ReplaySSM verify pipeline tuning

The measured Rubin TP1 recipe uses BF16 SSM checkpoints, NEXTN with three steps
and four draft tokens, and `--enable-linear-replayssm-spec`. Add this environment
setting to that worker's launch recipe:

```bash
export SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES=3
```

The default is `2`. Three stages reduced verify latency on this Rubin recipe,
but GB300 microbenchmarks showed regressions with FP32 checkpoints and some
other head/batch shapes. Keep the default for unmeasured configurations, or
compare both values on the deployment GPU before opting in. This setting affects
only GDN ReplaySSM target verification; KDA, ordinary decode and prefill retain
their existing launches.

## 1. Model Introduction

**Qwen3.8-Flash-Next** is a multimodal Mixture-of-Experts model released as an early preview of the architecture Qwen4 is being built on — the same role Qwen3-Next played for Qwen3.5, whose hybrid Gated DeltaNet + Gated Attention design then carried through the Qwen3.5, Qwen3.6, Qwen3.7 and Qwen3.8 series. Qwen is publishing the architectural changes ahead of the full Qwen4 family so the community can evaluate them independently.

It has **176B total parameters — 51B of which is an N-gram embedding table — and 6B active per token**. Against Qwen3.7-Plus it cuts both training and inference cost substantially (training takes roughly 1/9 as much) while holding comparable overall quality. It takes text and images in, and the hosted production variant is served as `qwen3.8-flash` on QwenCloud.

The upgrades span four axes:

- **Attention — GDN + QSA hybrid.** Three of every four layers use Gated DeltaNet, which compresses history into a fixed-size recurrent state; the fourth is global attention running **Qwen Sparse Attention (QSA)**. A lightweight indexer aggregates the sequence into micro-blocks, scores importance at block level, and selects the relevant regions — so the indexing overhead shrinks along with the attention itself. Unlike approaches that reuse indices across layers, QSA compresses independently per layer, which suits an architecture that interleaves GDN and attention. Qwen measures up to 10.2× prefill and 6.6× decode speedups for the QSA attention kernel at 1M tokens.
- **Residual — Gated Residual (GR).** The single residual stream widens into four parallel branches, with an element-wise dynamic gate controlling how much each layer reads from and writes back to each branch. Qwen reports one branch naturally becoming a long-range bus. The gate also suppresses activation outliers, and the residual state can be held in FP8.
- **Embedding — N-gram Embedding.** Lookups keyed on the local context (current token plus a few preceding ones) rather than a single token, adding 51B parameters at almost no extra per-token compute. Because lookup addresses are known in advance, the table can live in host memory and be prefetched asynchronously alongside model compute. The final model uses a single such layer near the start of the network.
- **Optimization — Muon.** Muon for the genuine 2-D linear maps (attention, GDN and MoE expert weights), AdamW for embeddings, the MoE router and GR's low-rank parameters, with fused QKV / SwiGLU / GDN projections split before orthogonalization. The scaling law was refit for the new architecture, and batch-size warmup was dropped — it cost 18.8% more optimizer steps without improving the result.

Carried over from Qwen3-Next and refined through the Qwen3.5–Qwen3.8 series: an ultra-sparse MoE (large expert pool, few routed experts per token plus one shared expert) with global load balancing; a **multi-step-trained MTP module**, whose own full-attention layers are QSA as well, which is what keeps speculative acceptance high in practice; and the training-stability set of zero-centered RMSNorm with weight decay on norm weights, attention output gating, and normalized MoE router initialization.

**Context length:** 262,144 native, extensible to 1,000,000 tokens with YaRN. **License:** see [the model card's LICENSE](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE).

**Recommended generation:** Qwen publishes a preset per mode. For thinking mode use `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`; for instruct (non-thinking) mode use `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`. The checkpoint's `generation_config.json` already ships the thinking preset (`temperature=1.0`, `top_k=20`, `top_p=0.95`), so leaving `temperature` / `top_p` unset is right for thinking mode — but it does not match the instruct preset, so set those values explicitly when you run with `enable_thinking: false`.

Each precision is its own repository:

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "18%"}} />
    <col style={{width: "44%"}} />
    <col style={{width: "38%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Precision</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Repository</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Where it runs</th>
    </tr>
  </thead>
  <tbody>
    <tr style={{background: "rgba(255,255,255,0.02)"}}>
      <td style={{padding: "9px 12px"}}><strong>BF16</strong></td>
      <td style={{padding: "9px 12px"}}><a href="https://huggingface.co/Qwen/Qwen3.8-Flash-Next">Qwen/Qwen3.8-Flash-Next</a></td>
      <td style={{padding: "9px 12px"}}>H200, B200, B300, GB300, MI350X, MI355X</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong>FP8</strong></td>
      <td style={{padding: "9px 12px"}}><a href="https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8">Qwen/Qwen3.8-Flash-Next-FP8</a></td>
      <td style={{padding: "9px 12px"}}>H200, B200, B300, GB300, MI350X, MI355X</td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.02)"}}>
      <td style={{padding: "9px 12px"}}><strong>NVFP4 (RDXA)</strong></td>
      <td style={{padding: "9px 12px"}}><a href="https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4">RadixArk/Qwen3.8-Flash-Next-NVFP4</a></td>
      <td style={{padding: "9px 12px"}}>B200, B300, GB300, RTX PRO 6000, 1x or 2x DGX Spark (Blackwell only)</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong>NVFP4 (NVDA)</strong></td>
      <td style={{padding: "9px 12px"}}><a href="https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4">nvidia/Qwen3.8-Flash-Next-NVFP4</a> (ModelOpt MIXED_PRECISION)</td>
      <td style={{padding: "9px 12px"}}>RTX PRO 6000, 1x or 2x DGX Spark (needs <a href="https://github.com/sgl-project/sglang/pull/38121">#38121</a>: the <code>dev-qwen38-next-local</code> image or the Python install path)</td>
    </tr>
    <tr style={{background: "rgba(255,255,255,0.02)"}}>
      <td style={{padding: "9px 12px"}}><strong>MXFP4</strong></td>
      <td style={{padding: "9px 12px"}}><a href="https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8">amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8</a> (AMD Quark: MXFP4 experts, FP8 attention, FP8 N-gram table)</td>
      <td style={{padding: "9px 12px"}}>MI355X, one GPU (TP1); the <code>lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261202</code> image</td>
    </tr>
  </tbody>
</table>

**Resources:** [Qwen's announcement](https://qwen.ai/blog?id=qwen3.8-flash-next).

## 2. Advanced Usage

<Note>
The `model` argument in the examples below is the BF16 repo id. Every precision is a **separate repo**, so `model` has to be the checkpoint the server was actually launched with — `…-Flash-Next-FP8` or `…-Flash-Next-NVFP4`. The Deploy panel's cURL snippet always shows the right id for the cell you have selected.
</Note>

### 2.1 Reasoning

Qwen3.8-Flash-Next **thinks by default**, but thinking can be turned off: set `"chat_template_kwargs": {"enable_thinking": false}` per request, or `--default-chat-template-kwargs '{"enable_thinking": false}'` server-wide. The template then pre-fills an empty `<think></think>` block, so generation starts directly at the answer.

`--reasoning-parser auto` (toggle **Reasoning Parser** in the **Parsers** card of the [Playground above](#playground)) picks the matching parser from the chat template and splits the thinking into `reasoning_content`. Depth is requested with `reasoning_effort`: `xhigh` (the default), `medium`, or `low` — other values are rejected, and it has no effect while thinking is disabled. Thinking blocks are preserved by default (`preserve_thinking: true`); set `"chat_template_kwargs": {"preserve_thinking": false}` to keep only the latest turn's.

<Accordion title="Reasoning Example (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="Qwen/Qwen3.8-Flash-Next",
    messages=[{"role": "user", "content": "What is 15% of 240?"}],
    reasoning_effort="xhigh",  # xhigh (default) | medium | low
)
msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Answer:", msg.content)
```

</Accordion>

<Accordion title="Example Output">

```text Output
Reasoning: We need answer simple arithmetic. Need compute 15% of 240. 0.15*240 = 36. Could show brief. Final concise.
Answer: 15% of 240 is **36**.
```

</Accordion>

### 2.2 Tool Calling

Add `--tool-call-parser auto` (toggle **Tool Call Parser** in the **Parsers** card of the [Playground above](#playground)) to surface structured tool calls via `message.tool_calls`. As with the reasoning parser, SGLang resolves the concrete detector from the chat template at startup. No Deploy cell sets it, so this is an opt-in: add the flag to the generated command, or flip the chip in the Playground.

With thinking on (the default), a generation that stops inside the reasoning block — for example at the `max_tokens` cap — leaves `content` empty and puts the partial reasoning in `reasoning_content`; with `enable_thinking: false` the answer lands in `content` directly. Print both so a bare `None` doesn't mislead you.

<Accordion title="Tool Calling Example (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "The city name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["location"],
            },
        },
    }
]

resp = client.chat.completions.create(
    model="Qwen/Qwen3.8-Flash-Next",
    messages=[{"role": "user", "content": "What's the weather in Beijing?"}],
    tools=tools,
)
msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Content:", repr(msg.content))
print("Tool calls:", [
    (tc.function.name, tc.function.arguments)
    for tc in (msg.tool_calls or [])
])
```

</Accordion>

<Accordion title="Example Output">

```text Output
Reasoning: The user wants to know the weather in Beijing. I have a tool to get the weather.
Content: ''
Tool calls: [('get_weather', '{"location": "Beijing"}')]
```

</Accordion>
