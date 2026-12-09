---
title: DeepSeek-V4.1
description: "Deploy DeepSeek-V4.1 Flash with SGLang — launch recipes, feature compatibility, and tuning notes for Vera Rubin, GB300, H200, B200, B300, MI355X, RTX PRO 6000, Ascend A3 Series, and Ascend A5 Series."
tag: NEW
modalities: [text]
---

## Deployment

<a id="install" />

<Accordion title="Install SGLang">

For all methods and hardware platforms, see the [official SGLang installation guide](../../../docs/get-started/install). The two paths below match the **Python / Docker** toggle in the command panel.

<Tabs>

<Tab title="Python (pip / uv)">

DeepSeek-V4.1 Flash support has **not shipped in an SGLang release yet**, so a stock `pip install sglang` cannot serve it. Use the preview Docker image below.

</Tab>

<Tab title="Docker">

For how to launch the image, see [Install → Method 3: Using Docker](../../../docs/get-started/install#method-3-using-docker).

**NVIDIA GPUs** — the H200 / B200 / B300 / GB300 cells use `lmsysorg/sglang:latest`. The RTX PRO 6000 cell uses `lmsysorg/sglang:nightly-dev-20261119-6b374a55`, the first nightly that includes [#45261](https://github.com/sgl-project/sglang/pull/45261), which SM120 needs to start this model. The command panel picks the image automatically.

```bash Command
docker pull lmsysorg/sglang:latest

docker run --gpus all \
    --shm-size 32g \
    -p 30000:30000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    --env "HF_TOKEN=<your-hf-token>" \
    --ipc=host \
    lmsysorg/sglang:latest \
    sglang serve <use args below>
```

**AMD GPUs (ROCm)** — AMD uses the daily-updated `lmsysorg/sglang-rocm` images. You can find the latest images on [Docker Hub](https://hub.docker.com/r/lmsysorg/sglang-rocm/tags). We recommend the ROCm 10 version.

```bash Command
docker pull lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111

docker run \
    --device=/dev/kfd --device=/dev/dri \
    --group-add video \
    --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    --shm-size 32g --ipc=host \
    -p 30000:30000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    --env "HF_TOKEN=<your-hf-token>" \
    lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111 \
    sglang serve <use args below>
```

</Tab>

</Tabs>

</Accordion>

Pick your hardware + recipe to generate the launch command:

- **Low-Latency** — fastest reply for a single user. Pick for chat.
- **High-Throughput** — most tokens per second across many users. Best for batch jobs.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config }     from "/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx";

<Deployment config={config} agenticLink="agentic-long-context-deployment" />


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
import { agentx } from "/src/snippets/agentx/deepseek-ai/deepseek-v4_1.jsx";

<AgentX data={agentx} />

## 1. Model Introduction

**DeepSeek-V4.1 Flash** is a sparse-attention Mixture-of-Experts model (`model_type: deepseek_v4.1`) served through SGLang's `dsv4` backend: 40 decoder layers, 384 routed experts at top-6 plus one shared expert, fp8 dense weights at a 32-wide `ue8m0` block scale with fp4 routed experts. It also carries **DSpark**, its own three-stage speculative draft, which the Low-Latency recipe turns on.

**Architecture.** Every layer keeps one 512-wide KV latent per position and uses it as both key and value for all 64 query heads, with no separate value projection. Each layer reads two stores that behave oppositely: **compressed latents**, produced only at source layers and shared forward, collapsing 2 positions into 1 in layers 2–19 and 1-to-1 from layer 20 on; and a **128-position sliding window**, recomputed per layer from that layer's own activations, so it can never be shared but also never grows with context. Consumers address a source's cache by plain `loc // ratio` arithmetic with no mapping table, so compressed state lives and dies with the full prefix for free. The residual stream is four parallel copies mixed by a per-token doubly stochastic matrix; each sublayer's mixing coefficients are consumed by the *next* sublayer, which lets that projection overlap the main GEMMs.

**Sparse retrieval.** KV source layers and index source layers are different lists — four of the former, eight of the latter. The four extra index layers produce no keys at all; they re-score layer 20's keys with their own query, so retrieval decisions are made twice as often as keys are stored. Each retrieving layer picks a top-512 candidate set.

**Engram.** An additive n-gram hash memory at two layers. Token ids are normalized *before* hashing, so `" The"`, `"the"` and `"THE"` cannot fork into separate rows. Its two fp8 tables are the largest single block of weight in the checkpoint, and by default they load row-sharded across the TP group in GPU memory, which costs a collective per engram layer. `--engram-config` chooses where they live: `'{"placement": "cpu"}'` moves them to host memory, one huge-page-backed shard per rank, so the freed HBM goes to the KV pool, at the cost of host RAM and a longer load; `'{"lookup": "peer_read"}'` keeps them on the GPUs and reads each row from the GPU that holds it, with no collective. Output is bitwise unchanged either way; see [Engram tables](/docs/advanced_features/engram) for the trade-offs and the deprecated environment variables this replaces.

**SWA bounded replay.** Decoder SWA bounded replay runs the early layers over the whole extend and the late layers over only each request’s last 128 tokens, sharing late-layer KV from source layer 20. It defaults on for supported CUDA/HIP configurations without context parallelism, including both PD roles on CUDA. Encoder SWA replay can be combined with decoder replay, subject to encoder-specific validation. Eager and breakable prefill are supported; full prefill graphs keep it disabled. With DP attention, automatic enablement requires attention TP 1 and the `none` or `megamoe` MoE backend on CUDA, or `none` on HIP. Use `--enable-decoder-swa-bounded-replay` to explicitly enable replay, subject to compatibility validation. Bounded replay is not numerically equivalent to full prefill. A request for prompt logprobs or for every hidden state runs its whole prompt through the late layers with full sliding windows; other requests, including their output-token logprobs, use the bounded computation. Use `--no-enable-decoder-swa-bounded-replay` to retain full prefill, for example for RL rollouts whose logprobs must match the trainer.

**Kernels.** At decode token counts these kernels are launch-bound rather than bandwidth-bound, so the work is fusion and overlap: the compressor projection, ratio-2 pooling, RoPE with fp4 quantization and indexer packing, paged fp4 indexer scoring with top-k resolved straight to cache addresses, and the mHC statistics and Sinkhorn — with compression, indexing and mHC overlapped against attention and FFN on dedicated streams. All of it is selected automatically; the environment switches it once sat behind were removed, so there is nothing to turn on. One caveat outranks the fusions: **output is not bitwise stable across batch composition today** — two default kernels are shape-guarded to a single token — and `--enable-deterministic-inference` is refused on this backend.

**Recommended generation:** reasoning evaluations were run at `temperature=1.0`, `top_p=0.95` with reasoning effort `max` (informational — do not hardcode these in application code).

**Resources:** [HuggingFace](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash).

## 2. Configuration Tips

### Do not override the backends

`--attention-backend`, `--moe-runner-backend` and `--fp8-gemm-backend` are selected automatically from the model, hardware, forward mode and shape. On GB300 they resolve to `dsv4` / `flashinfer_mxfp4` / `flashinfer_cutedsl`. Confirm them in the startup log rather than passing them. On gfx950 the MI355X recipes pin `--fp8-gemm-backend aiter` and leave the other two to resolve. The RTX PRO 6000 recipe pins `--fp8-gemm-backend flashinfer_cutlass`, which is faster there than the automatic choice; see [RTX PRO 6000 (SM120)](#rtx-pro-6000-sm120).

Overriding them is the most common cause of a disappointing measurement: it leaves the 32-wide ue8m0 blocks on the Triton `_w8a8_block_fp8_matmul` fallback, which dominates the decode step and costs most of the model's bs=1 throughput. If your decode rate looks like a small fraction of what you expected, check the resolved backends first.

### RTX PRO 6000 (SM120)

The RTX PRO 6000 cell serves the 1017 checkpoint on eight 96 GB cards with TP8 and EP8. The cards are connected over PCIe only, without NVLink. The base Flash checkpoint has not been run on this hardware.

- **Image.** Use a build that includes [#45261](https://github.com/sgl-project/sglang/pull/45261). Without it, SM120 fails at startup with a DeepGEMM `t.is_cuda()` assertion unless `--enable-deepseek-v4-fp4-indexer` is passed, and at the default 1M context decode graph capture then runs out of memory.
- **Memory.** The engram tables live on the host, one copy per node. With `--context-length 262144` and `--mem-fraction-static 0.70`, the DSpark decode graphs capture up to batch 128.
- **NCCL.** `NCCL_P2P_LEVEL=SYS` lets NCCL use PCIe peer-to-peer between GPUs on different CPU sockets.
- **FP8 GEMM backend.** The cell pins `--fp8-gemm-backend flashinfer_cutlass`. With the backend left to automatic selection, output throughput at random 1K in / 1K out was 17% lower at 32 concurrent requests (2,142 against 2,592 tokens/s) and 18% lower at 128 (3,491 against 4,271), and single-request decode was 31 to 44% slower.
- **Measured** on 8x RTX PRO 6000 Blackwell Server Edition with this cell: sgl-eval GSM8K 96.59% (1,319 questions, thinking off, temperature 0); needle retrieval 9/9 at 20K, 60K and 120K prompt tokens; 2,592 and 4,271 output tokens/s at 32 and 128 concurrent requests (random 1K in / 1K out); single-request decode of 512 tokens at 160 to 303 tokens/s for 20K to 120K prompt tokens.

`--tp 8 --ep-size 8` with no other flags also starts on this image, at the default 1M context, but it decodes a single request at about 34 tokens/s, against 160 to 303 with this cell. `--tp 8` alone does not load: the MXFP4 MoE runner needs the per-partition intermediate size to be a multiple of 128, and at TP8 without EP it is 288.

## 3. Advanced Usage

### 3.1 Reasoning

Enable the reasoning parser — `--reasoning-parser auto` resolves to `deepseek-v41` (toggle **Reasoning Parser** in the **Parsers** card of the [Playground above](#playground)) to separate thinking from the final answer. The parser puts the thinking block in `reasoning_content` and the answer in `content`; without it both arrive concatenated in `content`.

The parser can only split a thinking block the model actually produced, and **thinking is off by default** (`SGLANG_DEFAULT_THINKING=false`). Sending `reasoning_effort` turns it on: any value other than `none` also switches `chat_template_kwargs.thinking` on for you. A request that carries neither comes back with an empty `reasoning_content` however the parser is configured.

<Accordion title="Reasoning Example (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=[{"role": "user", "content": "What is 15% of 240?"}],
    reasoning_effort="high",
)
msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Answer:", msg.content)
```

</Accordion>

On the request, `reasoning_effort` accepts the tiers `low` (50), `high` (75), `xhigh` (75), and `max` (100), or a float in `[0.0, 0.99]` that maps onto the model's 1–100 budget. An integer budget is reachable only through `chat_template_kwargs.reasoning_effort`, and that route does not switch thinking on by itself — pair it with `chat_template_kwargs.thinking`. `none` turns thinking off. The remaining OpenAI tiers, which have no V4.1 counterpart (`minimal`, `medium`), log a warning and fall back to the server-side default rather than erroring; that default is `high` (75), and `SGLANG_DSV41_REASONING_EFFORT` overrides it.

### 3.2 Tool Calling

Enable the tool-call parser — `--tool-call-parser auto` resolves to `deepseekv41` (toggle **Tool Call Parser** in the **Parsers** card of the [Playground above](#playground)) to surface structured tool calls via `message.tool_calls`. DeepSeek-V4.1 uses spaced DSML tool tags, which the stock DeepSeek-V4 detector does not parse — the `deepseekv41` detector is required.

<Accordion title="Tool Calling Example (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
    },
}]

resp = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=[{"role": "user", "content": "What's the weather in Beijing?"}],
    tools=tools,
    reasoning_effort="high",
)
choice = resp.choices[0]
print("finish_reason:", choice.finish_reason)
print("tool_calls:", choice.message.tool_calls)
print("reasoning:", getattr(choice.message, "reasoning_content", None))
```

</Accordion>

A successful call returns `finish_reason: "tool_calls"` with a single `get_weather` entry whose arguments carry the requested location. If you see the raw DSML markup in `content` instead, the parser flag is missing.

### 3.3 Speculative Decoding (DSpark)

DSpark is DeepSeek-V4.1 Flash's own bundled draft — there is no EAGLE or MTP path for this model, and no `--speculative-num-steps` knob (the draft-token count is resolved from the checkpoint). Turn it on with `--speculative-algorithm DSPARK --speculative-dspark-block-size 5`, which is what the Low-Latency cells do.

What to expect:

- A DSpark step costs meaningfully more than a plain decode step, so the win at bs=1 is roughly the accept length divided by that fixed step cost. It is a real speed-up on interactive workloads, but not proportional to the number of draft tokens.
- Acceptance is strongly workload-dependent — highest on maths and code, lower on open-ended chat, lower still on agentic traces. Size your expectations from the workload you actually run, and measure it rather than assuming.
- The step cost does not move with accept length or with the draft block size, so tuning `--speculative-dspark-block-size` will not buy throughput. This is also why the High-Throughput recipe turns speculation off: at large batch the fixed step cost stops paying for itself.

### 3.4 PD Disaggregation

Prefill/decode disaggregation is validated token-identical against a single server across 32 greedy prompts, with GSM8K matching through the router. Use the **PD Disaggregation** card in the Playground to generate the prefill role, the decode role and the router command.

Both roles run MegaAttention (`--dsv4-attn-backend flashmla_mega`) by default on SM100/SM103, whatever their attention TP size. Prefill and decode must store KV in the same layout, so they must agree on `--dsv4-attn-backend` and `SGLANG_DSV4_KV_LAYOUT`; a decode server paired with a prefill whose layout differs fails its first request with a `KV layout mismatch` error. A decode on a GPU other than SM100/SM103 therefore needs `--dsv4-attn-backend flashmla` on the prefill too.

One deployment note: Mooncake needs the RDMA fabric visible inside the container, so launch with `--device /dev/infiniband:/dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1`. Without it Mooncake selects its NVLink transport, which only serves buffers from its own allocator and fails with `Requested address ... not found`. If you hit that, force TCP with `MOONCAKE_PROTOCOL=tcp` and `MC_FORCE_TCP=1` — the Playground's Mooncake option sets both.

PD runs with DSpark: on a DSpark recipe both Playground roles keep the speculative flags, and the prefill and decode servers must both pass them. The server accepts this with Mooncake or NIXL transfer, static verification (`SGLANG_RAGGED_VERIFY_MODE`, `static` by default), and no context parallelism on decode (CP=1, DCP=1); it rejects any other combination at startup.

### 3.5 HiCache (Hierarchical KV Caching)

HiCache extends RadixAttention with a hierarchy of KV cache tiers, significantly expanding effective context capacity for long-context and multi-turn scenarios.

To enable HiCache, open the **HiCache** card in the [Playground above](#playground) and flip **Enable**: the Playground emits `--enable-hierarchical-cache` on top of the recipe's flags, and cold KV pages spill to CPU pinned memory (L2, GPU + CPU) instead of being dropped from the GPU pool. The host pool is sized by ratio (`--hicache-ratio 2`), not by a fixed `--hicache-size`.

The Write policy knob controls the GPU → CPU write and defaults to `write_through` (the upstream default): every page is mirrored to the CPU tier as it is written. `write_through_selective` backs up only hot data and `write_back` defers the copy to eviction, trading cache freshness for host-side I/O.

The card is not offered on MI355X: hierarchical cache has not been validated on ROCm for this model yet.

Only the L2 tier is exposed here. For the storage (L3) tier and the canonical flag set, see the [HiCache best-practices recipe](../../../docs/advanced_features/hicache_best_practices) and the [HiCache documentation](../../../docs/advanced_features/hicache).

### 3.6 Agentic Long-Context on MI355X (FP4, DSpark)

Agentic replay is a different workload: long-context prompts, multi-turn sessions that reuse their own prefix across turns, and subagent branches that fan out within one session. Concurrency below counts live sessions, not requests. Every command keeps the engram tables on the host, and none adds a HiCache tier. The sessions fit the device pool.

TP2 covers concurrency 1 to 32 and TP4 covers 1 to 16; at 32 and 64 the same two GPUs also run DP attention with TP MoE.

**TP2, concurrency 1–32, or TP4, concurrency 1–16:**

- TP2 raises `--mem-fraction-static` from concurrency 16 and continues through 32; TP4 stops at 16 and holds 0.70, with a quarter of the checkpoint per rank leaving room to spare.
- A longer `--prefill-decode-interval` runs more decode rounds between prefill batches, trading TTFT for P90 inter-token latency.
- Up to concurrency 8 it pairs with `--schedule-policy lpm`, which admits the requests with the longest cached prefix first.
- TP4 concurrency 1 and TP2 concurrency 4, 16 and 32 cap `--max-running-requests` below the session count. Sessions past the cap queue instead of joining the decode batch, which keeps each token stream at small-batch speed and lifts P90 interactivity at the cost of TTFT.
- These points set `--enable-amd-monokernel`. Do not set `SGLANG_HIP_DSV41_INDEX_K_PAGE8`: the monokernel refuses that layout.

The braced values in the command follow concurrency:

| Concurrency | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| `--max-running-requests`, TP2 | 2 | 4 | 1 | 16 | 4 | 8 |
| `--max-running-requests`, TP4 | 1 | 4 | 8 | 16 | 32 | — |
| `--swa-prefix-tails` | 128 | 128 | 256 | 512 | 1024 | 2048 |
| `--prefill-decode-interval` | 192 | 192 | 192 | 192 | 96 | 8 |
| `--schedule-policy` | lpm | lpm | lpm | lpm | fcfs | fcfs |
| `--mem-fraction-static`, TP2 | 0.70 | 0.70 | 0.70 | 0.70 | 0.80 | 0.80 |
| `--mem-fraction-static`, TP4 | 0.70 | 0.70 | 0.70 | 0.70 | 0.70 | — |

```bash Command
SGLANG_DEFAULT_THINKING=1 \
SGLANG_DSV41_REASONING_EFFORT=high \
SGLANG_USE_AITER=1 \
SGLANG_USE_ROCM700A=0 \
TORCH_BLAS_PREFER_HIPBLASLT=1 \
TRITON_HIP_USE_ASYNC_COPY=0 \
ROCM_QUICK_REDUCE_QUANTIZATION=INT8 \
SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true \
SGLANG_HIP_FP4_INDEXER_ROWGROUP=1 \
HSA_NO_SCRATCH_RECLAIM=0 \
GPU_MAX_HW_QUEUES=2 \
sglang serve \
  --model-path deepseek-ai/DeepSeek-V4.1-Flash \
  --trust-remote-code \
  --engram-config '{"placement": "cpu"}' \
  --tp {2 or 4} \
  --ep-size 1 \
  --speculative-algorithm DSPARK \
  --speculative-dspark-block-size 5 \
  --enable-amd-monokernel \
  --enforce-shared-experts-fusion \
  --fp8-gemm-backend aiter \
  --enable-decoder-swa-bounded-replay \
  --cuda-graph-backend-prefill disabled \
  --mem-fraction-static {mem-fraction-static} \
  --chunked-prefill-size 16384 \
  --prefill-decode-interval {prefill-decode-interval} \
  --schedule-policy {schedule-policy} \
  --swa-prefix-tails {swa-prefix-tails} \
  --max-running-requests {max-running-requests} \
  --cuda-graph-max-bs-decode 64 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --watchdog-timeout 3600
```

**TP2, concurrency 32:** the command above with the concurrency-32 column, plus `--tokenizer-backend fastokens`. Eight running requests with five drafts each give 48 rows, which fit the monokernel launch.

**DP2, concurrency 32–64:** two DP attention ranks, one per GPU, with the MoE still tensor parallel across both. The braced values follow concurrency:

| Concurrency | 32 | 64 |
|---|---|---|
| `--mem-fraction-static` | 0.80 | 0.85 |
| `--prefill-decode-interval` | 32 | 16 |
| `--swa-prefix-tails` | 2048 | 4096 |

```bash Command
SGLANG_DEFAULT_THINKING=1 \
SGLANG_DSV41_REASONING_EFFORT=high \
SGLANG_USE_AITER=1 \
SGLANG_USE_ROCM700A=0 \
TORCH_BLAS_PREFER_HIPBLASLT=1 \
TRITON_HIP_USE_ASYNC_COPY=0 \
ROCM_QUICK_REDUCE_QUANTIZATION=INT8 \
SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true \
SGLANG_HIP_FP4_INDEXER_ROWGROUP=1 \
SGLANG_HIP_DSV41_INDEX_K_PAGE8=1 \
HSA_NO_SCRATCH_RECLAIM=0 \
GPU_MAX_HW_QUEUES=5 \
SGLANG_SHARED_EXPERT_TP1=1 \
SGLANG_DP_USE_GATHERV=1 \
SGLANG_DP_USE_REDUCE_SCATTER=1 \
SGLANG_AITER_CAPTURE_COPY_IN=1 \
sglang serve \
  --model-path deepseek-ai/DeepSeek-V4.1-Flash \
  --trust-remote-code \
  --engram-config '{"placement": "cpu"}' \
  --tp 2 \
  --attn-dp-size 2 \
  --ep-size 1 \
  --enable-dp-lm-head \
  --enable-prefill-delayer \
  --enable-dp-attention-local-control-broadcast \
  --tokenizer-worker-num 2 \
  --prefill-delayer-token-usage-low-watermark 0.7 \
  --load-balance-method total_requests \
  --speculative-algorithm DSPARK \
  --speculative-dspark-block-size 5 \
  --enforce-shared-experts-fusion \
  --fp8-gemm-backend aiter \
  --enable-decoder-swa-bounded-replay \
  --cuda-graph-backend-prefill disabled \
  --mem-fraction-static {mem-fraction-static} \
  --chunked-prefill-size 32768 \
  --prefill-decode-interval {prefill-decode-interval} \
  --swa-prefix-tails {swa-prefix-tails} \
  --max-running-requests 64 \
  --cuda-graph-max-bs-decode 64 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --watchdog-timeout 3600
```

Front the server with `sgl-router --policy cache_aware --dp-aware`, so a multi-turn session lands on the DP rank already holding its prefix. The router learns prefixes only from the server's KV events, so add `--kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5557"}' --load-publish-endpoint auto` to the server; each DP rank publishes on its own port from 5557.

**DP attention, concurrency 128–256:** the DP2 command above, run on two GPUs or, with EP4, on four. A longer `--prefill-decode-interval` with `--schedule-policy shortest-prefill-first` limits how often a prefill on one rank stalls decode on every rank. The engram tables keep one host copy per node, and with EP, `SGLANG_DP_SHARED_EXPERT_LOCAL=1` runs the shared expert on each rank's local rows before the DP gather. Start from the DP2 command and change:

| Deployment | DP2, c128 | DP2 + EP2, c128 | DP4 + EP4, c128 | DP4 + EP4, c256 |
|---|---|---|---|---|
| `--tp`, `--attn-dp-size` | 2 | 2 | 4 | 4 |
| `--ep-size` | 1 | 2 | 4 | 4 |
| `SGLANG_DP_SHARED_EXPERT_LOCAL` | unset | 1 | 1 | 1 |
| `--prefill-decode-interval` | 24 | 32 | 32 | 40 |
| `--chunked-prefill-size` | 32768 | 32768 | 32768 | 65536 |
| `--max-running-requests` | 128 | 128 | 128 | 256 |
| `--cuda-graph-max-bs-decode` | 64 | 64 | 64 | 128 |
| `--prefill-delayer-token-usage-low-watermark` | 0.7 | 0.7 | 0.7 | 0.85 |

In every column, also set `--mem-fraction-static 0.85`, `--swa-prefix-tails 4096`, `--schedule-policy shortest-prefill-first` and `--engram-config '{"placement": "cpu", "replication": "per_node"}'`, and front the server with the same router.

### 3.7 Mega-mHC Prefill on MI355X

Mega-mHC is an experimental, opt-in prefill path for the model's
manifold-constrained hyper-connections. On MI355X (`gfx950`), enable it with:

```bash
SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=1 \
sglang serve \
  --model-path deepseek-ai/DeepSeek-V4.1-Flash \
  <other arguments>
```

This path applies only to the model's `hc_mult=4`, hidden-size-5120
configuration and is not used with context-parallel prefill. It returns the
normalized activation in BF16; the following projection performs its existing
activation quantization. Leave the variable unset to retain the default fused
HIP mHC boundary.

Mega-mHC replaces the fused HIP mHC boundary on prefill steps only. Decode and
verify steps keep the fused boundary, with or without `--enable-amd-monokernel`.
