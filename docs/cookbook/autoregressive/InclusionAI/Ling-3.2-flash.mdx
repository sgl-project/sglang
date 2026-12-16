---
title: Ling-3.2-flash
description: "Deploy Ling-3.2-flash with SGLang — FP8 hybrid KDA + MLA MoE vision-language model with image and video input, built-in MTP, and a separate DSpark draft, on NVIDIA H200 and GB300 GPUs."
tag: NEW
modalities: [text]
capabilities: [vlm, mllm, video-understanding, moe, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-modality?tag=mllm">MLLM</a><a href="/cookbook/browse/by-modality?tag=video-understanding">Video Understanding</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

## Deployment

<a id="install" />

<Accordion title="Install SGLang and prepare the checkpoints">

Use the Ling-3.2-flash image, built from the model-support pull request [#52593](https://github.com/sgl-project/sglang/pull/52593) with the chat-template detection from [#55910](https://github.com/sgl-project/sglang/pull/55910):

```bash Command
docker pull lmsysorg/sglang:ling-3.2-flash
```

Select **Docker** in the command panel to launch the image on the host. The **Python** command runs inside a container started from the same image. See [Install with Docker](/docs/get-started/install#method-3-using-docker) for host setup. The image is published for `linux/amd64` and `linux/arm64` (GB300) and ships FlashInfer 0.7.6.post1.

The accuracy and speed results on this page were measured from source installs of earlier commits of the same two pull requests. The image itself passed import and version checks on both architectures; it has not yet been run on GPUs with the model weights.

The target and the DSpark draft are separate Hugging Face repositories:

- Target: `inclusionAI/Ling-3.2-flash`
- DSpark draft, used only by **Spec Decode → DSpark**: `inclusionAI/Ling-3.2-flash-dspark`

</Accordion>

Pick your hardware to generate the launch command. Each GPU has one tensor-parallel layout: TP8 on H200, B200, H20-3e, H100, H800 and the AMD GPUs, and TP4 on GB300.

- **Spec Decode → Off** — the default. Standard decoding.
- **Spec Decode → MTP (NEXTN)** — speculative decoding with the MTP layer built into the checkpoint, on the same layout. It raised output throughput over standard decoding on both GPUs; see [MTP (NEXTN)](#mtp-nextn).
- **Spec Decode → DSpark** — speculative decoding with the separate DSpark draft checkpoint, on H200 and GB300. It had the highest output throughput of the three on both GPUs; see [DSpark](#dspark).

The GB300 and H200 recipes ran on the model weights in all three decoding modes: full 1319-question GSM8K twice, text, reasoning, tool-call, structured-output, image and video probes, prefix-cache replay, and speed benchmarks. The limits found in those runs are listed under [Configuration tips](#2-configuration-tips). The other GPUs reuse the H200 recipe or a Ling-3.1-flash recipe and have not been run.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config } from "/src/snippets/configs/inclusionAI/ling-3.2-flash.jsx";
import { benchmarks } from "/src/snippets/configs/inclusionAI/ling-3.2-flash-benchmarks.jsx";

<Deployment config={config} benchmarks={benchmarks} />

## Playground

The Playground changes the parallelism and MoE backend of the selected recipe, or adds **FA3 DCP=2** to a Hopper standard-decoding recipe, and shows the command diff. Apart from FA3 DCP=2 on H200 (see [FA3 DCP=2](#fa3-dcp=2)), commands it changes are not verified. DCP cannot be combined with speculative decoding.

import { Playground } from "/src/snippets/_playground.jsx";

<Playground config={config} />

## 1. Model introduction

[Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash) is a natively multimodal Mixture-of-Experts model (`BailingMoeV3VLForConditionalGeneration`). It is the larger sibling of [Ling-3.2-air](/cookbook/autoregressive/InclusionAI/Ling-3.2-air), and its language model uses the [Ling-3.1-flash](/cookbook/autoregressive/InclusionAI/Ling-3.1-flash) spine.

- **Language model:** 72 layers that combine Kimi Delta Attention (KDA) with Multi-head Latent Attention (MLA), and 512 routed experts plus a shared expert. One MTP layer is included for speculative decoding.
- **Vision:** a 27-layer vision encoder with 16-pixel patches and 2×2 spatial merging feeds image and video tokens to the language model through a linear projector. Positions use three-axis M-RoPE.
- **Precision:** language-model weights are FP8 E4M3 in 128×128 blocks; the vision encoder and projector stay in BF16. The checkpoint is about 575 GB in 54 shards.
- **DSpark draft:** the separate [DSpark checkpoint](https://huggingface.co/inclusionAI/Ling-3.2-flash-dspark) holds three BF16 MLA/MoE draft layers, about 49 GB, described by `dspark_config.json`.
- **Context:** 262,144 tokens in the checkpoint configuration. The measured recipes serve 131,072.
- **Capabilities:** image, multi-image and video input; reasoning, on by default; structured tool calling and JSON-schema output.

**Checkpoints:** [target](https://huggingface.co/inclusionAI/Ling-3.2-flash), [DSpark draft](https://huggingface.co/inclusionAI/Ling-3.2-flash-dspark). **License:** MIT.

**Generation defaults:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, from the checkpoint's `generation_config.json`. SGLang applies them to requests that do not set these fields.

## 2. Configuration tips

### Coverage

<table style={{width: "100%", borderCollapse: "collapse", fontSize: "14px"}}>
  <colgroup>
    <col style={{width: "28%"}} />
    <col style={{width: "22%"}} />
    <col style={{width: "50%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.35)"}}>
      <th style={{textAlign: "left", padding: "6px 8px"}}>Hardware</th>
      <th style={{textAlign: "left", padding: "6px 8px"}}>Layout</th>
      <th style={{textAlign: "left", padding: "6px 8px"}}>Status</th>
    </tr>
  </thead>
  <tbody>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>4× GB300</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>TP4</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>Verified: standard decoding, MTP and DSpark</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>8× H200</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>TP8</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>Verified: standard decoding, MTP and DSpark. FA3 DCP=2 passed full GSM8K twice; its speed was not measured. HiCache was run with a limitation; see [HiCache](#hicache)</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>8× B200 or H20-3e</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>TP8</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>Not verified; the H200 recipe</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>8× H100 or H800</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>TP8</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>Not verified; the H200 TP8 layout. The FP8 weights leave little KV-cache memory on 8 × 80 GB.</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>8× MI300X, MI325X, MI350X or MI355X</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>TP8 + EP8, AITER</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>Not verified; the Ling-3.1-flash AITER recipe, standard decoding only. The image targets NVIDIA GPUs.</td>
    </tr>
    <tr>
      <td style={{textAlign: "left", padding: "6px 8px"}}>Multi-node, PP, PD disaggregation, HiCache on GB300, a 262,144-token or longer context, quantized DSpark</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>—</td>
      <td style={{textAlign: "left", padding: "6px 8px"}}>Not covered: no recipe has been run.</td>
    </tr>
  </tbody>
</table>

### Parallelism and memory

- The recipes use tensor parallelism only and leave the MoE backends and the context length at their defaults. The GSM8K and benchmark runs on this page were taken with `--moe-runner-backend triton --moe-a2a-backend none --context-length 131072` added.
- On GB300 the recipes add `--bf16-gemm-backend torch`. Without it, SGLang's automatic BF16 GEMM choice on this GPU selects a kernel path that was not run for this model.
- Standard decoding uses `--mem-fraction-static 0.85`; the MTP and DSpark options lower it to `0.8` to leave room for the draft.
- On GB300 at TP4, each GPU held 133.2 GB of target weights, and DSpark added about 11.5 GB for the draft. The KV pool held 5,451,030 tokens with standard decoding, 4,600,064 with MTP and 3,108,702 with DSpark. On H200 at TP8 the pool held 2,735,938 tokens with standard decoding, 2,306,770 with MTP and 1,551,407 with DSpark.
- The H200 and GB300 runs used FlashInfer 0.7.6.post1. FlashInfer 0.7.4 fails SGLang's minimum-version check at startup.
- `--trust-remote-code` lets SGLang load the model config and multimodal processor that the checkpoint declares through `auto_map`.
- `--reasoning-parser auto --tool-call-parser auto` both resolve to `ling3` from the chat template. Reasoning is returned in `message.reasoning_content`, and tool calls in `message.tool_calls`.

### Thinking

The checkpoint's chat template turns thinking on unless a request turns it off. Reasoning is returned in `reasoning_content` and the answer in `content`. To get a direct answer, pass:

```json Request field
"chat_template_kwargs": {"enable_thinking": false}
```

With the OpenAI Python client, pass it as `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`. The accuracy runs and the examples below set `enable_thinking` explicitly, so they do not depend on the template default. Over streaming, on all three GB300 recipes and all three H200 recipes, a request with thinking enabled returned reasoning and then the answer once in `content`, and a request without thinking returned only `content`.

### MTP (NEXTN)

Standard decoding is the default recipe; MTP is an option.

- `--speculative-algorithm NEXTN` loads the draft layer from the same checkpoint; no draft model path is needed. The recipe sets 3 steps, top-k 1 and 4 draft tokens.
- On Blackwell GPUs, SGLang runs the MTP draft on the `trtllm_mla` attention backend with `--page-size 64` unless either is set, so every draft forward runs in a CUDA graph.
- With speculative decoding, SGLang caps concurrent requests at 48 unless `--max-running-requests` is set; the measured recipes use this default. Set it for your target concurrency, within the KV-pool capacity.
- Measured accept length over full GSM8K was 2.66 on GB300 TP4 and 2.68 on H200 TP8, and 2.47 to 2.56 over ShareGPT prompts on both (tokens per verify step, including the target's bonus token).
- Full GSM8K with MTP scored 96.74% twice on GB300, against 96.51% and 96.66% with standard decoding, and 96.82% and 96.74% on H200, against 97.27% and 96.97%. In the first H200 run, 2 of 1,319 responses reached the 65,536-token budget.
- A request that filled the 131,072-token context returned correctly, and so did the requests that followed it, in eight repeated rounds.
- MTP output is not token-identical to standard decoding on image and video prompts. Greedy output matched standard decoding on all six text prompts on both GPUs; the image description differed on both, and on H200 one of two comparisons also differed on the video description. Two standard-decoding launches on H200 differed from each other on the same image prompt. Every differing answer still described the fixture correctly.

MTP and DSpark both had higher output throughput than standard decoding on ShareGPT prompts on both GPUs. MTP's median TTFT at concurrency 1 was higher than standard decoding's. The table is the GB300 measurement.

<table style={{width: "100%", borderCollapse: "collapse", fontSize: "14px"}}>
  <colgroup>
    <col style={{width: "24%"}} />
    <col style={{width: "16%"}} />
    <col style={{width: "20%"}} />
    <col style={{width: "20%"}} />
    <col style={{width: "20%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.35)"}}>
      <th style={{textAlign: "left", padding: "6px 8px"}}>Decoding</th>
      <th style={{textAlign: "right", padding: "6px 8px"}}>Concurrency</th>
      <th style={{textAlign: "right", padding: "6px 8px"}}>Output tok/s</th>
      <th style={{textAlign: "right", padding: "6px 8px"}}>TTFT P50 (ms)</th>
      <th style={{textAlign: "right", padding: "6px 8px"}}>TPOT P50 (ms)</th>
    </tr>
  </thead>
  <tbody>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>Standard</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>1</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>145.5</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>66</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>6.74</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>MTP (NEXTN)</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>1</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>210.5</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>154</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>4.56</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>DSpark</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>1</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>230.8</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>70</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>4.24</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>Standard</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>16</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>965.8</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>316</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>15.84</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>MTP (NEXTN)</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>16</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>1121.6</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>328</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>12.69</td>
    </tr>
    <tr>
      <td style={{textAlign: "left", padding: "6px 8px"}}>DSpark</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>16</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>1190.4</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>217</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>11.86</td>
    </tr>
  </tbody>
</table>

The ShareGPT runs used 4× GB300 at TP4 through the native generate endpoint: 32 prompts per row, temperature 0, 512 output tokens per request with EOS ignored, seed 42, after one warm-up request. Standard decoding ran at memory fraction 0.85, MTP and DSpark at 0.8 with the 48-request cap. The same runs on 8× H200 at TP8:

<table style={{width: "100%", borderCollapse: "collapse", fontSize: "14px"}}>
  <colgroup>
    <col style={{width: "24%"}} />
    <col style={{width: "16%"}} />
    <col style={{width: "20%"}} />
    <col style={{width: "20%"}} />
    <col style={{width: "20%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.35)"}}>
      <th style={{textAlign: "left", padding: "6px 8px"}}>Decoding</th>
      <th style={{textAlign: "right", padding: "6px 8px"}}>Concurrency</th>
      <th style={{textAlign: "right", padding: "6px 8px"}}>Output tok/s</th>
      <th style={{textAlign: "right", padding: "6px 8px"}}>TTFT P50 (ms)</th>
      <th style={{textAlign: "right", padding: "6px 8px"}}>TPOT P50 (ms)</th>
    </tr>
  </thead>
  <tbody>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>Standard</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>1</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>152.1</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>38</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>6.49</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>MTP (NEXTN)</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>1</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>262.3</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>106</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>3.63</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>DSpark</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>1</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>293.9</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>86</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>3.18</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>Standard</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>16</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>1055.0</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>270</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>14.49</td>
    </tr>
    <tr style={{borderBottom: "1px solid rgba(127,127,127,0.2)"}}>
      <td style={{textAlign: "left", padding: "6px 8px"}}>MTP (NEXTN)</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>16</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>1401.6</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>197</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>10.49</td>
    </tr>
    <tr>
      <td style={{textAlign: "left", padding: "6px 8px"}}>DSpark</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>16</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>1445.9</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>177</td>
      <td style={{textAlign: "right", padding: "6px 8px"}}>9.60</td>
    </tr>
  </tbody>
</table>

<Accordion title="ShareGPT benchmark command">

```bash Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --host localhost --port 30000 \
  --model inclusionAI/Ling-3.2-flash \
  --dataset-name sharegpt \
  --sharegpt-output-len 512 \
  --num-prompts 32 --max-concurrency 16 \
  --seed 42 --temperature 0
```

For the concurrency-1 rows, use `--max-concurrency 1`.

</Accordion>

### DSpark

- DSpark needs the matching draft repository. SGLang combines the draft's `dspark_config.json` with a copy of the target config and loads the draft weights unquantized, so no draft quantization flag is needed.
- Measured accept length over full GSM8K was 3.95 on GB300 TP4 and 3.94 to 3.97 on H200 TP8; over ShareGPT prompts it was 3.03 to 3.11, and on short natural-text requests 2.70 to 2.83. Full GSM8K scored 96.74% and 96.59% on GB300, and 96.82% and 96.66% on H200.
- A request that filled the 131,072-token context returned correctly, and so did the requests that followed it, in eight repeated rounds.
- **Compile the top-k sampling kernel before serving.** On a host with an empty FlashInfer JIT cache, the first DSpark request compiles FlashInfer's top-k kernel. That took about 9 minutes on GB300 and about 9.5 minutes on H200, longer than SGLang's default 300-second watchdog, and the server stopped before answering. The measured DSpark results on both GPUs ran after the kernel was built ahead of time, with the same serving flags:

```bash Command
CUDA_VISIBLE_DEVICES='' python3 -c "from flashinfer.jit.topk import gen_topk_module; gen_topk_module().build(need_lock=True)"
```

Run it in the serving environment before the first start. The H200 run also set `FLASHINFER_CUDA_ARCH_LIST=9.0a` for this build.
- DSpark with attention DP or EP is not a recommended recipe.

To check that a draft engages, read the acceptance metrics from the native `/generate` endpoint instead of counting streaming chunks:

```python Python
import requests

body = requests.post(
    "http://localhost:30000/generate",
    json={
        "text": "Explain photosynthesis in 120 words.",
        "sampling_params": {"temperature": 0, "max_new_tokens": 256},
    },
    timeout=600,
).json()
print(body["meta_info"])
```

`meta_info` reports `spec_accept_length` (mean tokens accepted per verification step, including the target's bonus token), `spec_accept_rate` (accepted share of proposed draft tokens), and `spec_verify_ct`. An accept length above 1 shows that draft tokens are being accepted.

### Video input

Video was verified from a local file on both GPUs: the `video_url` is a path the server can read. A base64 `data:` URL for video fails in the checkpoint's video decoder, and remote video URLs were not run. On GB300 the runs set `FORCE_BAILINGNATIVE_VIDEO_READER=decord` in the server environment; on H200 the clip was decoded with `torchcodec`. Images were sent as base64 `data:` URLs. Audio input is not supported.

### FA3 DCP=2

On H200, adding `--dcp-size 2 --attention-backend fa3` to the standard-decoding recipe at `--mem-fraction-static 0.8` passed full GSM8K twice (96.82% and 96.89%, every response ending with a normal stop), the protocol probes, and batch and empty-row checks. SGLang disables prefill CUDA graphs in this mode and keeps decode graphs; the KV pool held 4,673,448 tokens. Its speed was not measured. DCP does not support speculative decoding, and FA3 is unavailable on Blackwell GPUs.

### HiCache

HiCache was run on 8× H200 at TP8 with a Mooncake store (L3) and with host memory only (L2). The storage path works, with one limitation on output parity.

- **What worked:** KV and recurrent-state pages were written to Mooncake, restored after `/flush_cache` and after a full server restart on all eight ranks, and restored for an image request. With host memory only, a prefix evicted from the GPU pool was restored from host memory. Full GSM8K with MTP and Mooncake scored 96.82% (1277 of 1319), every response ending with a normal stop and no request errors.
- **Limitation:** output generated from a restored prefix is not always token-identical to output generated without a cache. Of three greedy text prompts, one matched after restoration and two differed. For the prompt with a full control, the output was identical across a warm GPU-cache hit, a host-memory restore, a Mooncake restore, and a Mooncake restore with MTP, and all four differed from the cold output. So the difference is between cached and uncached prefill, not between cache tiers. Its cause is not established.

The runs used a different base recipe from the other measurements on this page: `--mem-fraction-static 0.8 --page-size 64 --chunked-prefill-size 8192 --context-length 131072`, with default MoE backends. The Mooncake run added:

```bash Command
--enable-hierarchical-cache \
--hicache-storage-backend mooncake \
--hicache-io-backend direct \
--hicache-mem-layout page_first_direct \
--mamba-radix-cache-strategy extra_buffer \
--hicache-storage-prefetch-policy wait_complete \
--hicache-storage-backend-extra-config '{"hicache_storage_pass_prefix_keys":true}' \
--enable-cache-report
```

The Playground's **HiCache → Mooncake** option generates these flags and the Mooncake environment variables, and also sets `--hicache-ratio 2 --hicache-size 0 --hicache-write-policy write_through`, which the measured run left at their defaults. Docker commands switch to host networking so the container can reach the local Mooncake services. The host-memory-only run is not a Playground option.

`--mamba-radix-cache-strategy` replaces the older `--mamba-scheduler-strategy`, which SGLang now rejects. Start the Mooncake services first; the metadata server binds to localhost:

<Accordion title="Mooncake services and environment">

```bash Command
python3 -m mooncake.http_metadata_server --host 127.0.0.1 --port 8290
mooncake_master --port 50171 --metrics_port 9024
mooncake_client --host=127.0.0.1 --port=50172 \
  --master_server_address=127.0.0.1:50171 \
  --metadata_server=http://127.0.0.1:8290/metadata \
  --protocol=tcp --device_names= --global_segment_size=4294967296 \
  --enable_http_server=true --http_port=8291

export MOONCAKE_MASTER=127.0.0.1:50171
export MOONCAKE_PROTOCOL=tcp MC_MS_AUTO_DISC=0 MOONCAKE_DEVICE=""
export MOONCAKE_TE_META_DATA_SERVER=http://127.0.0.1:8290/metadata
export MOONCAKE_GLOBAL_SEGMENT_SIZE=0
```

</Accordion>

The host-memory run used `--enable-hierarchical-cache --hicache-ratio 2 --mamba-radix-cache-strategy extra_buffer --enable-cache-report` with `--max-total-tokens 16384` to force eviction.

### KDA prefill backend

The recipes leave the KDA prefill backend at its default. With `--linear-attn-prefill-backend triton` on GB300, the first of two full GSM8K runs scored 96.44% (1272 correct, one response cut off at the 65,536-token budget) and the second 96.97%, so this fallback is not a verified recipe.

### GSM8K

The accuracy runs enable thinking explicitly. To reproduce the accuracy on the benchmark cards, evaluate all 1,319 questions with the checkpoint's sampling settings and check accuracy, `finish_reason`, truncation, and request errors together:

```bash Command
pip install sgl-eval
sgl-eval run gsm8k \
  --base-url http://localhost:30000/v1 \
  --model inclusionAI/Ling-3.2-flash \
  --num-threads 64 \
  --temperature 1.0 --top-p 0.95 --max-tokens 65536 \
  --thinking --chat-template-kwarg enable_thinking=true
```

## 3. Advanced usage

The examples below use `temperature=0`, `top_p=1` and `seed=0` so the output matches the capture; remove them to use the checkpoint's sampling defaults. The outputs were captured on 4× GB300 at TP4 with standard decoding. The later examples reuse this `client`.

### 3.1 Reasoning

Thinking is on by default; the example sets it explicitly. The `ling3` parser streams reasoning in `delta.reasoning_content` and the answer in `delta.content`.

<Accordion title="Streaming reasoning request (Python)">

```python Python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
stream = client.chat.completions.create(
    model="inclusionAI/Ling-3.2-flash",
    messages=[{"role": "user", "content": "Think through this arithmetic carefully, then output only the integer: (19 * 7 - 49) / 2."}],
    temperature=0,
    max_tokens=4096,
    stream=True,
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
)
reasoning, content, finish_reason = "", "", None
for chunk in stream:
    choice = chunk.choices[0]
    reasoning += getattr(choice.delta, "reasoning_content", None) or ""
    content += choice.delta.content or ""
    finish_reason = choice.finish_reason or finish_reason
print("reasoning_content:", reasoning)
print("content:", content)
print("finish_reason:", finish_reason)
```

</Accordion>

<Accordion title="Example Output">

```text Output
reasoning_content: We need to compute (19 * 7 - 49) / 2.

19 * 7 = 133.
133 - 49 = 84.
84 / 2 = 42.

Output only the integer: 42.
content: 42
finish_reason: stop
```

</Accordion>

### 3.2 Tool calling

The `ling3` tool-call parser returns structured calls in `message.tool_calls`, with `finish_reason` set to `tool_calls`. Keep the complete assistant message when you send the tool result back.

<Accordion title="Tool request (Python)">

```python Python
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}]
response = client.chat.completions.create(
    model="inclusionAI/Ling-3.2-flash",
    messages=[{"role": "user", "content": "Use get_weather for Paris."}],
    tools=tools,
    tool_choice={"type": "function", "function": {"name": "get_weather"}},
    temperature=0,
    top_p=1,
    seed=0,
    max_tokens=512,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
msg = response.choices[0].message
print("content:", repr(msg.content))
print("tool_calls:", [(call.function.name, call.function.arguments) for call in msg.tool_calls])
print("finish_reason:", response.choices[0].finish_reason)
```

</Accordion>

<Accordion title="Example Output">

```text Output
content: ''
tool_calls: [('get_weather', '{"city": "Paris"}')]
finish_reason: tool_calls
```

</Accordion>

### 3.3 Image understanding

Send images as `image_url` content parts. For multi-image input, put several `image_url` parts in one message. The example reads [`example_image.png`](https://github.com/sgl-project/sglang/blob/main/examples/assets/example_image.png) from the SGLang repository and sends it as a base64 `data:` URL.

<Accordion title="Image request (Python)">

```python Python
import base64
from pathlib import Path

image = base64.b64encode(Path("example_image.png").read_bytes()).decode()
response = client.chat.completions.create(
    model="inclusionAI/Ling-3.2-flash",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe the main objects and actions briefly."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
        ],
    }],
    temperature=0,
    top_p=1,
    seed=0,
    max_tokens=512,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(response.choices[0].message.content)
print("finish_reason:", response.choices[0].finish_reason)
```

</Accordion>

<Accordion title="Example Output">

```text Output
A man in a yellow shirt is ironing clothes on a board attached to the back of a yellow taxi SUV on a city street, while another yellow taxi drives past.
finish_reason: stop
```

</Accordion>

### 3.4 Video understanding

Send a clip as a `video_url` content part whose URL is a file path on the server; see [Video input](#video-input) for the transports that were run. The capture used the [`jobs.mp4`](https://raw.githubusercontent.com/evolvinglmms-lab/sglang/dev/onevision_local/assets/jobs.mp4) presentation clip.

<Accordion title="Video request (Python)">

```python Python
response = client.chat.completions.create(
    model="inclusionAI/Ling-3.2-flash",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe the main action briefly."},
            {"type": "video_url", "video_url": {"url": "/path/on/server/jobs.mp4"}},
        ],
    }],
    temperature=0,
    top_p=1,
    seed=0,
    max_tokens=512,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(response.choices[0].message.content)
print("finish_reason:", response.choices[0].finish_reason)
```

</Accordion>

<Accordion title="Example Output">

```text Output
A man on stage pulls a small device (an iPod Nano) out of his jeans pocket and presents it to the audience.
finish_reason: stop
```

</Accordion>
