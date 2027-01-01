---
title: Muse Glimmer 1.5
description: "Deploy Muse Glimmer 1.5 with SGLang — launch recipes for the 30B BF16, NVFP4, and GGUF checkpoints with DFlash-2 speculative decoding on B200, H200, RTX PRO 6000, RTX 5090, and DGX Spark."
tag: NEW
modalities: [text]
capabilities: [vlm, mllm, vqa, video-understanding, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-modality?tag=mllm">MLLM</a><a href="/cookbook/browse/by-modality?tag=vqa">VQA</a><a href="/cookbook/browse/by-modality?tag=video-understanding">Video Understanding</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

## Deployment

<a id="install" />

<Accordion title="Install SGLang">

Muse Glimmer 1.5 support is not in a release yet. Build SGLang from [sglang#59492](https://github.com/sgl-project/sglang/pull/59492), or use the image built from it. The two paths below match the **Python / Docker** toggle in the command panel. For other platforms, see the [official SGLang installation guide](../../../docs/get-started/install).

<Tabs>

<Tab title="Python (pip / uv)">

```bash Command
pip install --upgrade pip
pip install uv
git clone https://github.com/sgl-project/sglang.git
cd sglang
git fetch origin pull/59492/head:muse-glimmer-1.5
git checkout muse-glimmer-1.5
uv pip install --prerelease=allow -e "python[all]"
```

Run the **Python** output of the command panel below in that environment.

</Tab>

<Tab title="Docker">

```bash Command
docker pull lmsysorg/sglang:dev-muse-glimmer-15
```

See [Install → Method 3: Using Docker](../../../docs/get-started/install#method-3-using-docker) to start the image. Replace the inner `sglang serve ...` command with the command from the panel below.

</Tab>

</Tabs>

</Accordion>

<Note>
**Verified** covers single-GPU runs with cached checkpoints in the [`lmsysorg/sglang:dev-muse-glimmer-15` image](https://github.com/sgl-project/sglang/actions/runs/50404428988) built from [`871b8b40`](https://github.com/sgl-project/sglang/commit/871b8b40bbc70334b8384e1d7f8f60dcc05a7b00). Each configuration answered the same first 10 GSM8K test questions correctly. All DFlash-2 runs accepted draft tokens.

- **B200 and H200** passed with BF16 weights in both modalities, using Standard and DFlash-2. **B200** also passed with NVFP4 weights and either BF16 or NVFP4 target KV for both strategies.
- **RTX 5090, RTX PRO 6000 and DGX Spark** used BF16 KV. All 13 text recipes also passed on the source build at the same commit.
- **Image / video + text** passed 10 additional synthetic media checks per BF16 configuration on B200, H200, RTX PRO 6000 and DGX Spark. These covered image layout, multiple images, video frame order and mixed image–video requests.

In a separate 200-question GSM8K run with sgl-eval 0.1.3 in the same image, B200 BF16 Standard scored 99.0% in text-only mode and 98.5% with the vision tower loaded.
</Note>

Choose a checkpoint format and a decoding strategy.

- **Standard** runs the target model alone.
- **DFlash-2** uses the matching BF16 or NVFP4 assistant for speculative decoding. See [Configuration Tips](#2-configuration-tips).

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config }     from "/src/snippets/configs/meta-models/muse-glimmer-1.5.jsx";
import { benchmarks } from "/src/snippets/configs/meta-models/muse-glimmer-1.5-benchmarks.jsx";

<Deployment config={config} benchmarks={benchmarks} />

## Playground

Use the Playground to test SGLang features that are not in the verified matrix. The Playground lets you add more options to the command from the Deploy panel.

import { Playground } from "/src/snippets/_playground.jsx";

<Playground config={config} />

## 1. Model Introduction

**Muse Glimmer 1.5** is a 30B multimodal reasoning model from Meta Superintelligence Labs, released in December 2026 under Apache 2.0. It keeps the [Muse Glimmer](/cookbook/autoregressive/Meta/MuseGlimmer) architecture and ships new weights aimed at agentic and coding work.

- **Architecture**: a dense 52-layer decoder (about 29.6B parameters including a 1.8B perception encoder). Attention repeats three sliding-window layers (window 2048) and one global layer.
- **Context**: 1M+ tokens, up from 131K on Muse Glimmer.
- **Input**: text, image, and video. Audio is not supported.
- **Reasoning**: always on, controlled by `reasoning_effort` (`low`, `medium`, `high`, `xhigh`; default `xhigh`).

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Form</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Checkpoint</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>DFlash-2 draft</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px"}}><strong>BF16</strong></td>
      <td style={{padding: "9px 12px"}}><code>meta-models/Muse-Glimmer-1.5-30B</code></td>
      <td style={{padding: "9px 12px"}}><code>meta-models/Muse-Glimmer-1.5-30B-assistant</code></td>
      <td style={{padding: "9px 12px"}}>59.6 GB. Supports image and video input.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong>NVFP4</strong></td>
      <td style={{padding: "9px 12px"}}><code>meta-models/Muse-Glimmer-1.5-30B-NVFP4</code></td>
      <td style={{padding: "9px 12px"}}><code>meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant</code></td>
      <td style={{padding: "9px 12px"}}>17.4 GB. Blackwell GPUs. Ready to serve, no conversion needed.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px"}}><strong>GGUF Q4_K</strong></td>
      <td style={{padding: "9px 12px"}}><code>meta-models/Muse-Glimmer-1.5-30B-GGUF</code></td>
      <td style={{padding: "9px 12px"}}>Unavailable in SGLang</td>
      <td style={{padding: "9px 12px"}}>Text only in SGLang.</td>
    </tr>
  </tbody>
</table>

The collection also holds a packed INT4 checkpoint and an ExecuTorch export. Those are source formats for other runtimes and are not served by SGLang.

**Recommended generation:** `temperature=1.0`, `top_p=0.95`, `top_k=64`.

**Resources:** [Muse Glimmer 1.5 collection](https://huggingface.co/collections/meta-models/muse-glimmer-15) · [Muse-Glimmer-1.5-30B (BF16)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) · [Getting started guide](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md).

## 2. Configuration Tips

**DFlash-2 assistants.** Use the [BF16 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) for the BF16 target. For NVFP4, use the [NVFP4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) with `--speculative-draft-model-quantization modelopt_fp4` and a BF16 draft KV cache. The panel selects the assistant and flags for you.

**Request limits.** The RTX 5090 recipes limit concurrency to 16 requests. DFlash-2 uses `--context-length 65536` on both RTX cards and for BF16 on DGX Spark to leave room for CUDA graph capture.

**NVFP4 weights and KV cache.** The NVFP4 recipes use BF16 KV by default. Only the B200 recipes offer the experimental **NVFP4 (4-bit)** cache option. It requires native NVFP4 prefill and `flashinfer-cubin`. Quantizing the target cache saves memory and can affect accuracy. The DFlash-2 assistant keeps its own BF16 KV cache. On H200, keep BF16 KV because SGLang rejects `--kv-cache-dtype nvfp4` at startup.

**GGUF uses Standard decoding.** DFlash-2 cannot rank candidates with the Q4_K target’s quantized output head. The separate [packed INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) uses `fractional_q4`, which this SGLang build cannot load.

**GGUF tokenizer.** Keep `--tokenizer-path` to load the Hugging Face tokenizer and chat template. SGLang does not recognize the Q4_K file’s `inkling2` pre-tokenizer. The BF16 and NVFP4 repositories provide the same tokenizer and template.

**The GGUF format is text only.** SGLang has no `mmproj` path. Use the BF16 checkpoint for image or video input.

**DGX Spark shares memory with the host.** The GGUF recipe sets `--mem-fraction-static 0.65`, caps concurrency at 16 requests and limits context to 65,536 tokens. It disables prefill graph capture to reduce startup time and memory use.

## 3. Advanced Usage

### 3.1 Reasoning

Muse Glimmer 1.5 uses the `muse` reasoning parser. This parser separates the reasoning text from the final answer. Reasoning cannot be turned off; set `reasoning_effort` to trade depth for speed.

<Accordion title="Reasoning Example (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="meta-models/Muse-Glimmer-1.5-30B",
    messages=[{"role": "user", "content": "What is 15% of 240?"}],
    extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
)
msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Answer:", msg.content)
```

</Accordion>

### 3.2 Tool Calling

Muse Glimmer 1.5 uses the `muse` tool-call parser. This parser sends structured tool calls in `message.tool_calls`. The model emits one tool call per assistant message.

### 3.3 Multimodal

The BF16 checkpoint supports image and video input. It defaults to text only. To switch, select **Modality** in the command panel above.

**Text only** adds `--language-model-only`. This flag turns off the vision tower. SGLang does not build or load the vision weights. This frees memory for the KV cache. SGLang rejects image and video requests in this mode.

The Modality option does not appear for GGUF; NVFP4 only offers **Text only**.

## Community notes

Tips and workarounds from readers who ran this model. Every note is reviewed before it appears; notes are not verified by SGLang.

import { CommunityNotes } from "/src/snippets/_community.jsx";

<CommunityNotes />
