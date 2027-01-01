---
title: Beam 1.0
description: "Deploy Reflection Beam 1.0 with SGLang on B300, GB300, H200, and RTX PRO 6000: NVFP4, FP8, and BF16 recipes for low latency and high throughput."
tag: NEW
modalities: [text]
capabilities: [moe, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

## Deployment

<a id="install" />

<Accordion title="Install SGLang">

For B300, GB300, and H200, pull the Beam image.

```bash Command
docker pull lmsysorg/sglang:beam
```

For RTX PRO 6000, pull the SM120 Beam image.

```bash Command
docker pull lmsysorg/sglang:dev-beam-sm120
```

For host setup, see [Install SGLang with Docker](/docs/get-started/install#method-3-using-docker). The command panel below has a **Python / Docker** toggle, with Python selected by default. The Python output is the bare `sglang serve` command: run it inside a container started from the image for your hardware. The Docker output wraps the same command in `docker run`.

</Accordion>

Select your hardware, strategy, and quantization to generate the launch command.

- **Low-Latency** uses TP with the [DFlash2 drafter](https://huggingface.co/reflection/Beam-1.0-501B-A23B-DFlash2) at block size 8.
- **High-Throughput** targets aggregate throughput with concurrent requests. The command panel shows the parallelism and speculative decoding settings for your selection.
- **RTX PRO 6000** serves NVFP4 only, with TP4 and DFlash2 in both strategies; High-Throughput allows 128 running requests. The recipe enables FlashInfer's PCIe-IPC all-reduce, since these GPUs have no NVLink. It stores the KV cache in FP8 with FlashInfer prefill, because TRT-LLM prefill on these GPUs does not read an FP8 KV cache.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config } from "/src/snippets/configs/reflection/beam-1.0.jsx";
import { benchmarks } from "/src/snippets/configs/reflection/beam-1.0-benchmarks.jsx";

<Deployment config={config} benchmarks={benchmarks} />

Each GSM8K score covers all 1,319 test problems; the benchmark notes identify the evaluation harness.

NVFP4 requires Blackwell: B300, GB300, or RTX PRO 6000. On four RTX PRO 6000 GPUs, the TP4 + DFlash2 configuration served a 508K-token prompt with a 512K-token context limit using FP8 KV and unified memory. **GB300 BF16 uses two four-GPU nodes**: set the head-node address and node rank in **Env**, then run the command on both nodes with rank 0 on the head and rank 1 on the peer.

### Choosing a layout at high concurrency

Compare DFlash2 with attention data parallelism and expert parallelism for the concurrency and output length your workload uses. In our four-GPU RTX PRO 6000 measurements on SPEED-Bench `throughput_1k` prompts, TP4 + DFlash2 achieved the highest aggregate output throughput at 32 and 64 concurrent requests (256-token outputs) and at 128 concurrent requests with 1,024-token outputs, while TP4 + attention DP4 + EP4 achieved the highest aggregate output throughput at 128 concurrent requests with 256-token outputs.

<table>
  <thead>
    <tr>
      <th>Concurrent requests</th>
      <th>Output tokens per request</th>
      <th>TP4</th>
      <th>TP4 + DFlash2</th>
      <th>TP4 + attention DP4 + EP4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>32</td>
      <td>256</td>
      <td>752.5</td>
      <td><strong>866.3</strong></td>
      <td>680.8</td>
    </tr>
    <tr>
      <td>64</td>
      <td>256</td>
      <td>1,002.6</td>
      <td><strong>1,105.6</strong></td>
      <td>1,019.9</td>
    </tr>
    <tr>
      <td>128</td>
      <td>256</td>
      <td>1,281.6</td>
      <td>1,363.5</td>
      <td><strong>1,515.7</strong></td>
    </tr>
    <tr>
      <td>128</td>
      <td>1,024</td>
      <td>1,845.7</td>
      <td><strong>2,001.4</strong></td>
      <td>1,793.2</td>
    </tr>
  </tbody>
</table>

Each value is median aggregate **output tokens/s** on four RTX PRO 6000 GPUs. Within each repetition, all layouts served the same 256 prompts sampled from the 893 non-placeholder records in [SPEED-Bench `throughput_1k`](https://huggingface.co/datasets/nvidia/SPEED-Bench) (mean input ~1,073–1,075 tokens), with greedy decoding, fixed output length, and the prefix cache flushed. The 256-token runs used five repetitions per configuration crossing both four-GPU groups; the 1,024-token runs used two repetitions per layout, with TP4 + attention DP4 + EP4 and TP4 + DFlash2 running on different four-GPU quartets. All three layouts used FP8 KV, PCIe-IPC, unified memory, a 512K context limit, and a 128-request limit (`--mem-fraction-static` set to `0.83` for TP4, `0.80` for TP4 + DFlash2, and `0.92` for TP4 + attention DP4 + EP4).

To use the optional attention DP4 + EP4 layout (supported as of PR #52910), start with the High-Throughput command, remove all four `--speculative-*` flags (`--speculative-algorithm`, `--speculative-draft-model-path`, `--speculative-dflash-block-size`, and `--speculative-attention-mode`), add `--attn-dp-size 4 --enable-dp-lm-head --ep-size 4 --quantization modelopt_fp4`, and change `--mem-fraction-static` to `0.92`. Each attention-DP rank has its own KV budget. This layout served a single 262,136-token prompt plus eight output tokens at `0.92`. The DP4 + EP4 results above are throughput measurements only, with no newly measured GSM8K score for that layout.

## TPU Support

Beam 1.0 has day-0 TPU support through SGLang-TorchTPU, a native PyTorch backend for LLM, VLM, and diffusion model inference on TPUs. It combines TPU acceleration with SGLang features such as RadixAttention and HiCache to enable cost-efficient, production-ready serving for agentic workloads.

TPU recipes for Beam 1.0 and access to SGLang-TorchTPU will be available soon. Sign up through this [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSe2Y8hzyU3KGB2StA-0huulrVsq79A0tSxcBQwjj8vlhLhYuQ/viewform?usp=publish-editor) to receive the latest updates.

## Usage

All recipes serve the model as `beam` on port 30000. For GB300 BF16, connect to the head node.

<Accordion title="Chat completion (Python)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="beam",
    messages=[{"role": "user", "content": "Explain tensor parallelism briefly."}],
)
message = response.choices[0].message
print("Reasoning:", message.reasoning_content)
print("Answer:", message.content)
```

</Accordion>
