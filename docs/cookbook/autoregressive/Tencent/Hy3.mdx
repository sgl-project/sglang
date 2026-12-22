---
title: Hy3
description: "Deploy Tencent Hy3 with SGLang — verified launch commands and tuning for the BF16 Mixture-of-Experts model with hybrid thinking, native tool calling, 256K context, and MTP speculative decoding."
modalities: [text]
capabilities: [moe, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

## Deployment

<a id="install" />

<Accordion title="Install SGLang">

For all methods and hardware platforms, see the [official SGLang installation guide](/docs/get-started/install). The tabs below cover NVIDIA installation and preparation of the Ascend A3 container.

<Tabs>

<Tab title="NVIDIA Python (pip / uv)">

```bash
pip install -U uv
uv venv --python 3.12 && source .venv/bin/activate

# Install from source (main carries the suffix-aware `hunyuan` parser + the
# HYV3 model code). Once a tagged release picks it up,
# `uv pip install --prerelease=allow sglang` is enough.
git clone https://github.com/sgl-project/sglang.git
cd sglang
uv pip install --prerelease=allow -e python
```

Run the **Python** output of the command panel below in that environment.

</Tab>

<Tab title="NVIDIA Docker">

```bash Command
# The image bundles the HYV3 model code and the suffix-aware `hunyuan` parser.
docker pull lmsysorg/sglang:dev
```

For how to launch the image, see [Install → Method 3: Using Docker](/docs/get-started/install#method-3-using-docker), substituting the inner `sglang serve ...` with what the command generator below produces.

<Note>
The `dev` image bundles the HYV3 model code, the suffix-aware `hunyuan` reasoning/tool-call parsers, and the MTP draft-module runtime. The same parsers serve both the preview (suffix-less) and the shipping (suffixed) Hy3 tokenizer — no per-model hard-coding.
</Note>

</Tab>

<Tab title="Ascend A3">

Use a Linux Atlas 800I A3 server with an installed Ascend driver and firmware. Follow the [Ascend installation guide](/docs/hardware-platforms/ascend-npus/getting-started/installation) for the CANN, TorchNPU, and SGLang component versions.

For Docker, pull the image used by the Ascend Hy3 deployment tutorial:

```bash
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B051
```

Set `MODEL_PATH` to the model directory on the host and open a container shell. The command exposes all 16 logical devices, mounts the driver and model directory, and allocates 64 GiB of shared memory:

```bash
MODEL_PATH="/path/to/Hy3"

docker run --rm -it --privileged --network host --shm-size=64g \
  --device=/dev/davinci0 --device=/dev/davinci1 --device=/dev/davinci2 --device=/dev/davinci3 \
  --device=/dev/davinci4 --device=/dev/davinci5 --device=/dev/davinci6 --device=/dev/davinci7 \
  --device=/dev/davinci8 --device=/dev/davinci9 --device=/dev/davinci10 --device=/dev/davinci11 \
  --device=/dev/davinci12 --device=/dev/davinci13 --device=/dev/davinci14 --device=/dev/davinci15 \
  --device=/dev/davinci_manager --device=/dev/hisi_hdc \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  -v /var/queue_schedule:/var/queue_schedule \
  -v "$MODEL_PATH:$MODEL_PATH:ro" \
  --entrypoint bash \
  swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B051
```

Initialize the CANN and Ascend Transformer Boost environments inside the container, then run the **Python** output from the command panel:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
npu-smi info
```

Adjust the installation paths to your environment. Confirm that all 16 logical devices are available before starting the server.

</Tab>

</Tabs>

</Accordion>

Pick your hardware + recipe to generate the launch command.

- **Low-Latency** — fastest reply for a single user. Pick for chat.
- **Balanced** — good speed with several users at once. Use for typical multi-user serving.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config }     from "/src/snippets/configs/tencent/hy3.jsx";
import { benchmarks } from "/src/snippets/configs/tencent/hy3-benchmarks.jsx";

<Deployment config={config} benchmarks={benchmarks} />

<div style={{fontSize: "0.85em", lineHeight: "1.55", color: "#6b7280", margin: "0.5rem 0 1rem 0"}}>
  <p style={{margin: "0 0 0.3rem 0"}}><strong>Panel controls</strong> (top of the command box):</p>
  <ul style={{margin: 0, paddingLeft: "1.25rem"}}>
    <li style={{marginBottom: "0.2rem"}}><strong>Python / Docker</strong> — <code>sglang serve …</code> for a prepared environment, or a Docker command for NVIDIA recipes. On A3, run the <strong>Python</strong> output inside the container prepared in <a href="#install">Install SGLang → Ascend A3</a>.</li>
    <li style={{marginBottom: "0.2rem"}}><strong>⧉ Copy</strong> — copies the current command (with whichever framing is active) to your clipboard.</li>
    <li style={{marginBottom: "0.2rem"}}><strong>$ cURL</strong> — a sample request against <code>localhost:30000</code> to confirm the server is up.</li>
    <li style={{marginBottom: "0.2rem"}}><strong>⚙ Env</strong> — edits placeholder values for the current command panel, including the model path, bind address, port, and cURL endpoint. Use <strong>Env</strong> in each panel you work with. Values persist in browser storage for future visits.</li>
    <li><strong>Verified / Not Verified</strong> badge — shows whether the <code>(hw, variant, quant, strategy, nodes)</code> combination has completed verification on real hardware.</li>
  </ul>
</div>

### Ascend setup

The A3 recipe runs prefill and decode in the same serving deployment on one Atlas 800I A3 server. Its 8 physical cards expose 16 logical devices, each with 64 GB of device memory. The recipe uses BF16 weights and tensor parallelism across all 16 devices (`--tp-size 16`). See the [Ascend Hy3 deployment reference](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3) for the hardware layout and runtime settings.

1. Download the complete [Hy3 BF16 model](https://www.modelscope.cn/models/Tencent-Hunyuan/Hy3), including the weight shards, configuration, and tokenizer files, into one local directory. Reserve space for the approximately 597.60 GB model and at least 30 GB for the container image.
2. Follow **Install SGLang → Ascend A3** above to mount that directory, open the container shell, and initialize the runtime.
3. Select **A3**, **BF16**, **Balanced**, and **Single Node** in the deployment panel.
4. Open **Env** and set `MODEL_PATH` to the directory mounted inside the container, for example `/path/to/Hy3`. Every tensor-parallel worker loads its assigned weights from that directory. Set the cURL server port to match the bind port.
5. Copy the **Python** command and run it inside the prepared container. The API model name is `tencent/Hy3`, set by `--served-model-name`.
6. Wait for the server to report that it is ready, then use **cURL** in the panel to send the example request. Expect an HTTP 200 response whose `choices[0].message.content` identifies Paris as the capital of France.

The A3 recipe uses the Ascend attention backend, tensor parallelism across 16 devices, and multi-token prediction with two speculative steps and three draft tokens. The `cann9.2.0-a3-B051` recipe is derived from the validated `cann9.0.0-a3-v0.5.16` recipe and is marked **Verified**. The [Benchmark](#4-benchmark) section below was measured on that older image, so its numbers are not measurements of the B051 pin.

## Playground

The Playground lets you turn on additional knobs on top of whichever Deploy cell is currently selected. The base is read live from your Deploy selection — only your overrides change.

The knobs come in two flavors:

- **Built-in SGLang features** — parallelism overrides (TP / DP-Attention), MoE backend + EP, reasoning / tool-call parsers, speculative-decoding presets, prefill/decode disaggregation, and HiCache tiers.
- **Hy3 specific** — `--tool-call-parser auto` / `--reasoning-parser auto` (auto-detect Hy3's suffix-aware `hunyuan` parsers from the chat template; resolve the real special tokens from the tokenizer vocab at runtime).

Lines highlighted **green** are added by your overrides; lines with **red strikethrough** were in the verified base but stripped by an override. When no override differs from the base cell, the playground inherits the base's **Verified** badge; any actual change flips it to **Not Verified** until the new configuration is run end-to-end and submitted back.

import { Playground } from "/src/snippets/_playground.jsx";

<Playground config={config} />

<div style={{fontSize: "0.85em", lineHeight: "1.55", color: "#6b7280", margin: "0.5rem 0 1rem 0"}}>
  <p style={{margin: "0 0 0.3rem 0"}}><strong>Panel controls</strong> reuse <strong>Python / Docker</strong> · <strong>⧉ Copy</strong> · <strong>$ cURL</strong> · <strong>⚙ Env</strong> from the Deploy panel, plus one extra:</p>
  <ul style={{margin: 0, paddingLeft: "1.25rem"}}>
    <li><strong>Submit ↗</strong> — opens a pre-filled GitHub issue so you can land your override combo as a new verified cookbook cell. Shown only while the badge says <strong>Not Verified</strong>; click it once you've actually run the command on your hardware and confirmed it works.</li>
  </ul>
</div>

## 1. Model Introduction

**Hy3** is Tencent's third-generation flagship Mixture-of-Experts language model, featuring hybrid thinking, native tool calling, long-context reasoning, and Multi-Token Prediction (MTP) for low-latency serving.

**Key Features:**

- **MoE Architecture**: 192 routed experts + 1 shared expert, top-8 activated per token. 295B total parameters with 21B active (+3.8B MTP layer), delivering dense-model quality at MoE inference cost.
- **Hybrid Thinking**: Reasoning modes (`high`, `low`, `no_think`) controllable via OpenAI-standard `reasoning_effort`, allowing the same weights to trade off latency and depth of reasoning.
- **Native Tool Calling**: Trained on a structured grammar. Pairs with SGLang's `hunyuan` tool-call parser for streaming OpenAI-compatible function-calling output.
- **Long Context**: 256K token context window (262,144 positions) for repository-scale code and document reasoning.
- **Multi-Token Prediction (MTP)**: Ships with a built-in MTP draft module enabling speculative decoding out of the box.

**Available Model:**

- [tencent/Hy3](https://huggingface.co/tencent/Hy3) — BF16 instruct
- [tencent/Hy3-FP8](https://huggingface.co/tencent/Hy3-FP8) — FP8

**Recommended Generation Parameters:**

<table style={{width: "100%", borderCollapse: "collapse"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, backgroundColor: "rgba(255,255,255,0.02)"}}>Parameter</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, backgroundColor: "rgba(255,255,255,0.05)"}}>Value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><code>temperature</code></td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>0.9</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><code>top_p</code></td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>1.0</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><code>reasoning_effort</code></td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}><code>high</code> / <code>low</code> (thinking) or <code>no_think</code> (instant)</td>
    </tr>
  </tbody>
</table>

**Special tokens.** The shipping Hy3 tokenizer appends a shared suffix to every special token (e.g. `<tool_calls:TAG>` instead of the bare `<tool_calls>`). SGLang's `hunyuan` parsers resolve the real token strings from the tokenizer vocab at runtime ([PR #29920](https://github.com/sgl-project/sglang/pull/29920)), so the same recipe serves both the preview (suffix-less) and the shipping (suffixed) tokenizer — no per-model hard-coding. This is why `--reasoning-parser hunyuan` / `--tool-call-parser hunyuan` work out of the box on the shipping model.

## 2. Configuration Tips

**Hardware requirements (BF16, approximately 597.60 GB weights):**

<table style={{width: "100%", borderCollapse: "collapse"}}>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, backgroundColor: "rgba(255,255,255,0.02)"}}>Hardware</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, backgroundColor: "rgba(255,255,255,0.05)"}}>Device memory</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, backgroundColor: "rgba(255,255,255,0.02)"}}>TP</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, backgroundColor: "rgba(255,255,255,0.05)"}}>Notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>Atlas 800I A3</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>64 GB per logical device</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>16</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>8 physical cards, 16 logical devices, single node</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>H200</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>141GB</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>8</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>minimum single-node for BF16</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>B200</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>192GB</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>4</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>BF16 590GB → 148GB/GPU</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>B300 / GB300</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>288GB</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>4</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>BF16 590GB → 148GB/GPU; ample KV headroom</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>GB200</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>192GB</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>4</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>single-node 4×192GB = 768GB fits BF16 590GB</td>
    </tr>
  </tbody>
</table>

**Blackwell attention backend.** On SM100/SM103 (B200 / B300 / GB200 / GB300), SGLang auto-selects the `trtllm_mha` attention backend for HYV3's MHA architecture (no flag needed) — the launch commands above omit it for that reason. Override only if you have a specific kernel reason.

**MTP (Multi-Token Prediction, EAGLE).**

- NVIDIA `low-latency`: steps=3, draft-tokens=4 → largest win at bs=1.
- NVIDIA `balanced`: MTP disabled — keep the prefill batch moderate so chunked-prefill stays efficient.
- Ascend A3 `balanced`: steps=2, draft-tokens=3, top-k=1.

**`reasoning_effort` vs `thinking`.** The Hy3 chat template is driven by `reasoning_effort` (`high` / `low` / `no_think`), NOT by the `thinking` flag that some other families use. The default is `no_think` (instant). To opt into thinking, pass `reasoning_effort="high"` on the request (the OpenAI-standard field; sglang forwards it to the template). `reasoning_effort: max` is rejected by sglang — use `high`. For eval, sgl-eval's `--thinking` flag translates to `reasoning_effort="high"` for Hy3, so the benchmark commands below use it as-is.

## 3. Advanced Usage

### 3.1 Reasoning (Hybrid Thinking)

Hy3 is a hybrid-thinking model. Control the thinking budget via `reasoning_effort`:

- `high` / `low` — increasing amounts of chain-of-thought in `reasoning_content`
- `no_think` — skip thinking entirely (instant responses, content-only)

Enable the reasoning parser during deployment so the thinking section is separated into `reasoning_content`:

<Accordion title="Deploy with reasoning parser">

```bash Command
sglang serve \
  --model-path tencent/Hy3 \
  --tp 8 \
  --reasoning-parser auto \
  --tool-call-parser auto
```

</Accordion>

<Accordion title="Example: thinking (reasoning_effort=high)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="tencent/Hy3",
    messages=[{"role": "user", "content": "Solve step by step: What is 15% of 240?"}],
    reasoning_effort="high",
    max_tokens=2048,
)

msg = response.choices[0].message
print("=============== Thinking =================")
print(msg.reasoning_content)
print("=============== Content =================")
print(msg.content)
```

```text Output
=============== Thinking =================
We need to solve: "What is 15% of 240?" Step by step. 15% means 15/100 = 0.15. Multiply 0.15 by 240.
10% of 240 = 24, 5% is half of 10% = 12, so sum = 36. So answer is 36.
=============== Content =================
To find 15% of 240, follow these steps:

1. 15% = 15/100 or 0.15.
2. Multiply 240 by 0.15: 0.15 × 240 = 36.
3. Check: 10% of 240 = 24, 5% = 12, 15% = 36.

Thus, 15% of 240 is 36.
```

</Accordion>

<Accordion title="Example: instant mode (reasoning_effort=no_think)">

```python Example
response = client.chat.completions.create(
    model="tencent/Hy3",
    messages=[{"role": "user", "content": "Give me a one-line summary of relativity."}],
    reasoning_effort="no_think",
    max_tokens=256,
)

print("Content:", response.choices[0].message.content)
```

```text Output
Content: Relativity is Einstein's theory that space, time, mass, and gravity are interconnected and relative, not fixed, fundamentally changing our understanding of the universe.
```

</Accordion>

<Accordion title="Ascend A3: thinking mode">

Use the A3 deployment above and set `chat_template_kwargs.reasoning_effort` to `high`. The `auto` reasoning parser returns reasoning in `reasoning_content` and the final answer in `content`.

```bash
pip install requests
```

```python
import requests

response = requests.post(
    "http://127.0.0.1:30000/v1/chat/completions",
    json={
        "model": "tencent/Hy3",
        "messages": [{
            "role": "user",
            "content": "Choose two distinct integers uniformly at random from 1 to 100. What is the probability that their product is divisible by 6? Show the derivation and give the answer as a reduced fraction.",
        }],
        "temperature": 0,
        "max_tokens": 16384,
        "chat_template_kwargs": {"reasoning_effort": "high"},
    },
    timeout=600,
)
response.raise_for_status()
message = response.json()["choices"][0]["message"]
print(message["reasoning_content"])
print(message["content"])
```

The probability is:

$$
\frac{2042}{4950}=\frac{1021}{2475}.
$$

</Accordion>

### 3.2 Tool Calling

Hy3 supports streaming OpenAI-compatible tool calls. Enable both parsers together — the reasoning parser strips any thinking tokens before the tool-call parser runs:

<Accordion title="Deploy with tool-call parser">

```bash Command
sglang serve \
  --model-path tencent/Hy3 \
  --tp 8 \
  --reasoning-parser auto \
  --tool-call-parser auto
```

</Accordion>

<Accordion title="Example: non-streaming tool call">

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
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }
]

response = client.chat.completions.create(
    model="tencent/Hy3",
    messages=[{"role": "user", "content": "What's the weather in Beijing? Use fahrenheit."}],
    tools=tools,
)

msg = response.choices[0].message
print("Reasoning:", msg.reasoning_content)
print("Content:  ", msg.content)
for tc in msg.tool_calls or []:
    print(f"Tool Call: {tc.function.name}")
    print(f"  Arguments: {tc.function.arguments}")
```

```text Output
Reasoning: None
Content:   I'll get the current weather for Beijing in Fahrenheit for you.
Tool Call: get_weather
  Arguments: {"city": "Beijing", "unit": "fahrenheit"}
```

</Accordion>

<Accordion title="Example: streaming tool call (incremental argument deltas)">

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

stream = client.chat.completions.create(
    model="tencent/Hy3",
    messages=[{"role": "user", "content": "What's the weather in Beijing? Use fahrenheit."}],
    tools=tools,
    stream=True,
)

tool_buffer = {}
for chunk in stream:
    delta = chunk.choices[0].delta
    if delta.content:
        print(delta.content, end="", flush=True)
    for tc in delta.tool_calls or []:
        buf = tool_buffer.setdefault(tc.index, {"name": "", "args": ""})
        if tc.function and tc.function.name:
            buf["name"] += tc.function.name
        if tc.function and tc.function.arguments:
            buf["args"] += tc.function.arguments

for idx, buf in tool_buffer.items():
    print(f"\nTool[{idx}] {buf['name']}({buf['args']})")
```

```text Output
I'll check the current weather in Beijing for you using Fahrenheit.
Tool[0] get_weather({"city": "Beijing", "unit": "fahrenheit"})
```

</Accordion>


## 4. Benchmark

### Ascend A3

The following results were measured with the official `cann9.0.0-a3-v0.5.16` image, BF16 weights, tensor parallelism across 16 devices, and EAGLE. The table below records the software versions used for that run. The client commands in this section reproduce that measured environment.

| Component | Version or configuration |
| --- | --- |
| Hardware | 1 Atlas 800I A3, 16 logical NPUs, 96 CPU cores, 1,024 GiB RAM |
| Model | Hy3 BF16, tensor parallelism 16, EAGLE |
| Image | `quay.io/ascend/sglang:cann9.0.0-a3-v0.5.16` |
| SGLang | `0.5.17.dev386+gc5bd3d7dc` (`c5bd3d7dce`), bundled source |
| CANN / PyTorch / TorchNPU | 9.0.0 / 2.10.0+cpu / 2.10.0 |
| sgl-kernel-npu / Transformers | 2026.6.1 / 5.12.1 |
| Ascend driver (`npu-smi`) | 25.5.2 |
| Reasoning mode | `no_think` |

#### GSM8K accuracy

Use EvalScope 1.11.1 to evaluate all 1,319 test questions with one fixed training example, temperature 0, and seed 42. Set the API host and port to your server.

```bash
pip install evalscope==1.11.1
evalscope eval \
  --model tencent/Hy3 \
  --api-url http://127.0.0.1:30000/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets gsm8k \
  --dataset-args '{"gsm8k":{"few_shot_num":1,"few_shot_random":false}}' \
  --generation-config '{"temperature":0,"max_tokens":4096,"extra_body":{"chat_template_kwargs":{"reasoning_effort":"no_think"}}}' \
  --eval-batch-size 16 --seed 42 --timeout 600
```

| Test questions | Correct answers | Accuracy |
| ---: | ---: | ---: |
| 1,319 | 1,274 | 96.59% |

#### ShareGPT performance

Use the [ShareGPT conversation dataset](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered). The run uses 128 requests, concurrency 16, four warmup requests, seed 42, and temperature 0. Output lengths come from the dataset responses, with `ignore_eos=true`.

On your Linux evaluation machine, create a separate CPU client container. Set `MODEL_PATH` to the local Hy3 model directory and `DATASET_PATH` to the local ShareGPT JSON file. The container mounts these at the same paths and saves results in `hy3-benchmark` under your current directory.

```bash
MODEL_PATH="/path/to/Hy3"
DATASET_PATH="/path/to/ShareGPT_V3_unfiltered_cleaned_split.json"
mkdir -p hy3-benchmark

docker run --rm -it --network host \
  -e SGLANG_USE_CPU_ENGINE=1 \
  -e MODEL_PATH="$MODEL_PATH" -e DATASET_PATH="$DATASET_PATH" \
  -v "$MODEL_PATH:$MODEL_PATH:ro" \
  -v "$DATASET_PATH:$DATASET_PATH:ro" \
  -v "$PWD/hy3-benchmark:/results" -w /results \
  --entrypoint bash \
  quay.io/ascend/sglang:cann9.0.0-a3-v0.5.16
```

Prepare the CPU dependencies inside this client container:

```bash
python3 -m pip uninstall -y torch-npu triton-ascend
python3 -m pip install --force-reinstall --no-deps triton==3.5.0
```

Run the benchmark in the client container. Set `--host` and `--port` to your server; `--served-model-name` matches the deployment command.

```bash
export SGLANG_USE_CPU_ENGINE=1

python3 -m sglang.benchmark.server_traffic \
  --backend sglang-oai-chat \
  --host 127.0.0.1 --port 30000 \
  --model "$MODEL_PATH" --served-model-name tencent/Hy3 \
  --tokenizer "$MODEL_PATH" \
  --dataset-name sharegpt --dataset-path "$DATASET_PATH" \
  --num-prompts 128 --max-concurrency 16 \
  --seed 42 --warmup-requests 4 --flush-cache \
  --extra-request-body '{"chat_template_kwargs":{"reasoning_effort":"no_think"}}' \
  --output-file hy3-a3-sharegpt.jsonl
```

| Measurement | Result |
| --- | ---: |
| Successful / failed requests | 128 / 0 |
| Measured duration | 149.87 s |
| Input / output tokens | 43,318 / 29,644 |
| Mean input / output tokens per request | 338.42 / 231.59 |
| Output throughput | 197.80 tokens/s |
| Input + output throughput | 486.83 tokens/s |
| Input + output throughput per logical NPU | 30.43 tokens/s |
| Request throughput | 0.8541 requests/s |
| Time to first token, median / P99 | 638.46 / 6,902.88 ms |
| Time per output token, median / P99 | 59.67 / 188.72 ms |
| End-to-end latency, median / P99 | 12,080.34 / 64,488.16 ms |

The throughput per logical NPU is the total input-plus-output throughput divided by 16. See [Ascend accuracy evaluation](/docs/hardware-platforms/ascend-npus/evaluation/accuracy_evaluation) and [performance testing](/docs/hardware-platforms/ascend-npus/evaluation/performance_testing) for evaluation tool details.
