---
title: Zaya1.5-8B-Diffusion
description: "Autoregressive decoding only. Serve Zyphra’s hybrid ZAYA1.5-8B-Diffusion on NVIDIA B200, H200, or AMD MI355X."
tag: NEW
modalities: [text]
capabilities: [dllm, moe, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=dllm">dLLM</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

import { Deployment } from "/src/snippets/_deployment.jsx"
import { config } from "/src/snippets/configs/Zyphra/zaya1.5.jsx"

## 1. Deployment

<Deployment config={config} />

This recipe serves [Zaya1.5-8B-Diffusion](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) as an **autoregressive text model**. It uses the native CCA and MoE layers, not diffusion decoding or the draft heads.

Start with BF16 on one GPU. Online FP8 quantizes the MoE experts at load time while keeping the attention projections and router in BF16.

## 2. Configuration Tips

**Automatic reasoning and tool parsers.** Passing `--reasoning-parser auto --tool-call-parser auto` inspects the checkpoint chat template at startup and automatically selects `qwen3` for `<think>...</think>` reasoning blocks and `zyphra_xml` for native XML tool calls.

**Attention backend.** Use Triton on B200 and FA3 on H200. Zaya's convolution state requires a page size of 1 with radix caching. FA4 on B200 instead selects 128. The MI355X AITER recipes are unverified.

## 3. Advanced Usage

All examples assume the server is running on `http://localhost:30000/v1` with `--reasoning-parser auto --tool-call-parser auto`.

### 3.1 Thinking Mode (Reasoning)

The default `hybrid` mode lets the model decide whether to reason. Read any reasoning from `message.reasoning_content` and the final answer from `message.content`.

<Accordion title="Reasoning Example (Python)">

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="Zyphra/ZAYA1.5-8B-Diffusion",
    messages=[{"role": "user", "content": "What is 17 * 23? Show your answer briefly."}],
    temperature=1.0,
    top_p=1.0,
    max_tokens=512,
)
print("Reasoning:", resp.choices[0].message.reasoning_content)
print("Answer:", resp.choices[0].message.content)
```

</Accordion>

### 3.2 Disabling Thinking Mode

Pass `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` to disable chain-of-thought output and receive direct replies.

<Accordion title="Non-Thinking Example (Python)">

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="Zyphra/ZAYA1.5-8B-Diffusion",
    messages=[{"role": "user", "content": "Reply with one word: Paris."}],
    temperature=1.0,
    top_p=1.0,
    max_tokens=128,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print("Content:", resp.choices[0].message.content)
```

</Accordion>

### 3.3 Tool Calling (`zyphra_xml`)

With `--tool-call-parser auto`, SGLang automatically selects `zyphra_xml` and parses structured tool calls from `<zyphra_tool_call>` blocks.

<Accordion title="Tool Calling Example (Python)">

```python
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
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
resp = client.chat.completions.create(
    model="Zyphra/ZAYA1.5-8B-Diffusion",
    messages=[{"role": "user", "content": "What is the weather in San Francisco?"}],
    tools=tools,
    temperature=1.0,
    top_p=1.0,
    max_tokens=512,
)
print("Tool Calls:", resp.choices[0].message.tool_calls)
```

</Accordion>
