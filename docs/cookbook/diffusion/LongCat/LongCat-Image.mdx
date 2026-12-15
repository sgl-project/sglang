---
title: LongCat-Image
description: "Deploy LongCat-Image with SGLang Diffusion and its native in-process Qwen2.5-VL prompt rewriter."
metatags:
    description: "Deploy LongCat-Image with SGLang Diffusion and its native in-process Qwen2.5-VL prompt rewriter."
modalities: [image]
use_cases: [image-generation]
capabilities: [t2i]
highlights: ["prompt rewriting", "Qwen2.5-VL"]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#image">Image</a><a href="/cookbook/browse/by-modality?tag=t2i">T2I</a><span>prompt rewriting</span><span>Qwen2.5-VL</span></div>

import { Deployment } from '/src/snippets/_deployment.jsx';
import { config } from '/src/snippets/configs/LongCat/longcat-image.jsx';

## 1. Quick start

Follow the [SGLang Diffusion installation guide](/docs/sglang-diffusion/installation) for your GPU platform.

<a id="2-installation" />

<Deployment config={config} />

<a id="1-model-introduction" />

## 2. Model capabilities

[LongCat-Image](https://huggingface.co/meituan-longcat/LongCat-Image) is a
text-to-image model from Meituan. SGLang runs its Qwen2.5-VL prompt rewriter
in process with the native SGLang runtime before text encoding and denoising.

The native pipeline keeps prompt rewriting and diffusion behind one OpenAI-compatible
image endpoint. Rewriting is enabled by default for stronger prompt expansion, but
each request can disable it when lower latency matters more than the rewritten prompt.

For image editing, use `meituan-longcat/LongCat-Image-Edit` or
`meituan-longcat/LongCat-Image-Edit-Turbo` instead of the text-to-image
checkpoint in this recipe.

## 3. Serve the model

```bash Command
sglang serve \
  --model-path meituan-longcat/LongCat-Image \
  --performance-mode auto \
  --port 30010
```

Prompt rewriting is enabled by default for LongCat-Image. It adds an
autoregressive Qwen2.5-VL pass before diffusion; set
`enable_prompt_rewrite=false` on a request when lower latency is more important
than rewritten prompt quality.

## 4. Generate an image

```python Python
import base64
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://127.0.0.1:30010/v1")

response = client.images.generate(
    model="meituan-longcat/LongCat-Image",
    prompt="A quiet bookshop on a rainy evening, warm light in the windows",
    n=1,
    response_format="b64_json",
)

image_bytes = base64.b64decode(response.data[0].b64_json)
with open("longcat_image.png", "wb") as f:
    f.write(image_bytes)
```

To skip prompt rewriting with the OpenAI client, pass the model-specific request
field through `extra_body`:

```python Python
response = client.images.generate(
    model="meituan-longcat/LongCat-Image",
    prompt="A quiet bookshop on a rainy evening",
    extra_body={"enable_prompt_rewrite": False},
)
```

## 5. Memory placement

Use the unified component-residency selector when the complete pipeline does
not fit on the accelerator. For example, keep the repeatedly used DiT resident
while moving auxiliary components to CPU between stages:

```bash Command
sglang serve \
  --model-path meituan-longcat/LongCat-Image \
  --component-residency dit=resident text_encoder=component-offload vae=component-offload \
  --pin-cpu-memory \
  --port 30010
```

See [Component Residency](/docs/sglang-diffusion/api/cli#component-residency)
for mode semantics and compatibility with the existing CPU-offload flags.
