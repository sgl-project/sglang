---
title: Clef
description: "Deploy Cloudflare's Clef 27B and Clef Flash 9B decision models with SGLang. Select either variant for BF16 text and image decisions on one NVIDIA B200, B300, or H200."
tag: NEW
modalities: [text]
use_cases: [decision-making]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=decision-making">Decision Scoring</a></div>

import { Deployment } from "/src/snippets/_deployment.jsx"
import { config } from "/src/snippets/configs/Cloudflare/clef.jsx"
import { benchmarks } from "/src/snippets/configs/Cloudflare/clef-benchmarks.jsx"

## Deployment

Install SGLang (`sglang>=0.5.22`) using the [installation guide](/docs/get-started/install), then choose your GPU and variant to generate a single-GPU BF16 launch command. Both models run with TP=1 and default settings, needing only the model path, host, and port.

<Deployment config={config} benchmarks={benchmarks} />

## 1. Model introduction

Cloudflare post-trained Clef from Qwen3.8-27B and Clef Flash from Qwen3.5-9B, then released both under the Apache-2.0 license. Each model keeps its backbone and vision encoder and adds a joint schema head. The head reads the backbone’s final hidden states, routes state evidence to each option, and lets questions attend to one another. It returns one logit per allowed option in a single prefill, with no text generation.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "25%"}} />
    <col style={{width: "40%"}} />
    <col style={{width: "35%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px"}}>Variant</th>
      <th style={{textAlign: "left", padding: "10px 12px"}}>Checkpoint</th>
      <th style={{textAlign: "left", padding: "10px 12px"}}>Backbone</th>
    </tr>
  </thead>
  <tbody>
    <tr style={{backgroundColor: "rgba(255,255,255,0.02)"}}>
      <td style={{padding: "9px 12px"}}>Clef (27B)</td>
      <td style={{padding: "9px 12px"}}><a href="https://huggingface.co/Cloudflare/clef">Cloudflare/clef</a></td>
      <td style={{padding: "9px 12px"}}>Qwen3.8-27B</td>
    </tr>
    <tr style={{backgroundColor: "rgba(255,255,255,0.05)"}}>
      <td style={{padding: "9px 12px"}}>Clef Flash (9B)</td>
      <td style={{padding: "9px 12px"}}><a href="https://huggingface.co/Cloudflare/clef-flash">Cloudflare/clef-flash</a></td>
      <td style={{padding: "9px 12px"}}>Qwen3.5-9B</td>
    </tr>
  </tbody>
</table>

Pass a text string, JSON object, or JSON array as the state, with optional images. `/v1/systemone` returns one answer per question: a `choice` over allowed options, a `noul` probability of true, or a `score` over ordered levels.

## 2. Configuration tips

- **Route.** Send requests to `/v1/systemone`, or set your System One client’s base URL to the server. This includes TypeSafe SDK clients. See the [API reference](/docs/supported-models/decision_models#system-one-compatible-api) for request and response fields. Clef refuses `/v1/decisions`, chat, and generation requests.
- **One GPU, one prefill per request.** Keep TP=1 and PP=1. All questions share one prompt, so the model reads the state once. SGLang detects `joint_head_config.json`, loads `joint_head.safetensors`, and enables embedding mode. It disables radix caching, chunked prefill, and CUDA graphs. No reasoning parser, tool-call parser, or chat-template override is needed.
- **Answers.** `probabilities` are the softmax of the head’s logits for each question. `confidence` uses the System One adapter formulas. It can differ from the checkpoint’s reference `systemone()`, which reports the top option’s probability as confidence. Answers omit `x_label_mass` because the head scores only the allowed options.
- **Long states.** Prompts, including images, are capped at 16,384 tokens, the reference `encode_record` function’s default `max_length`. The effective limit can be lower, depending on the server context, KV token pool, and `--max-prefill-tokens`. The server truncates the state to leave room for the questions and images. If those do not fit even without the state, it rejects the request.
- **Images.** Send each image in `images` as a data URL, such as `data:image/jpeg;base64,...`, or an HTTP(S) URL. Keep the data-URL prefix for JPEGs: bare base64 starts with `/`, which the loader treats as a file path, causing the request to fail. Images precede the state.

## 3. Advanced usage

### 3.1 Text decisions

Set `MODEL` to the checkpoint you selected in the wizard. The request works with either variant.

<Accordion title="Text decision example (Python)">

```python Example
import requests

MODEL = "Cloudflare/clef-flash"  # Or "Cloudflare/clef".

response = requests.post(
    "http://localhost:30000/v1/systemone",
    json={
        "model": MODEL,
        "state": "My Stripe integration keeps failing. I am losing sales. Please help ASAP.",
        "questions": {
            "routing": {
                "type": "choice",
                "instructions": "Which team should handle this request?",
                "criteria": {
                    "billing": "Charges and refunds",
                    "technical_support": "Integration errors",
                    "sales": "Questions about buying a product",
                },
            },
            "urgency": {"type": "noul", "instructions": "Does this message express urgency?"},
            "frustration": {
                "type": "score",
                "instructions": "How frustrated is the customer?",
                "criteria": ["Calm", "Frustrated but civil", "Very angry"],
            },
        },
    },
    timeout=60,
)
response.raise_for_status()
answers = response.json()["answers"]
print("Routing:", answers["routing"]["choice"])
print("Urgency:", answers["urgency"]["noul"])
print("Frustration:", answers["frustration"]["score"])
print("Usage:", response.json()["usage"])
```

</Accordion>

<Accordion title="Example output">

Captured with Clef Flash on one H200. Probabilities can vary with the model variant, hardware, and numerical backend.

```text Output
Routing: technical_support
Urgency: 0.9492946352021694
Frustration: 1.7297646970642042
Usage: {'input_tokens': 334, 'output_tokens': 0}
```

</Accordion>

## 4. GSM8K accuracy

[Decision Index 0.2.1](https://github.com/apolinario/decision-index/blob/9eb2dbe2a358004c8782c66e40a83ac07b953fec/docs/suite.md) evaluates all 1,319 GSM8K test problems with both four-choice and ten-choice questions, for 2,638 requests per configuration. The table reports accuracy across both formats through `/v1/systemone`.

| Model | [Reported](https://huggingface.co/Cloudflare/clef#results) | H200 | B200 | B300 |
|---|---:|---:|---:|---:|
| Clef | 80.8% | 80.71% | 80.59% | 80.59% |
| Clef Flash | 67.3% | 67.32% | 67.36% | 67.36% |

All runs use BF16 and TP=1 on one GPU.
