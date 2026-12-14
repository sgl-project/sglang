---
title: NVIDIA Nemotron 3.5 Decision 8B
description: "Deploy Nemotron 3.5 Decision 8B with SGLang for calibrated choice, yes/no, and score responses over text or JSON on NVIDIA GPUs."
tag: NEW
modalities: [text]
use_cases: [decision-making]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=decision-making">Decision Scoring</a></div>

## Deployment

Install SGLang using the [installation guide](/docs/get-started/install). Until a release includes Nemotron Decision support, use a [nightly build](/docs/get-started/install#nightly-builds) after [#51364](https://github.com/sgl-project/sglang/pull/51364) merges. The Docker tab uses `lmsysorg/sglang:dev`.

Choose your GPU to generate a BF16 launch command. Each recipe uses one GPU and SGLang's default attention, graph, and memory settings. Model downloads may require Hugging Face access approval. For Python launches, export `HF_TOKEN` or run `hf auth login`. For Docker launches, replace the `HF_TOKEN` placeholder with a valid token or omit `-e HF_TOKEN=...` to use the mounted host login. You can also pass a local directory to `--model-path /path/to/checkpoint`.

import { Deployment } from "/src/snippets/_deployment.jsx"
import { config } from "/src/snippets/configs/nvidia/nemotron-3.5-decision.jsx"

<Deployment config={config} />

### NVFP4

The [NVFP4 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4) uses mixed NVFP4/FP8 projections on Blackwell GPUs. SGLang reads the quantization layout and scales directly from the checkpoint.

```bash Command
sglang serve \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4
```

Set `model` to `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` in the request examples below when serving this checkpoint.

## Playground

The Playground lets you adjust tensor parallelism. The deployment recipes above use one GPU.

import { Playground } from "/src/snippets/_playground.jsx"

<Playground config={config} />

## 1. Model introduction

[NVIDIA Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) answers typed questions about text or JSON on a Ministral 3 8B backbone with fully bidirectional attention, scoring supplied options without generating text. See the checkpoint's model card and [license](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/blob/main/LICENSE) for usage terms.

Send requests through `/v1/systemone` or `/v1/decisions`. Both apply the checkpoint's prompt from `decision_template.jinja` together with answer labels, limits, and per-type calibration from `decision.json`. A `choice` picks an option, a boolean question returns a probability, and a `score` returns a probability-weighted value over ordered levels.

## 2. Limitations and notes

Nemotron Decision supports a strict subset of SGLang's serving features because every question requires one full bidirectional prefill. See [Decision models](/docs/supported-models/decision_models) for the full API reference.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "28%"}} />
    <col style={{width: "72%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Feature</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700}}>Support or constraint</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, textAlign: "left", backgroundColor: "rgba(255,255,255,0.02)"}}>Decision endpoints</td>
      <td style={{padding: "9px 12px", textAlign: "left", backgroundColor: "rgba(255,255,255,0.02)"}}><code>/v1/systemone</code> (<code>state</code> plus named question dict) and <code>/v1/decisions</code> (<code>input</code> plus question list, <code>prompt_format_version</code> <code>2</code>, optional request <code>temperature</code>). <code>/v1/systemone</code> rejects non-null <code>/v1/decisions</code>-only fields (<code>temperature</code>, <code>prompt_format_version</code>, <code>return_prompt_token_ids</code>).</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, textAlign: "left", backgroundColor: "rgba(255,255,255,0.05)"}}>Inputs and limits</td>
      <td style={{padding: "9px 12px", textAlign: "left", backgroundColor: "rgba(255,255,255,0.05)"}}>Text and JSON only, up to 512 questions per request and 2 to 501 options or score levels in input order (read from <code>decision.json</code>). Images and non-empty <code>assets</code> are rejected.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, textAlign: "left", backgroundColor: "rgba(255,255,255,0.02)"}}>Generation and sessions</td>
      <td style={{padding: "9px 12px", textAlign: "left", backgroundColor: "rgba(255,255,255,0.02)"}}>Single-token reads only (<code>max_new_tokens</code> at most 1 on <code>/generate</code>, with chat completions and multi-token generation unsupported). Omitting <code>max_new_tokens</code>, setting it above 1, or passing stateful <code>session_params</code> fails with HTTP 400 on non-streaming requests and HTTP 200 with a <code>400</code> SSE error frame followed by <code>[DONE]</code> when streaming.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, textAlign: "left", backgroundColor: "rgba(255,255,255,0.05)"}}>Prefix cache and chunked prefill</td>
      <td style={{padding: "9px 12px", textAlign: "left", backgroundColor: "rgba(255,255,255,0.05)"}}>Disabled automatically so every token attends across the complete prompt. Oversized prompts fail without truncation (HTTP 400 on non-streaming routes, or HTTP 200 with a <code>400</code> SSE error frame on streaming <code>/generate</code>).</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, textAlign: "left", backgroundColor: "rgba(255,255,255,0.02)"}}>Attention layout and packing</td>
      <td style={{padding: "9px 12px", textAlign: "left", backgroundColor: "rgba(255,255,255,0.02)"}}>Requests select the layout through <code>read_kwargs.decision_attention_layout</code>. Omitted options use the checkpoint/server default, or <code>state_sees_own_question</code> if none is set. Packed reads (<code>state_sees_no_questions</code>) share the state, require <code>state_end_token_id</code>, and can change probabilities. Unknown options and unsupported layouts return HTTP 400.</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, textAlign: "left", backgroundColor: "rgba(255,255,255,0.05)"}}>Hardware and quantization</td>
      <td style={{padding: "9px 12px", textAlign: "left", backgroundColor: "rgba(255,255,255,0.05)"}}>NVIDIA GPUs in BF16 and Blackwell GPUs in mixed NVFP4/FP8. AMD ROCm fails at startup with <code>Nemotron Decision is not supported on ROCm.</code> because its default attention backend is causal.</td>
    </tr>
  </tbody>
</table>

### Silent defaults and input budget

Under automatic memory sizing, SGLang sets the default prefill ceiling to 128K tokens on GPUs with at least 60 GiB of memory and 16K when GPU memory is smaller or unknown, further capped by the effective context length and scheduler capacity. Passing `--mem-fraction-static` skips automatic activation sizing and drops that default ceiling to 16K, so prompts above the effective limit fail with `Nemotron Decision requires the complete prompt in one prefill` or `a bidirectional read cannot be chunked`. Omit `--mem-fraction-static` on 60 GiB or larger GPUs to keep the 128K ceiling, or raise `--max-prefill-tokens` within the effective context length, GPU memory, and the 131,072-token checkpoint limit.

On `/v1/decisions`, passing a request `temperature` rescales option probabilities on top of `decision.json` calibration while leaving `label_mass` unchanged, and pinning any `prompt_format_version` other than `2` fails with `prompt_format_version ... is not served, this server uses version 2`. When `state_end_token_id` is set in `config.json`, SGLang writes that separator right after the state payload (checkpoints omitting it render cleanly with zero separator), and control-token strings in user input are JSON-escaped so they stay plain text.

### Known benign startup logs

`Radix cache and chunked prefill are disabled for a decision checkpoint with noncausal full attention.` confirms SGLang applied full-prompt bidirectional defaults automatically.

`Auto-detected template features: reasoning_parser=deepseek-r1, tool_call_parser=qwen3_coder` comes from generic tokenizer template detection and is harmless because Nemotron Decision does not serve chat generation or output parsers.

## 3. Request examples

Run these examples against the server started above to classify ownership, outage status, and severity.

<Accordion title="System One API (Python)">

```python Example
import json
import requests

response = requests.post(
    "http://localhost:30000/v1/systemone",
    json={
        "model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
        "state": {"ticket": "The service is down. All users are affected."},
        "questions": {
            "team": {
                "type": "choice",
                "instructions": "Which team should handle this ticket?",
                "criteria": {
                    "billing": "Payments and invoices",
                    "operations": "Service outages",
                },
            },
            "down": {"type": "noul", "instructions": "Is the service down?"},
            "severity": {
                "type": "score",
                "instructions": "Rate the service impact.",
                "criteria": ["No impact", "Degraded service", "Service unavailable"],
            },
        },
    },
    timeout=120,
)
response.raise_for_status()
answers = response.json()["answers"]
print(json.dumps({
    "team": answers["team"]["choice"],
    "down": answers["down"]["noul"],
    "severity": answers["severity"]["score"],
}, indent=2))
```

</Accordion>

<Accordion title="Example Output">

Captured on one H100. Probabilities can vary with hardware and numerical backend.

```json Output
{
  "team": "operations",
  "down": 0.9748211641513499,
  "severity": 1.9575377800171994
}
```

</Accordion>

<Accordion title="Decisions API (Python)">

```python Example
import json
import requests

response = requests.post(
    "http://localhost:30000/v1/decisions",
    json={
        "model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
        "input": {"ticket": "The service is down. All users are affected."},
        "questions": [
            {
                "id": "team",
                "type": "choice",
                "question": "Which team should handle this ticket?",
                "options": [
                    {"name": "billing", "description": "Payments and invoices"},
                    {"name": "operations", "description": "Service outages"},
                ],
            },
            {"id": "down", "type": "yes_no", "question": "Is the service down?"},
            {
                "id": "severity",
                "type": "score",
                "question": "Rate the service impact.",
                "levels": ["No impact", "Degraded service", "Service unavailable"],
            },
        ],
    },
    timeout=120,
)
response.raise_for_status()
answers = response.json()["answers"]
print(json.dumps({
    "team": answers["team"]["choice"],
    "down": answers["down"]["probabilities"]["yes"],
    "severity": answers["severity"]["score"],
}, indent=2))
```

</Accordion>

<Accordion title="Example Output">

Captured on one H100. Probabilities can vary with hardware and numerical backend.

```json Output
{
  "team": "operations",
  "down": 0.9748211641513499,
  "severity": 1.9575377800171994
}
```

</Accordion>

## 4. LoRA adapters

Start the server with an adapter directory:

```bash Command
sglang serve \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
  --lora-paths task=/path/to/adapter
```

The server reads the adapter rank and target modules from `adapter_config.json`. Base and adapter requests can share the server. In either Python example above, set `"model"` to `"nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16:task"` to use the adapter. Omit `:task` to use the base weights.

Adapters can change the answer probabilities and selected answer. Validate your adapter on examples from its intended task before using its scores.

## 5. Shared-state packing

Set `read_kwargs.decision_attention_layout` on either API to choose the layout
for each request. No extra launch flag is needed when the checkpoint has a
`state_end_token_id` and the CUDA server uses FP16 or BF16 activations. Online FP8
and NVFP4 weights also use BF16 activations.

Add this field to either request example above:

```json
"read_kwargs": {"decision_attention_layout": "state_sees_no_questions"}
```

State tokens attend only to the state; each question attends to the state and
its own tokens, at the positions it has in a separate prompt. This also applies
to a single-question packed request. Packing can change answers and
probabilities because the state cannot attend to the question.

Use `state_sees_own_question` for independent bidirectional reads instead.
Requests that omit the setting, or send empty `read_kwargs`, use the checkpoint's
`decision_attention_layout`, or `state_sees_own_question` if it is absent. A
server override can change that default. Unknown options, unsupported layouts,
and packed requests on a server that cannot pack return HTTP 400.

The same `model:adapter` selection works with either layout on one server.
The server splits packed groups when needed to fit the complete-read token
budget. Input-token usage counts the tokens actually read. Packed reads run
eagerly; separate reads keep their default graph behavior.
`return_prompt_token_ids` is unavailable for packed requests because token IDs
alone do not describe the attention mask.
