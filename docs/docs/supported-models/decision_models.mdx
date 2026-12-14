---
title: Decision models
description: Answer typed choice, score, and yes or no questions with a probability for every option from a chat model, without generating text.
---

`/v1/decisions` turns a chat model into a decision model. You send an input and a list of typed questions, and each answer comes back with the probability of every option, read from the model's next-token scores at the answer position. No text is generated and no output is parsed. It needs no special checkpoint: any generation model served with a Jinja chat template can answer, as long as the checks below pass for it.

<Note>
  `/v1/decisions` is an SGLang extension under `/v1`, like `/v1/score` and `/v1/rerank`. It is not part of the OpenAI API, so call it over HTTP rather than through an OpenAI SDK method.
</Note>

## Supported models

| Model | Example HuggingFace identifier | Notes |
| --- | --- | --- |
| **Qwen3.8-27B** | `Qwen/Qwen3.8-27B` | Validated on one H200 in BF16, with and without NEXTN speculative decoding. See the [model page](/cookbook/autoregressive/Qwen/Qwen3.8-27B). |
| **Qwen3.5-35B-A3B** | `Qwen/Qwen3.5-35B-A3B` | Validated on one H200 in BF16. See the [model page](/cookbook/autoregressive/Qwen/Qwen3.5). |

Other chat models are served when the answer labels are single tokens at the answer position and the answer does not start inside a reasoning block. The server checks these per request and returns a 400 that names the reason when one fails, see [Errors](#errors). It does not check how the chat template renders the question or where the template itself would put an answer, so inspect `prompt_token_ids` from `return_prompt_token_ids` before relying on a new model.

## Nemotron Decision

For deployment and request examples, see the [Nemotron Decision cookbook](/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision).

[NVIDIA-Nemotron-3.5-Decision-8B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
uses a trained prompt and fully bidirectional attention. Serve it through
`/v1/systemone` or `/v1/decisions`. With automatic memory sizing, the default prefill budget is
128K tokens on GPUs with at least 60 GiB of memory, or 16K when memory is smaller or unknown.
Setting `--mem-fraction-static` makes the default 16K because automatic activation-memory sizing
is skipped. An explicit `--max-prefill-tokens` overrides this default. Requests are still bounded
by the configured context and checkpoint input limit.

```bash Command
sglang serve \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
  --served-model-name decision-test
```

```python Example
import requests

response = requests.post(
    "http://127.0.0.1:30000/v1/systemone",
    json={
        "model": "decision-test",
        "state": {"ticket": "The service is down."},
        "questions": {
            "team": {
                "type": "choice",
                "instructions": "Which team should handle this ticket?",
                "criteria": {
                    "billing": "Payments and invoices",
                    "operations": "Service outages",
                },
            },
            "urgent": {"type": "noul", "instructions": "Does this need urgent attention?"},
        },
    },
    timeout=60,
)
response.raise_for_status()
print(response.json())
```

The server reads the checkpoint's `decision.json` and `decision_template.jinja`
for answer labels, prompt formatting, calibration temperatures and request
limits. Options retain their input order. Both endpoints reject unknown request fields
for this checkpoint. The BF16 checkpoint allows up to
512 questions per request, 2–501 options or score levels per question, and
131,072 input tokens per question. The server's context, prefill budget and
available KV capacity can impose a smaller limit. Longer inputs are rejected
without truncation or compaction.

For Nemotron Decision, `config.json` supplies `state_end_token_id` for the prompt
separator and `decision_attention_layout` for the default layout. Requests on
either API may override the layout through `read_kwargs.decision_attention_layout`.
Omitted or empty options use the server default, or `state_sees_own_question`
when the checkpoint has no setting. Unknown options and unsupported layouts
return HTTP 400. `state_sees_all_questions` is unsupported.
Packed reads (`state_sees_no_questions`) need a state separator and FP16/BF16
activations; they require no extra launch flag.

Each question gets a separate complete read by default, including its state.
Prefix caching and chunked prefill are disabled for this model. No output tokens
are generated. Images, speculative decoding and multi-token generation are unsupported.
ROCm serving is rejected because its default attention backend does not honor
this model's bidirectional attention.
For this checkpoint, `/v1/decisions` uses prompt format version 2, with the same
trained prompt and calibration as `/v1/systemone`. Generic chat models keep
version 1. An explicit `prompt_format_version` must match the served version.
The request `temperature` scales probabilities in addition to the checkpoint's
per-question calibration; it does not change `label_mass`.

For example, send the same ticket through `/v1/decisions`:

```python Example
response = requests.post(
    "http://127.0.0.1:30000/v1/decisions",
    json={
        "model": "decision-test",
        "input": {"ticket": "The service is down."},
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
            {"id": "urgent", "type": "yes_no", "question": "Does this need urgent attention?"},
        ],
    },
    timeout=60,
)
response.raise_for_status()
print(response.json())
```

Set `"read_kwargs": {"decision_attention_layout": "state_sees_no_questions"}`
in a request to share state tokens within each packed group on either API. State tokens attend only to the state; each question attends to the state
and itself, with positions restarting after the state. This can change probabilities
compared with separate full-attention reads. Groups must fit the complete-read
budget. Packing requires CUDA, FlashInfer, and FP16 or BF16 activations.
Input usage counts physical packed tokens. Packing also supports LoRA
adapters. It uses the existing eager path for multiple readout positions and cannot be
combined with `return_prompt_token_ids`, since token IDs do not encode its attention mask.
See the [cookbook](/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision#5-shared-state-packing)
for usage.

To use a LoRA adapter, add `--lora-paths task=/path/to/adapter` to the launch
command and set `"model": "decision-test:task"` in either endpoint's request. The
server infers the adapter rank and target modules from its config. Base and adapter requests
can share the same server. Other decision models keep their existing adapter
restrictions.

## Launch command

```bash Command
python -m sglang.launch_server \
  --model-path Qwen/Qwen3.8-27B \
  --host 127.0.0.1 --port 30000
```

No extra flag is needed. The same server keeps serving `/v1/chat/completions` and `/generate`, and decisions can run alongside that traffic. A server launched with `--enable-mis` or `--dllm-algorithm`, or one that uses a built-in conversation template instead of the tokenizer's Jinja template, refuses decisions.

## Example request

```python Example
import requests

URL = "http://127.0.0.1:30000"

response = requests.post(
    f"{URL}/v1/decisions",
    json={
        "input": "I've been trying to connect my Stripe account for 3 days and the integration keeps failing. I'm losing sales.",
        "questions": [
            {
                "id": "team",
                "type": "choice",
                "question": "Which team should handle this ticket?",
                "options": [
                    {"name": "billing", "description": "Payment or subscription issues"},
                    {"name": "technical", "description": "Bugs or integration problems"},
                    {"name": "sales", "description": "Pricing or account questions"},
                ],
            },
            {
                "id": "frustration",
                "type": "score",
                "question": "How frustrated is the customer?",
                "levels": ["Calm", "Frustrated but civil", "Very angry"],
            },
            {
                "id": "urgent",
                "type": "yes_no",
                "question": "The customer needs an answer today.",
            },
        ],
    },
    timeout=60,
)
response.raise_for_status()
for question_id, answer in response.json()["answers"].items():
    print(question_id, answer)
```

Each answer contains:

- `type`: the question type, `choice`, `score`, or `yes_no`.
- `probabilities`: one value per option name, level index, or `yes` and `no`, summing to 1. For a yes or no question, `probabilities["yes"]` is the answer.
- `choice` for a choice question (the most probable option) or `score` for a score question (the probability-weighted mean level index).
- `label_mass`: the full-vocabulary probability of the answer labels at the answer position. A low value means the model puts most of its probability outside the offered answers.

Questions are answered independently and scored together in one batch. To route the ticket in this example, send it to the chosen team, and hand it to a person when the top probability falls below a threshold you validate on your own labeled tickets.

## Image inputs

Both `/v1/decisions` and `/v1/systemone` accept an optional top-level `images` list. Each item uses the same image URL object as `image_url` in [vision chat requests](/docs/basic_usage/openai_api_vision), with `url` and optional `detail`, or is a string holding the `url` alone, such as a data URL or base64 image bytes. Use a vision-capable generation model with its vision encoder loaded and a Jinja template that accepts image parts. Some vision models serve text only unless the server is launched with `--enable-multimodal`. The native processor must expose image marker metadata, and a custom chat template is refused if it fails to preserve one complete marker per image. The server uses SGLang's existing image processor and vision encoder, placing the images in list order before the existing text in every question's user message.

Save an image as `screenshot.png` and send it to the server launched above:

```python Example
import base64
from pathlib import Path

import requests

response = requests.post(
    "http://127.0.0.1:30000/v1/decisions",
    json={
        "input": "Use the screenshot to answer the question.",
        "images": [{"url": base64.b64encode(Path("screenshot.png").read_bytes()).decode("ascii")}],
        "questions": [{"id": "menu", "type": "yes_no", "question": "A menu is visible."}],
    },
    timeout=60,
)
response.raise_for_status()
print(response.json()["answers"]["menu"])
```

You can also supply an image URL. On `/v1/systemone`, send the same `images` field over HTTP alongside `state` and its question map. Images are shared by all questions. Objects and arrays in `input` or `state` remain JSON text, and text-only prompt wording stays at version 1. Image requests are refused when `--allow-auto-truncate` is enabled because truncation could remove the answer position. `return_prompt_token_ids` is unsupported with images because token IDs alone cannot replay vision conditioning through `/v1/score`.

Image requests are also refused when `input`, `state` or a question contains the model's own image, video or audio marker text, because the processor would read that text as media. Each question of an image request is prepared and scheduled on its own, so a probability near a tie can differ slightly between identical requests. Launch the server with `--enable-deterministic-inference` when image answers must repeat exactly, as described in [deterministic inference](/docs/advanced_features/deterministic_inference).

## How answers are computed

The server renders each question as one user message with the model's chat template and thinking turned off, and labels the answers `A` to `Z` for options, `0` to `9` for levels, and `yes` and `no`. It checks that each label is one distinct token at the answer position, then runs one prefill pass per question through the scoring path of `/v1/score` and reads the next-token log-probabilities of the labels over the full vocabulary. For a yes or no question with log-probabilities `lp_yes` and `lp_no` and request temperature `T`:

- `probabilities["yes"] = exp(lp_yes / T) / (exp(lp_yes / T) + exp(lp_no / T))`, which equals a softmax of the two label logits divided by `T`, because the vocabulary normalizer cancels.
- `label_mass = exp(lp_yes) + exp(lp_no)`, which does not depend on `T`.

Choice and score questions work the same way over their labels. None of these values is a calibrated probability that the decision is correct. Validate any threshold on labeled data from your workload.

## Request and response reference

Request fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `input` | string, object, or array | What the questions are about. Objects and arrays are rendered as compact JSON. Must not be blank. |
| `images` | list of image URL objects, default empty | Images shared by all questions, in list order. See [Image inputs](#image-inputs). |
| `questions` | list of questions | At least one. Each question has a unique `id`, which keys its answer. |
| `temperature` | number above 0, default 1 | Divides the label logits before the softmax over the labels. It does not change `label_mass`. |
| `chat_template_kwargs` | object, default empty | Extra chat template arguments, applied after `--default-chat-template-kwargs`. The thinking toggle that the chat template or its reasoning parser names stays off in either case. |
| `prompt_format_version` | integer, optional | Pins the prompt wording. A server that serves another version returns 400. |
| `read_kwargs` | object, default null | Model-specific read options. Nemotron Decision accepts `decision_attention_layout`; other models reject nonempty options. |
| `return_prompt_token_ids` | boolean, default false | Adds `prompt_token_ids` and `label_token_ids` to each text-only answer. Unsupported with images. |
| `model` | string, optional | Echoed in the response, as `default` when omitted. Use `base:adapter` to select a LoRA adapter on Nemotron Decision checkpoints. Other models return 400. |

Question fields:

| Type | Fields | Labels |
| --- | --- | --- |
| `choice` | `id`, `question`, and `options`: 2 to 26 objects with a `name` and an optional `description` | `A` to `Z` in list order |
| `score` | `id`, `question`, and `levels`: 2 to 10 level descriptions, lowest first | `0` to `9` |
| `yes_no` | `id`, `question`, and optional `yes` and `no` descriptions | `yes` and `no` |

`question`, descriptions, and levels can also be JSON objects or arrays. Each question becomes one user message: the input, a blank line, the question line, one line per option, level, or described yes or no answer, and a closing instruction to answer with one label only. An option renders as `A: billing` or `A: billing - <description>`, a level as `0: <description>`, and a described yes or no answer as `yes: <description>`.

The response has `object` set to `decisions`, `model`, `prompt_format_version`, `answers` keyed by question id, and `usage` with `prompt_tokens` for all questions and `completion_tokens` 0.

## Errors

The request fails with HTTP 400 for:

- an unknown question type or an unknown field anywhere in the request
- option or level counts outside the ranges above
- a blank input, question, question id, or level
- a repeated question id, or option names that are blank, contain control or line break characters, or repeat another name after trimming and case folding
- a label that is not one distinct token at the answer position for the served tokenizer
- a prompt that does not fit the model's context length
- a chat template that always thinks before answering or starts every answer with a reasoning block, `chat_template_kwargs` that set the thinking toggle to anything but `false`, a rendered prompt that leaves a reasoning block open, or a model whose reasoning parser expects answers to start inside a reasoning block when the rendered prompt does not close one
- a `prompt_format_version` other than the served one, or a `model` that names a LoRA adapter on a model other than Nemotron Decision
- a server launched with `--enable-mis` or `--dllm-algorithm`, or one that uses a built-in conversation template, whether named with `--chat-template`, loaded from a JSON template file, or inferred from the model path
- a model whose chat route uses a built-in encoder instead of a chat template, a tokenizer that does not encode the rendered chat text back to the same ids, or a model that is not a generation model
- a chat template that raises an error for the question message, or a server launched with `--skip-tokenizer-init`
- a decision checkpoint such as [PPLX-Decider-v1-27B](/cookbook/autoregressive/Perplexity/PPLX-Decider-v1-27B), or a joint schema or pointer head checkpoint such as [Clef](/cookbook/autoregressive/Cloudflare/clef) or [Kev](/cookbook/autoregressive/Kev/kev), which answer through `/v1/systemone`

Errors about one question name its id or its position in `questions`.

## Pin and replay the prompt

The server owns the prompt wording of `/v1/decisions` and versions it. Every response carries `prompt_format_version`, and a change to the wording ships as a new version. Send `prompt_format_version` to fail loudly instead of receiving answers from different wording after a server upgrade.

To keep a text-only answer reproducible independently of the server's wording, ask for the scored ids and replay them through `/v1/score`, which only scores the ids you send:

```python Example
import requests

URL = "http://127.0.0.1:30000"

body = {
    "input": "The integration keeps failing.",
    "questions": [{"id": "urgent", "type": "yes_no", "question": "The customer needs an answer today."}],
    "prompt_format_version": 1,
    "return_prompt_token_ids": True,
}
answer = requests.post(f"{URL}/v1/decisions", json=body, timeout=60).json()["answers"]["urgent"]
replay = requests.post(
    f"{URL}/v1/score",
    json={
        "query": [],
        "items": [answer["prompt_token_ids"]],
        "label_token_ids": [answer["label_token_ids"]],
        "apply_softmax": True,
        "return_token_logprobs": True,
    },
    timeout=60,
).json()
print(answer["probabilities"], replay["scores"][0])
```

The replayed scores equal the answer's probabilities when both requests use the same `temperature` and run in the same cache state. If the decision set `temperature`, send the same value in the `/v1/score` body. A replay right after the decision reuses its cached prefix, so it can differ slightly, as described in [Reproducibility](#reproducibility).

## Thinking models

Qwen3.8-27B and Qwen3.5-35B-A3B think by default. `/v1/decisions` turns thinking off for every question, refuses a request that turns it back on, and refuses a rendered prompt that leaves a reasoning block open, so the answer is never read inside the reasoning. Chat requests to the same server keep the model's default, and launching with `--reasoning-parser qwen3` affects chat only.

## Reproducibility

These models mix full and linear attention. Answer probabilities can move by up to several hundredths (0.07 in our checks), and `label_mass` by up to about 0.14, between cold and prefix-cached requests and across batch compositions, while the chosen option stayed the same in our checks. On Qwen3.5-35B-A3B, `--disable-radix-cache` gave identical values across sequential repeats, at the cost of prefix reuse.

## Block-bidirectional checkpoints

Base Labs' [elephant-1](https://huggingface.co/baselabs/elephant-1) and [mammoth-1](https://huggingface.co/baselabs/mammoth-1) are trained with a block-bidirectional mask on their full-attention layers, declared as `modeling_overrides.attention.full_attention: "block_bidirectional"` in `config.json`. The state tokens attend to each other in both directions without seeing the question, the question tokens attend to the whole prompt, and the linear-attention (GDN) layers stay causal. SGLang does not read this declaration: a default launch serves these checkpoints with causal attention, which is not what they were trained for. To get the trained mask, launch with the Triton attention backend and send the boundary with every request.

```bash Command
python -m sglang.launch_server \
  --model-path baselabs/elephant-1 \
  --attention-backend triton \
  --host 127.0.0.1 --port 30000
```

The boundary is `bidir_prefix_len`, a `/generate` field holding the number of prompt tokens in the state block. Build the prompt on the client as state tokens followed by question tokens in the checkpoint's trained chat format with thinking disabled, so the boundary falls on a token edge, and normalize the option-letter logprobs (`A`, `B`, and so on) returned at the answer position:

```python Example
import json
import math
import requests
from transformers import AutoTokenizer

MODEL = "baselabs/elephant-1"
URL = "http://127.0.0.1:30000"
tokenizer = AutoTokenizer.from_pretrained(MODEL)

state_json = json.dumps(
    {"ticket": "I was charged twice for a single order. Please refund the duplicate charge."},
    indent=2,
)
state_text = (
    "<|im_start|>system\n"
    "Apply the question to the state. Choose exactly one of the listed options. "
    "Respond with only its uppercase letter, with no explanation or reasoning.<|im_end|>\n"
    "<|im_start|>user\n"
    f"<state>\n{state_json}\n</state>\n\n"
)
question_text = (
    "Question: Which support team should handle this ticket?\n\n"
    "Options:\n"
    "A. billing: payment issues and refunds\n"
    "B. technical: software faults\n\n"
    "Answer with one letter: A, B.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
state_ids = tokenizer.encode(state_text, add_special_tokens=False)
question_ids = tokenizer.encode(question_text, add_special_tokens=False)
choices = ["billing", "technical"]
slot_ids = [tokenizer.encode(letter, add_special_tokens=False)[0] for letter in ("A", "B")]

result = requests.post(
    f"{URL}/generate",
    json={
        "input_ids": state_ids + question_ids,
        "bidir_prefix_len": len(state_ids),
        "sampling_params": {"max_new_tokens": 0},
        "return_logprob": True,
        "token_ids_logprob": slot_ids,
    },
    timeout=60,
).json()
lp = {tid: val for val, tid, _ in result["meta_info"]["output_token_ids_logprobs"][0]}
values = [lp[tid] for tid in slot_ids]
weights = [math.exp(v - max(values)) for v in values]
probs = dict(zip(choices, [w / sum(weights) for w in weights]))
print(probs)
```

Questions over the same state share its KV cache: a finished request keeps the KV of its whole state block, and the radix cache reuses a state block only when it matches in full, so send the same `state_ids` and the same `bidir_prefix_len` for every question, and keep the prompt inside `--chunked-prefill-size`, because a block-bidirectional prompt is never split across chunks. Where the server cuts chunks on a fixed alignment, the prompt must also fit `--chunked-prefill-size` rounded down to it. A prompt the empty KV pool cannot hold whole is refused, and on a PD prefill server so is one it cannot hold beside the handoff token. Under PD disaggregation, a router in front of the servers must forward `bidir_prefix_len`: the sglang-router PD router drops it and serves the request causally, even with an invalid boundary. The decode server omits the label logprobs (`token_ids_logprob`) and the in-tree `sgl-router` PD path merges only `input_token_logprobs` into the decode response, so PD clients read the labels from the prefill server's response. A PD decode server that would rebootstrap a retracted bidir request, as a pause in retract mode does, aborts it with a retryable 503. On a hybrid checkpoint, a state-only prefill (`len(prompt) == bidir_prefix_len` with `max_new_tokens == 0`) caches the GDN state directly at `bidir_prefix_len` for any length under `--mamba-radix-cache-strategy no_buffer`, and under extra-buffer tracking (`extra_buffer` or `extra_buffer_lazy`) once the state reaches at least one prefill checkpoint grid (64 tokens by default, with speculative decoding disabled for off-grid lengths; shorter states keep full-attention KV only), while requests that also carry question tokens keep full-attention KV only (no GDN state) under `no_buffer`, and under extra-buffer tracking cache GDN state on that grid inside the state block so a warm hit recomputes less than one grid of state tokens (at most 63 by default) before the question, or resumes from an earlier checkpoint or the start when evicted. Decode and speculative verify steps keep the cached state-block GDN checkpoint intact. When prefill CUDA graphs are enabled, batches prefilling a `bidir_prefix_len` request run eagerly while causal batches and decode steps keep using captured graphs. `bidir_prefix_len` is refused with another attention backend, with `--page-size` above 1, with a positive sliding window (except on an all-full-attention `BeamForCausalLM`), chunked-local attention, sliding-window KV pools from a model or speculative draft, or `IQuestLoopCoder`, `JetNemotron`, and `JetVLM` models, with MiniMax-M3 sparse attention models, with non-causal, bidirectional-decoder, non-generation, encoder-decoder, or `--dllm-algorithm` models (such as `PPLX-Decider-v1.1-27B` and `HrmText`), with FlexKV (`--enable-flexkv` or `--radix-cache-backend flexkv`), with LMCache (`--enable-lmcache`), with EAGLE/NEXTN speculative decoding (`EAGLE`, `EAGLE3`, `NEXTN`, `FROZEN_KV_MTP`), with `--enable-deterministic-inference`, with DCP, with `--enable-two-batch-overlap`, through the Rust HTTP frontend (`SGLANG_RUST_SERVER=1`), with legacy `session_params`, with `input_embeds`, and with multimodal input. A prompt that `--allow-auto-truncate` would cut is refused without truncation. With parallel sampling (`n > 1`), pass `bidir_prefix_len` as a scalar or omit it, because per-prompt lists are rejected. `/v1/score`, `/v1/decisions`, and `/v1/systemone` do not take the field, and the example above reads the option-letter slot logprobs directly from the language-model head (uncalibrated `slot_lm` readout).

## System One compatible API

`POST /v1/systemone` serves the same decisions in the request and response shape of the System One API, with a `state`, a map of `noul`, `choice`, and `score` questions keyed by your ids, and one answer per id. Clients written for that API, including the official TypeSafe SDKs, get decisions by pointing their base URL at the server, with the exceptions listed below. For ordinary generation models, the route uses the same rendering, label checks, and scoring as `/v1/decisions`, and refuses the same servers, chat templates, and prompts, listed in [Errors](#errors). Its request fields are checked as described below. A decision checkpoint such as [PPLX-Decider-v1-27B](/cookbook/autoregressive/Perplexity/PPLX-Decider-v1-27B) instead gets the prompt, answer codes, and calibrated temperature it was trained with. When its `decision_config.json` sets `attention_mode` to `noncausal_full_attention`, as [PPLX-Decider-v1.1-27B](/cookbook/autoregressive/Perplexity/PPLX-Decider-v1.1-27B) does, its full-attention layers read the whole prompt, and the server turns off the radix cache and chunked prefill, which would show those layers only part of it. A joint schema checkpoint such as [Clef](/cookbook/autoregressive/Cloudflare/clef) answers all questions from one prompt in one prefill, scored by its joint schema head, and does not use the chat template. A pointer head checkpoint such as [Kev](/cookbook/autoregressive/Kev/kev) answers each question from its own prompt after the shared state, scored by its pointer head, and does not use the chat template either.

```bash Command
pip install typesafe-sdk
```

```python Example
from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

# A server started without --api-key accepts any key, so a placeholder works.
client = TypeSafeClient(base_url="http://127.0.0.1:30000", api_key="unused")
result = client.system_one(
    "I've been trying to connect my Stripe account for 3 days and the integration keeps failing.",
    {
        "team": Choice(
            instructions="Which team should handle this ticket?",
            criteria={"billing": None, "technical": "Bugs or integration problems", "sales": None},
        ),
        "urgent": Noul(instructions="The customer needs an answer today."),
        "frustration": Score(
            instructions="How frustrated is the customer?",
            criteria=["Calm", "Frustrated but civil", "Very angry"],
        ),
    },
)
for name, answer in result.answers.items():
    print(name, answer)
```

What to expect from this route:

- Any `model` name is accepted, including the SDK default `jev-latest`. On Nemotron Decision checkpoints, `base:adapter` selects a loaded LoRA adapter, and other models reject the `base:adapter` form with 400. The response `model` is always the served model.
- A `noul` answer is the probability of yes. A `choice` answer has the most probable option and a `score` answer the probability-weighted mean level, each with `probabilities` and `confidence`, and a score answer echoes its levels in `legend`.
- `confidence` follows the formulas TypeSafe publishes for its adapter. It is a statistic of the returned probabilities, which are renormalized over the answer labels and ignore probability outside them. It is not calibrated, it can read 0 for a score split between distant levels, and thresholds tuned on another provider may not transfer.
- For a model scored with answer-label tokens, each answer also carries `x_label_mass`, the full-vocabulary probability of its labels, which `/v1/decisions` returns as `label_mass`. The Python SDK drops fields it does not define, so read it from `result.raw_http_response.json()`. Decision checkpoints and joint schema checkpoints omit it, because their readout or head scores only the answers.
- A choice takes 1 to 255 options and a score 1 to 10 levels. Option names that are blank, contain control or line break characters, or repeat another name after trimming and case folding are refused, and so are blank or null levels, as on `/v1/decisions`.
- For general generation models that score answer labels, options beyond 26 get two-letter labels (`AA`, `AB`, and so on), each checked to be one token for the served tokenizer. These labels include common words and have unequal priors, so answers can depend on option order. Supporting more than 26 options also requires a Hugging Face tokenizer that reports its added tokens and a compatible chat-template boundary, as the Qwen models have with `</think>`. Without those properties, these models are limited to 26 options. Clef's joint schema head scores the options directly and does not use letter labels.
- `instructions` are optional. For general generation models, a choice or score question without them drops its question line; Clef uses the question id as its instructions. A `noul` question is answered from its `true` and `false` descriptions, and one with neither descriptions nor instructions, such as the SDK's bare `Noul()`, is refused.
- Unknown top-level fields are ignored. Unknown keys inside a question or inside `noul` criteria are refused, and so are the `/v1/decisions` fields `temperature`, `prompt_format_version`, and `return_prompt_token_ids` with any value other than null. `images` is accepted as an SGLang extension. Clef rejects nonempty `chat_template_kwargs` because it uses the prompt its head was trained with; other models check this field against their own template rules.
- Unlike `/v1/decisions`, an empty `state` and empty or blank question ids are accepted, as the System One schema allows.
- Invalid requests return 422 with the location of the error, other refusals return 400, and neither is retried by the SDKs.
- `usage.input_tokens` counts the prompt of every question, so the state is counted once per question, or once for a joint schema checkpoint, and `usage.output_tokens` is 0.
- The SDKs' `models.list()` and response `request_id` are not supported, because `GET /v1/models` keeps its OpenAI format and no request id header is sent.
- The SDKs time out after 10 seconds and retry, so raise their timeout for requests with many questions over a long state. A request whose client gives up still finishes its encoding and part of its prefill, so each retry repeats at least the encoding.

## Build decisions without `/v1/decisions`

When you need your own prompt or labels, build the prompt on the client and score it through `/v1/score`, which takes token ids and one label list per item. This needs `transformers` and `jinja2` on the client. Every label must be exactly one token at the answer position:

```python Example
import requests
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3.8-27B"
URL = "http://127.0.0.1:30000"
tokenizer = AutoTokenizer.from_pretrained(MODEL)

options = ["billing", "technical", "sales"]
letters = ["A", "B", "C"]
prompt = (
    "I've been trying to connect my Stripe account for 3 days and the integration keeps failing.\n\n"
    "Question: Which team should handle this ticket?\n"
    + "\n".join(f"{letter}: {name}" for letter, name in zip(letters, options))
    + "\nAnswer with the letter of one option only."
)
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False, tokenize=False
)
input_ids = tokenizer.encode(text, add_special_tokens=False)
label_ids = []
for letter in letters:
    ids = tokenizer.encode(text + letter, add_special_tokens=False)
    if ids[: len(input_ids)] != input_ids or len(ids) != len(input_ids) + 1:
        raise ValueError(f"Label {letter} is not one token at the answer position")
    label_ids.append(ids[-1])

scores = requests.post(
    f"{URL}/v1/score",
    json={"query": [], "items": [input_ids], "label_token_ids": [label_ids], "apply_softmax": True},
    timeout=60,
).json()["scores"][0]
print(dict(zip(options, scores)))
```

`enable_thinking=False` renders a closed think block, so the answer token follows it directly. Do not score a prompt that leaves the think block open, because the scored position then falls inside the reasoning.

Structured output gives the same decision through generation. A one-token regex such as `(A|B|C)` with `temperature` 0 and logprobs returns probabilities renormalized over the labels, equal to the `/v1/score` values for one-character labels in the same cache state. A JSON schema with `enum` fields fills several fields in one response, but gives no clean per-option probability, because an enum value can span several tokens. See [Structured outputs](/docs/advanced_features/structured_outputs) for the request formats.

## Limitations

- Labels must be one token at the answer position. `/v1/decisions` assigns one-token labels for you, and a client-built prompt must do the same.
- For `yes_no`, `label_mass` counts only the lowercase `yes` and `no` tokens. The model also puts probability on `Yes` and `No`, so this value reads lower than for choice and score questions even on clear cases, while `probabilities["yes"]` is unaffected.
- The server tells from the chat template and its reasoning parser whether answers could start inside a reasoning block, using the parser's reasoning tags in the generation prompt and in the template's own rendering of a finished answer. Reasoning that shows neither is not detected, so check `prompt_token_ids` for such a model. Some templates of models that do not reason still contain reasoning tags without ever closing a block in the generation prompt, and those models are refused.
- A default temperature in `--preferred-sampling-params` can reach scoring requests and scale both the probabilities and `label_mass` when a decision shares a batch with generation or runs under speculative decoding. Leave it unset for decisions.
- The server tokenizes each question's full prompt once on the HTTP event loop, as `/v1/score` does for its items, and lets other requests run between questions. Tokenizers whose label check falls back to the full prompt encode it once more per label.
- A decision takes a single `input`, not a chat history. To decide about a conversation, pass the history as the input text or as a JSON array.
