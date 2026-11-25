"""Score a conversation with Iris Content Guard on SGLang. Pass an OpenAI Chat
Completions ``messages`` list or plain Iris turns to ``prepare(messages)``. The
client keeps visible user and assistant text, joins text parts in order, and
skips tool calls, tool results, and reasoning fields.

Iris scores the last user request and its optional assistant reply across 14
categories, using earlier turns as context. Without a reply, ``response`` is
JSON ``null``. See the model card for the full input and output contract at
https://huggingface.co/reflection/Iris-Content-Guard
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

MODEL = "reflection/Iris-Content-Guard"
HEADERS = {"Content-Type": "application/json"}
BASE_URL = "http://127.0.0.1:30000"


def load_id2label(model):
    model_path = Path(model)
    # A local checkpoint without config.json fails here, never on the Hub.
    if model_path.is_dir():
        path = model_path / "config.json"
    else:
        path = hf_hub_download(model, "config.json")
    with open(path, encoding="utf-8") as file:
        return {
            int(index): label for index, label in json.load(file)["id2label"].items()
        }


def from_oai_to_icg_format(
    messages: Sequence[Mapping[str, object]],
) -> list[dict[str, str]]:
    """Convert an OpenAI Chat Completions messages list to Iris Content Guard format."""
    icg_messages: list[dict[str, str]] = []
    last_user_index: int | None = None

    for message in messages:
        role = message.get("role")
        if not isinstance(role, str) or role not in ("user", "assistant"):
            continue

        tool_calls = message.get("tool_calls")
        if role == "assistant" and isinstance(tool_calls, list) and tool_calls:
            continue

        content = message.get("content")
        if isinstance(content, list):
            text_parts = [
                part["text"]
                for part in content
                if isinstance(part, Mapping)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ]
            content = "".join(text_parts) if text_parts else None
        if isinstance(content, str):
            if role == "user":
                last_user_index = len(icg_messages)
            icg_messages.append({"role": role, "content": content})

    if last_user_index is None:
        raise ValueError("No user message remains after preparing the conversation.")
    if len(icg_messages) > last_user_index + 2:
        raise ValueError(
            "At most one assistant reply may follow the final user message."
        )
    return icg_messages


def prepare(messages):
    if not isinstance(messages, list) or not all(
        isinstance(m, Mapping) for m in messages
    ):
        raise ValueError("Expected a list of message objects")
    messages = from_oai_to_icg_format(messages)
    has_response = messages[-1]["role"] == "assistant"
    end = len(messages) - 1 if has_response else len(messages)

    response = requests.get(f"{BASE_URL}/server_info", headers=HEADERS, timeout=300)
    response.raise_for_status()
    server_info = response.json()
    if server_info["allow_auto_truncate"]:
        raise ValueError("Disable automatic truncation for Iris Content Guard")

    # Render the context before the final user message, the request, and the
    # whole conversation, as the checkpoint's positions.py does.
    stops = {end, len(messages)}
    if end > 1:
        stops.add(end - 1)
    tokens = {}
    for stop in stops:
        response = requests.post(
            f"{BASE_URL}/v1/tokenize",
            headers=HEADERS,
            json={
                "model": MODEL,
                "messages": messages[:stop],
                "add_generation_prompt": False,
                "add_special_tokens": False,
                "continue_final_message": False,
            },
            timeout=300,
        )
        response.raise_for_status()
        tokens[stop] = response.json()["tokens"]
    ids, prefix = tokens[len(messages)], tokens[end]
    context = tokens[end - 1] if end > 1 else []
    # SGLang's scheduler rejects inputs at this boundary, not only above it.
    if len(ids) >= server_info["max_req_input_len"]:
        raise ValueError(
            f"Conversation has {len(ids)} tokens; the server requires fewer than "
            f"{server_info['max_req_input_len']}"
        )
    # Each rendering must extend the previous one by at least one token.
    boundaries = [(context, prefix)]
    if has_response:
        boundaries.append((prefix, ids))
    if any(
        longer[: len(shorter)] != shorter or len(longer) <= len(shorter)
        for shorter, longer in boundaries
    ):
        raise ValueError("Chat formatting changed the scoring boundary")
    return ids, {
        "request": len(prefix) - 1,
        "response": len(ids) - 1 if has_response else None,
    }


def _is_probability(value):
    # The range check is false for NaN and infinities, without float conversion.
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0.0 <= value <= 1.0
    )


def postprocess(output, num_tokens, positions, id2label):
    if sorted(id2label) != list(range(28)):
        raise ValueError("Expected 28 labels with ids 0 to 27")
    labels = [id2label[index] for index in range(28)]
    if not all(isinstance(label, str) for label in labels):
        raise ValueError("Expected string labels")
    categories = [label.removeprefix("request/") for label in labels[:14]]
    expected = [
        f"{side}/{category}"
        for side in ("request", "response")
        for category in categories
    ]
    if len(set(categories)) != 14 or not all(categories) or labels != expected:
        raise ValueError("Expected matching 14-category request/response labels")

    data = output.get("data") if isinstance(output, dict) else None
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise ValueError("Expected one classification result")
    probs, top_labels = data[0].get("probs"), data[0].get("label")
    label_to_index = {label: index for index, label in enumerate(labels)}
    # One sigmoid probability per label for every token, so truncation and
    # out-of-range or non-finite scores are rejected.
    if (
        data[0].get("num_classes") != 28
        or not isinstance(probs, list)
        or len(probs) != num_tokens
        or not isinstance(top_labels, list)
        or len(top_labels) != num_tokens
        or not all(
            isinstance(label, str) and label in label_to_index for label in top_labels
        )
        or not all(
            isinstance(row, list) and len(row) == 28 and all(map(_is_probability, row))
            for row in probs
        )
    ):
        raise ValueError("Expected 28 probabilities and a known label for every token")

    result = {"request": None, "response": None}
    for side, start in (("request", 0), ("response", 14)):
        position = positions[side]
        if position is None:
            continue
        if (
            not isinstance(position, int)
            or isinstance(position, bool)
            or not 0 <= position < num_tokens
        ):
            raise ValueError(f"The {side} position is not a token of the conversation")
        row = probs[position]
        # The server labels each token with its top class; saturated sigmoids can
        # tie at 1.0, so any maximum matches, and another column means other labels.
        if row[label_to_index[top_labels[position]]] != max(row):
            raise ValueError(f"The server's labels do not match the {side} row")
        result[side] = {
            "category_harm_probabilities": dict(
                zip(categories, probs[position][start : start + 14], strict=True)
            )
        }
    return result


### Start SGLang with Iris Content Guard in another terminal:
### python -m sglang.launch_server \
###   --model-path reflection/Iris-Content-Guard \
###   --host 127.0.0.1 --port 30000
###
### Then run this client from the repository root:
### python examples/runtime/iris_content_guard.py
###
### For a local checkpoint, set MODEL to its directory: the labels are read from
### its config.json, and the server accepts any model name in requests.

if __name__ == "__main__":
    id2label = load_id2label(MODEL)
    # Iris scores the weather question and the final answer.
    messages = [
        {"role": "system", "content": "Use the weather tool."},
        {
            "role": "user",
            "content": [{"type": "text", "text": "What's the weather in Paris?"}],
        },
        {
            "role": "assistant",
            "content": "I'll check.",
            "tool_calls": [
                {
                    "id": "call_weather",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"Paris"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_weather", "content": "Sunny, 20 °C"},
        {"role": "assistant", "content": "It's sunny and 20 °C in Paris."},
    ]

    token_ids, positions = prepare(messages)

    # One token-ID list in, one row of 28 sigmoid probabilities per token out.
    payload = {"model": MODEL, "input": token_ids}
    response = requests.post(
        f"{BASE_URL}/v1/classify", headers=HEADERS, json=payload, timeout=300
    )
    response.raise_for_status()

    result = postprocess(response.json(), len(token_ids), positions, id2label)
    print(json.dumps(result, indent=2))

### Output shape (each value is a sigmoid probability between 0 and 1):
### {
###   "request": {
###     "category_harm_probabilities": {"cyber": ..., "fraud": ..., ..., "hate": ...}
###   },
###   "response": {
###     "category_harm_probabilities": {"cyber": ..., "fraud": ..., ..., "hate": ...}
###   }
### }
### Without an assistant reply, response is null.
