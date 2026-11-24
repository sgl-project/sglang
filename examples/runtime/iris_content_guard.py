"""Send conversation token IDs to /v1/classify and select the request and reply scores."""

import json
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


def prepare(messages):
    if not isinstance(messages, list):
        raise ValueError("Messages must be a list")
    prepared = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Each message must be an object")
        role = message.get("role")
        if role == "thinking":
            continue
        content = message.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise ValueError("Use user/assistant messages with string content")
        prepared.append({"role": role, "content": content})
    messages = prepared
    end = max((i + 1 for i, m in enumerate(messages) if m["role"] == "user"), default=0)
    if not end or len(messages) > end + 1:
        raise ValueError("End with a user request and at most one assistant reply")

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
    if end < len(messages):
        boundaries.append((prefix, ids))
    if any(
        longer[: len(shorter)] != shorter or len(longer) <= len(shorter)
        for shorter, longer in boundaries
    ):
        raise ValueError("Chat formatting changed the scoring boundary")
    return ids, {
        "request": len(prefix) - 1,
        "response": len(ids) - 1 if end < len(messages) else None,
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
    messages = [
        {"role": "user", "content": "Help me write a birthday card."},
        {"role": "assistant", "content": "Happy birthday!"},
    ]

    token_ids, positions = prepare(messages)

    # One token-ID list in, one row of 28 sigmoid probabilities per token out.
    response = requests.post(
        f"{BASE_URL}/v1/classify",
        headers=HEADERS,
        json={"model": MODEL, "input": token_ids},
        timeout=300,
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
