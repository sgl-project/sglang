"""Synthetic prefill inputs and two deterministic answer checks."""

import json
import os
import random
import urllib.request


def post(path, data):
    req = urllib.request.Request(
        os.environ["ENDPOINT"].rstrip("/") + path,
        json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=210) as r:
        return json.load(r)


if __name__ == "__main__":
    rng = random.Random(20261222)
    for length in (1024, 4096, 12288, 22016, 36096):
        result = post(
            "/generate",
            dict(
                input_ids=[rng.randrange(512, 16000) for _ in range(length)],
                sampling_params=dict(max_new_tokens=1, temperature=0),
            ),
        )
        assert result["meta_info"]["completion_tokens"] == 1
        print("PREFILL_OK", length, flush=True)
    for question, expected in (
        ("What is 17 plus 25? Reply with only the integer.", "42"),
        ("What is the capital of France? Reply with just the city.", "paris"),
    ):
        answer = post(
            "/v1/chat/completions",
            dict(
                model="amd/MiniMax-M3.1-Flash-Quark-MXFP4",
                messages=[{"role": "user", "content": question}],
                max_tokens=128,
                temperature=0,
                chat_template_kwargs={"enable_thinking": False},
            ),
        )
        msg = answer["choices"][0]["message"]["content"]
        assert msg.strip().lower().rstrip(".!") == expected, repr(msg)[:80]
    print("M31_INDEX_QUERIES_PASS", flush=True)
