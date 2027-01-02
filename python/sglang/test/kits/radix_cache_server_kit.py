import random
import uuid

import requests


def gen_radix_tree(num_nodes=400, chunk_len=256, rng=random):
    num0 = num_nodes // 2
    num1 = num_nodes - num0
    nodes = [{"input_ids": [37] * 117, "decode_len": 217}]
    for _ in range(num0):
        parent = rng.choice(nodes)
        unique_len = rng.randint(0, chunk_len)
        decode_len = rng.randint(0, chunk_len)
        token_id = rng.randint(0, 31999)  # randint is inclusive; vocab_size-1 = 31999
        child = {
            "input_ids": parent["input_ids"] + [token_id] * unique_len,
            "decode_len": decode_len,
        }
        nodes.append(child)

    while num1 > 0:
        num_branch = rng.randint(1, min(num1, 10))
        parent = rng.choice(nodes)
        for _ in range(num_branch):
            unique_len = rng.randint(0, chunk_len)
            decode_len = rng.randint(0, chunk_len)
            token_id = rng.randint(
                0, 31999
            )  # randint is inclusive; vocab_size-1 = 31999
            child = {
                "input_ids": parent["input_ids"] + [token_id] * unique_len,
                "decode_len": decode_len,
            }
            nodes.append(child)

        num1 -= num_branch

    rng.shuffle(nodes)
    return nodes


def run_radix_attention_test(base_url: str, num_nodes=400, seed=None):
    rng = random if seed is None else random.Random(seed)
    nodes = gen_radix_tree(num_nodes=num_nodes, rng=rng)
    request_ids = [uuid.uuid4().hex for _ in nodes]
    data = {
        "rid": request_ids,
        "input_ids": [node["input_ids"] for node in nodes],
        "sampling_params": [
            {"max_new_tokens": node["decode_len"], "temperature": 0} for node in nodes
        ],
    }

    res = requests.post(base_url + "/generate", json=data)
    assert res.status_code == 200, f"seed={seed}: HTTP {res.status_code}"
    results = res.json()
    assert isinstance(results, list), f"seed={seed}: expected a batch response"
    assert len(results) == len(nodes), (
        f"seed={seed}: expected {len(nodes)} results, got {len(results)}"
    )
    for index, result in enumerate(results):
        context = f"seed={seed}, result={index}"
        assert isinstance(result, dict), f"{context}: expected a result object"
        assert isinstance(result.get("text"), str), f"{context}: missing text"
        meta = result.get("meta_info")
        assert isinstance(meta, dict), f"{context}: missing meta_info"
        assert meta.get("id") == request_ids[index], (
            f"{context}: expected id={request_ids[index]}, got {meta.get('id')}"
        )
        finish = meta.get("finish_reason")
        assert isinstance(finish, dict), f"{context}: missing finish_reason"
        assert finish.get("type") in ("stop", "length"), (
            f"{context}: unsuccessful finish_reason={finish}"
        )
        completion_tokens = meta.get("completion_tokens")
        limit = nodes[index]["decode_len"]
        assert type(completion_tokens) is int and 0 <= completion_tokens <= limit, (
            f"{context}: completion_tokens={completion_tokens}, allowed 0..{limit}"
        )
        if limit > 0:
            assert completion_tokens > 0, f"{context}: no tokens generated"
        output_ids = result.get("output_ids")
        assert isinstance(output_ids, list), f"{context}: missing output_ids"
        assert len(output_ids) == completion_tokens, (
            f"{context}: got {len(output_ids)} output IDs, expected {completion_tokens}"
        )
        if finish["type"] == "length":
            # The context limit can end generation before max_new_tokens.
            length = finish.get("length")
            if length is not None:
                assert type(length) is int and length == completion_tokens, (
                    f"{context}: length={length}, completion_tokens={completion_tokens}"
                )
        else:
            # This request sets no stop strings or regular expressions.
            assert not isinstance(finish.get("matched"), str), (
                f"{context}: unexpected string stop={finish}"
            )
