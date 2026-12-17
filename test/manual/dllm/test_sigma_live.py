"""Opt-in native HTTP screen against an isolated eager Sigma server."""

import argparse
import http.client
import json
import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4


def request(port, route, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("SIGMA_TEST_ADMIN_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    try:
        conn.request(
            "GET" if payload is None else "POST",
            route,
            body=None if payload is None else json.dumps(payload),
            headers=headers,
        )
        response = conn.getresponse()
        body = response.read().decode()
        if response.status != 200:
            raise RuntimeError(f"{route} returned HTTP {response.status}: {body}")
        return json.loads(body) if route == "/generate" else body
    finally:
        conn.close()


def check_rows(result, ids, params):
    rows = result if isinstance(result, list) else [result]
    by_id = {row["meta_info"]["id"]: row for row in rows}
    if len(rows) != len(ids) or set(by_id) != set(ids):
        raise AssertionError("Missing, unexpected, or duplicate response IDs")
    for rid, sp in zip(ids, params, strict=True):
        row = by_id[rid]
        meta = row["meta_info"]
        if meta["seed"] != sp["sampling_seed"]:
            raise AssertionError(f"Seed mismatch for {rid}")
        if meta["finish_reason"]["type"] != "length":
            raise AssertionError(f"Unexpected finish reason for {rid}: {meta}")
        if len(row["output_ids"]) != sp["max_new_tokens"]:
            raise AssertionError(f"Output length mismatch for {rid}")
    return by_id


def run(port, static, radix):
    def cohort(size, heterogeneous, *, staggered=False):
        key = uuid4().hex
        ids = [
            f"static-{key}-{size}-{i}" if static else f"{key}-{i}" for i in range(size)
        ]
        prompts = [[1000 + i] * (33 + i if heterogeneous else 40) for i in range(size)]
        params = [
            {
                "sampling_seed": 17 + i,
                "max_new_tokens": 1 if i % 2 else 35,
                "ignore_eos": True,
            }
            for i in range(size)
        ]
        if staggered:
            with ThreadPoolExecutor(max_workers=size) as executor:
                futures = [
                    executor.submit(
                        request,
                        port,
                        "/generate",
                        {"rid": rid, "input_ids": prompt, "sampling_params": sp},
                    )
                    for rid, prompt, sp in reversed(
                        list(zip(ids, prompts, params, strict=True))
                    )
                ]
                result = [future.result() for future in futures]
        else:
            result = request(
                port,
                "/generate",
                {"rid": ids, "input_ids": prompts, "sampling_params": params},
            )
        check_rows(result, ids, params)

    for size in (1, 2, 4, 8):
        cohort(size, heterogeneous=False)
        cohort(size, heterogeneous=True, staggered=True)

    # A fixed singleton can be replayed after a clean prefix hit, with new ID.
    request(port, "/flush_cache")
    prompt = [1011] * 97
    base = {
        "input_ids": prompt,
        "sampling_params": {
            "sampling_seed": 0,
            "max_new_tokens": 3,
            "ignore_eos": True,
        },
    }
    cold, warm = [
        request(port, "/generate", {**base, "rid": uuid4().hex}) for _ in range(2)
    ]
    if cold["output_ids"] != warm["output_ids"]:
        raise AssertionError("Cold/warm singleton token replay diverged")
    if cold["meta_info"]["cached_tokens"] != 0:
        raise AssertionError("Cold request unexpectedly reused a cached prefix")
    hits = warm["meta_info"]["cached_tokens"]
    if radix and hits <= 0:
        raise AssertionError("No clean Radix prefix hit in the warm request")
    if not radix and hits != 0:
        raise AssertionError("Unexpected Radix hit with Radix disabled")

    # A known first token provides an actual stop-token boundary inside the canvas.
    stop = cold["output_ids"][0]
    stopped = request(
        port,
        "/generate",
        {
            **base,
            "rid": uuid4().hex,
            "sampling_params": {
                "sampling_seed": 0,
                "max_new_tokens": 35,
                "stop_token_ids": [stop],
            },
        },
    )
    if stopped["meta_info"]["finish_reason"]["type"] != "stop" or stopped[
        "output_ids"
    ] != [stop]:
        raise AssertionError(
            f"Expected stop at the first token: {stopped['meta_info']}"
        )

    # Flush after retirement and prove that previously reusable state is gone.
    request(port, "/flush_cache")
    after_flush = request(port, "/generate", {**base, "rid": uuid4().hex})
    if after_flush["meta_info"]["cached_tokens"] != 0:
        raise AssertionError("Prefix survived a successful cache flush")
    print(
        json.dumps(
            {
                "status": "passed",
                "static": static,
                "radix": radix,
                "warm_cached_tokens": hits,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--radix", action="store_true")
    args = parser.parse_args()
    run(args.port, args.static, args.radix)
