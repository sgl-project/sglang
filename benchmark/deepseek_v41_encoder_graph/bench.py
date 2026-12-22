# SPDX-License-Identifier: Apache-2.0
"""Reproducible one-token native serving workload for the gfx1250 encoder graph."""

import argparse
import json
import random
import statistics
import time
import urllib.request
from collections import defaultdict

DEFAULT_Q = (128, 256, 257, 512, 513, 752, 800, 1024, 1025, 2048, 2049, 3072, 3073)


def request(url, ids):
    payload = json.dumps(
        {
            "input_ids": ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 1,
                "ignore_eos": True,
            },
        }
    ).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as response:
        result = json.load(response)
    return result, 1000 * (time.perf_counter() - start)


def make_prompt(prefix, rows, nonce):
    # Distinct first suffix token for every request. Repeating the same prompt
    # would measure a full radix hit rather than replay at the requested Q.
    rng = random.Random(nonce)
    return [
        *prefix,
        1024 + nonce,
        *(rng.randrange(1024, 24000) for _ in range(rows - 1)),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--mode", choices=("off", "exact", "bucket"), required=True)
    parser.add_argument("--prefix-tokens", type=int, default=0)
    parser.add_argument("--rows", nargs="+", type=int, default=DEFAULT_Q)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    opts = parser.parse_args()
    if (
        min(opts.rows) < opts.batch_size
        or opts.batch_size < 1
        or opts.prefix_tokens < 0
        or opts.warmup < 0
        or opts.samples < 1
        or opts.batch_size * len(opts.rows) * (opts.warmup + opts.samples) >= 22000
    ):
        parser.error("invalid rows, prefix, batch size or sample count")

    prefix_rng = random.Random(991)
    prefix = [prefix_rng.randrange(1024, 24000) for _ in range(opts.prefix_tokens)]
    if prefix:
        # Finish a prior request so its page-aligned prefix can be shared.
        request(opts.url, [*prefix, 24000])
    timings = defaultdict(list)
    nonce = 0
    for iteration in range(opts.warmup + opts.samples):
        for rows in opts.rows:
            ids = []
            for lane in range(opts.batch_size):
                length = rows // opts.batch_size + int(lane < rows % opts.batch_size)
                ids.append(make_prompt(prefix, length, nonce))
                nonce += 1
            result, elapsed = request(opts.url, ids[0] if len(ids) == 1 else ids)
            outputs = result if isinstance(result, list) else [result]
            actual_q = sum(
                output["meta_info"]["prompt_tokens"]
                - output["meta_info"]["cached_tokens"]
                for output in outputs
            )
            sample = {
                "mode": opts.mode,
                "warmup": iteration < opts.warmup,
                "iteration": iteration,
                "requested_q": rows,
                "uncached_prompt_tokens": actual_q,
                "elapsed_ms": elapsed,
                "output_ids": [output["output_ids"] for output in outputs],
            }
            print(json.dumps(sample), flush=True)
            if iteration >= opts.warmup:
                timings[rows, actual_q].append(elapsed)
    for (rows, actual_q), samples in timings.items():
        print(
            json.dumps(
                {
                    "mode": opts.mode,
                    "requested_q": rows,
                    "uncached_prompt_tokens": actual_q,
                    "samples": len(samples),
                    "median_ms": statistics.median(samples),
                }
            )
        )


if __name__ == "__main__":
    main()
