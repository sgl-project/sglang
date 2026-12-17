# SPDX-License-Identifier: Apache-2.0
"""Compare M3.1 prefill and decode on a fresh, dedicated local server."""

import argparse
import json
import math
import random
import statistics
import time
import urllib.request

PREFIX = 98304
SUFFIXES = (1280, 2112, 2634, 3182, 3930, 4490, 5206, 6467, 7928, 9034)


def generate(url, inputs, output, *, stream):
    body = json.dumps(
        dict(
            input_ids=inputs,
            sampling_params=dict(
                max_new_tokens=output, temperature=0.7, top_p=0.95, ignore_eos=True
            ),
            stream=stream,
        ),
        separators=(",", ":"),
    ).encode()
    return urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )


def prime(url, inputs):
    with urllib.request.urlopen(
        generate(url, inputs, 4, stream=False), timeout=600
    ) as f:
        results = json.load(f)
    if len(results) != len(inputs) or any(
        r["meta_info"]["completion_tokens"] != 4 for r in results
    ):
        raise ValueError("Failed to warm every prefix")


def middle_itl(events, output):
    # Use cumulative token counts because a single event can carry a draft block.
    a, x = next(row for row in events if row[1] >= output // 4)
    b, y = next(row for row in events if row[1] >= 3 * output // 4)
    if y <= x:
        raise ValueError("No distinct events inside the measurement window")
    return 1000 * (b - a) / (y - x)


def measure(url, inputs, output):
    request = generate(url, inputs, output, stream=True)
    events = [[] for _ in inputs]
    cached = [0] * len(inputs)
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=480) as f:
        for line in f:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            chunk = json.loads(raw)
            if "error" in chunk:
                raise ValueError("Server reported a streaming error")
            i = chunk.get("index", 0) if len(inputs) == 1 else chunk["index"]
            if not 0 <= i < len(inputs):
                raise ValueError("Unexpected stream index")
            meta = chunk["meta_info"]
            cached[i] = max(cached[i], meta.get("cached_tokens", 0) or 0)
            n = meta.get("completion_tokens", 0)
            if n and (not events[i] or n > events[i][-1][1]):
                events[i].append((time.monotonic() - start, n))
    if not all(row and row[-1][1] == output for row in events):
        raise ValueError("Incomplete response")
    if min(cached) < PREFIX:
        raise ValueError(f"Expected at least {PREFIX} cached tokens, got {min(cached)}")
    metrics = dict(
        ttft_ms=round(1000 * statistics.median(row[0][0] for row in events), 3),
        cached_min=min(cached),
        cached_max=max(cached),
        wall_s=round(time.monotonic() - start, 4),
    )
    if output > 128:
        times = sorted(middle_itl(row, output) for row in events)
        metrics.update(
            mid_itl_ms=round(statistics.median(times), 5),
            mid_itl_p90_ms=round(times[math.ceil(0.9 * len(times)) - 1], 5),
        )
    return metrics


def run(port, seed):
    url = f"http://127.0.0.1:{port}/generate"
    rng = random.Random(seed)

    def draw(n):
        return rng.choices(range(512, 64000), k=n)

    bank = []
    for _ in range(8):
        group = [draw(PREFIX) for _ in range(8)]
        prime(url, group)
        bank.extend(group)

    def report(mode, trial, rows, extra, output):
        stats = measure(url, [q + draw(extra) for q in bank[:rows]], output)
        record = dict(
            mode=mode,
            trial=trial,
            rows=rows,
            prefix=PREFIX,
            extra=extra,
            output=output,
            **stats,
        )
        print(json.dumps(record), flush=True)

    for trial in range(6):
        sizes = list(SUFFIXES)
        rng.shuffle(sizes)
        for extra in sizes:
            report("prefill", trial, 1, extra, 4)
    for trial in range(4):
        for rows in (32, 64, 48) if trial % 2 == 0 else (48, 64, 32):
            report("decode", trial, rows, 41, 384)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=7349911)
    args = parser.parse_args()
    run(args.port, args.seed)
