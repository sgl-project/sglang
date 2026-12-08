"""Measure a fan-out of shared-prefix requests against one server.

Each group sends ``--fanout`` requests that share ``--prefix`` prompt tokens
(and an identical suffix for the group), so every request after the first can
hit a prefix that a sibling request is already prefilling. Run the same command
with the server started with and without ``SGLANG_ENABLE_INFLIGHT_PREFIX_GATE=1``
to compare the arms; restart and ``/flush_cache`` between arms so no hit
survives.

The report includes client TTFT and, when the server exposes ``/metrics``, the
prefill tokens the scheduler actually ran (``sglang:prompt_tokens_total`` minus
``sglang:cached_tokens_total``) and the cached share.
"""

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import aiohttp
import numpy as np

_PROMPT = "sglang:prompt_tokens_total"
_CACHED = "sglang:cached_tokens_total"


def _sum_metric(text: str, name: str) -> int:
    total = 0
    for line in text.splitlines():
        if line.startswith(f"{name}{{") or line.startswith(f"{name} "):
            total += int(float(line.rsplit(" ", 1)[1]))
    return total


async def _read_metrics(session, url):
    try:
        async with session.get(url + "/metrics") as response:
            response.raise_for_status()
            text = await response.text()
    except aiohttp.ClientError:
        return None
    return _sum_metric(text, _PROMPT), _sum_metric(text, _CACHED)


async def main(args):
    rng = random.Random(args.seed)
    vocab = 30000
    shared = [rng.randrange(1000, vocab) for _ in range(args.prefix)]
    groups = [
        shared + [rng.randrange(1000, vocab) for _ in range(args.unique)]
        for _ in range(args.groups)
    ]
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(args.url + "/flush_cache", params={"timeout": 30}) as r:
            r.raise_for_status()

        async def generate(ids):
            start = time.perf_counter()
            first = None
            body = {
                "input_ids": ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": args.output,
                    "ignore_eos": True,
                },
                "stream": True,
            }
            async with session.post(args.url + "/generate", json=body) as response:
                response.raise_for_status()
                async for line in response.content:
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        continue
                    result = json.loads(payload)
                    if "error" in result:
                        raise RuntimeError(result["error"])
                    if first is None:
                        first = time.perf_counter() - start
            if first is None:
                raise RuntimeError("stream produced no token")
            return {"ttft_s": first, "elapsed_s": time.perf_counter() - start}

        before = await _read_metrics(session, args.url)
        records = []
        start = time.perf_counter()
        for index, prompt in enumerate(groups):
            # One burst per group: the fan-out arrives inside --burst-ms, as an
            # RL rollout of one prompt does.
            tasks = []
            for _ in range(args.fanout):
                tasks.append(asyncio.create_task(generate(prompt)))
                await asyncio.sleep(args.burst_ms / 1000 / args.fanout)
            records.extend(await asyncio.gather(*tasks))
            if index + 1 < len(groups):
                await asyncio.sleep(args.group_gap_s)
        elapsed = time.perf_counter() - start
        after = await _read_metrics(session, args.url)

    ttfts = [r["ttft_s"] for r in records]
    summary = {
        "args": vars(args),
        "requests": len(records),
        "wall_time_s": elapsed,
        "requests_per_s": len(records) / elapsed,
        "ttft_mean_ms": float(np.mean(ttfts) * 1000),
        "ttft_p50_ms": float(np.percentile(ttfts, 50) * 1000),
        "ttft_p99_ms": float(np.percentile(ttfts, 99) * 1000),
    }
    if before is not None and after is not None:
        prompt_tokens = after[0] - before[0]
        cached_tokens = after[1] - before[1]
        summary |= {
            "server_prompt_tokens": prompt_tokens,
            "server_cached_tokens": cached_tokens,
            "server_effective_prefill_tokens": prompt_tokens - cached_tokens,
            "server_cached_share": cached_tokens / prompt_tokens
            if prompt_tokens
            else 0.0,
        }
    Path(args.result).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--prefix", type=int, default=8192)
    parser.add_argument("--unique", type=int, default=64)
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--fanout", type=int, default=8)
    parser.add_argument("--output", type=int, default=4)
    parser.add_argument("--burst-ms", type=float, default=10.0)
    parser.add_argument("--group-gap-s", type=float, default=3.0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--result", default="bench_group_prefix.json")
    args = parser.parse_args()
    if min(args.groups, args.fanout, args.output) <= 0 or args.prefix < 0:
        parser.error("--groups, --fanout, --output must be positive; --prefix >= 0")
    asyncio.run(main(args))
