# SPDX-License-Identifier: Apache-2.0
"""Measure head-of-line blocking on a dedicated, local MiniMax M3.1 server."""

import argparse
import json
import random
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

OUTPUT = 128


def workload(seed):
    rng = random.Random(seed)

    def prompt(n):
        return json.dumps(
            {
                "input_ids": [rng.randrange(1000, 50000) for _ in range(n)],
                "stream": True,
                "sampling_params": {
                    "max_new_tokens": OUTPUT,
                    "temperature": 0.8,
                    "ignore_eos": True,
                    "top_p": 1.0,
                },
            },
            separators=(",", ":"),
        ).encode()

    return (
        [(prompt(2048), "early", 0.0) for _ in range(48)]
        + [(prompt(589824), "long", 0.33)]
        + [(prompt(2048), "late", 2.0) for _ in range(12)]
    )


def read_stream(response, started):
    events = []
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        obj = json.loads(data)
        if "error" in obj:
            raise RuntimeError(str(obj["error"])[:200])
        tokens = obj.get("meta_info", {}).get("completion_tokens", 0)
        if tokens and (not events or tokens > events[-1][1]):
            events.append((time.monotonic() - started, tokens))
    if not events or events[-1][1] != OUTPUT:
        count = events[-1][1] if events else 0
        raise RuntimeError(f"Incomplete stream with {count} of {OUTPUT} tokens")
    if len(events) < 2:
        raise RuntimeError("Cannot measure gaps on a buffered response")
    return {
        "first_s": events[0][0],
        "max_gap_s": max(y[0] - x[0] for x, y in zip(events, events[1:])),
        "elapsed_s": time.monotonic() - started,
        "messages": len(events),
    }


def run(url, jobs, trial, timeout_s):
    barrier = threading.Barrier(len(jobs) + 1)
    start = time.monotonic()

    def send(i):
        body, group, delay = jobs[i]
        req = urllib.request.Request(
            url + "/generate", data=body, headers={"Content-Type": "application/json"}
        )
        barrier.wait(timeout=30)
        time.sleep(delay)
        issued = time.monotonic()
        with urllib.request.urlopen(req, timeout=timeout_s) as response:
            timing = read_stream(response, issued)
        return dict(
            trial=trial, group=group, index=i, issued_s=issued - start, **timing
        )

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(send, i) for i in range(len(jobs))]
        barrier.wait(timeout=30)
        return [future.result() for future in as_completed(futures)]


def summary(rows):
    for group in ("early", "long", "late"):
        batch = [row for row in rows if row["group"] == group]
        metrics = {}
        for key in ("issued_s", "first_s", "max_gap_s", "elapsed_s"):
            values = sorted(r[key] for r in batch)
            rank = 0.9 * (len(values) - 1)
            i = int(rank)
            upper = values[min(i + 1, len(values) - 1)]
            metrics["p90_" + key] = round(
                values[i] + (rank - i) * (upper - values[i]), 4
            )
        yield dict(trial=batch[0]["trial"], group=group, n=len(batch), **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=3481)
    parser.add_argument("--timeout-s", type=float, default=180)
    parser.add_argument("--trials", type=int, default=3, help="Includes warmup trial 0")
    parser.add_argument(
        "--flush-cache",
        action="store_true",
        help="Reset the dedicated server's cache before every trial",
    )
    args = parser.parse_args()
    if args.trials < 1 or args.timeout_s <= 0:
        parser.error("Trial count and timeout must be positive")
    url = f"http://127.0.0.1:{args.port}"
    for trial in range(args.trials):
        jobs = workload(args.seed if args.flush_cache else args.seed + trial)
        if args.flush_cache:
            req = urllib.request.Request(
                url + "/flush_cache",
                data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=args.timeout_s) as response:
                response.read()
            time.sleep(0.4)
        rows = run(url, jobs, trial, args.timeout_s)
        for result in summary(rows):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
