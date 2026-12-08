"""Controlled independent A/B arrivals on a dedicated local Linux SGLang server.

Run once per admission mode with the same seeds. The scheduler PID must belong
to the dedicated server. A short scheduling hold lets both HTTP inputs reach
the dispatcher before the first batch is built. Report its duration separately.
"""

import argparse
import concurrent.futures
import json
import os
import random
import signal
import time
from pathlib import Path

import psutil
import requests


def post(session, url, **kwargs):
    response = session.post(url, timeout=120, **kwargs)
    response.raise_for_status()
    return response


def prompt_pair(seed, tail):
    rng = random.Random(seed)

    def tokens(n):
        return [rng.randrange(300, 30000) for _ in range(n)]

    a, b = tokens(8192), tokens(8192)
    return a, b, tokens(tail), tokens(tail), [tokens(6656) for _ in range(3)]


def prime(api, session, a, b, fillers):
    for ids in [b + [220], *fillers, a + [221]]:
        post(session, api, json={"input_ids": ids, "sampling_params": sampling()})


def sampling():
    return {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True}


def generate(api, session, ids, rid):
    start = time.perf_counter()
    payload = {
        "input_ids": ids,
        "rid": rid,
        "sampling_params": sampling(),
        "stream": True,
    }
    first = None
    with post(session, api, json=payload, stream=True) as response:
        for line in response.iter_lines(chunk_size=None):
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event["meta_info"].get("completion_tokens", 0) and first is None:
                first = time.perf_counter()
    if first is None:
        raise RuntimeError(f"No generated token for {rid}: {event}")
    return dict(
        start=start,
        first=first,
        end=time.perf_counter(),
        ids=event.get("output_ids"),
        hits=event["meta_info"].get("cached_tokens_details"),
    )


def paired(pool, clients, api, scheduler_pid, items):
    jobs = {}
    os.kill(scheduler_pid, signal.SIGSTOP)
    try:
        for name, ids, rid in items:
            jobs[name] = pool.submit(generate, api, clients[name], ids, rid)
            # Fix both arrival order and spacing before releasing the scheduler.
            time.sleep(0.005)
        time.sleep(0.025)
    finally:
        release = time.perf_counter()
        os.kill(scheduler_pid, signal.SIGCONT)
    return release, {name: future.result() for name, future in jobs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--scheduler-pid", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scheduler = psutil.Process(args.scheduler_pid)
    parent = scheduler.parent()
    if (
        scheduler.name() != "sglang::scheduler"
        or parent is None
        or not any(
            c.status == psutil.CONN_LISTEN and c.laddr.port == args.port
            for c in parent.net_connections(kind="tcp")
        )
    ):
        raise ValueError(
            "The scheduler must belong to the local server listening on --port"
        )
    api = f"http://127.0.0.1:{args.port}/generate"
    clients = {name: requests.Session() for name in ("A", "B")}
    with (
        requests.Session() as session,
        concurrent.futures.ThreadPoolExecutor(2) as pool,
        args.out.open("x") as out,
    ):
        for step in range(-2, args.rounds * 2):
            tail = (128, 512)[step % 2]
            seed = 79031 + step
            a, b, a_tail, b_tail, fillers = prompt_pair(seed, tail)
            prime(api, session, a, b, fillers)
            items = [("A", a + a_tail, f"A-{seed}"), ("B", b + b_tail, f"B-{seed}")]
            if step % 4 >= 2:
                items.reverse()
            release, rows = paired(pool, clients, api, args.scheduler_pid, items)
            assert rows["A"]["hits"] == {"device": 8192, "host": 0}, rows
            assert rows["B"]["hits"] == {"device": 0, "host": 8192}, rows
            assert all(r["ids"] and len(r["ids"]) == 1 for r in rows.values()), rows
            result = {
                "step": step,
                "seed": seed,
                "tail": tail,
                "first_arrival": items[0][0],
                "makespan_ms": (max(r["end"] for r in rows.values()) - release) * 1000,
            }
            for name, row in rows.items():
                result[name] = {
                    "ttft_ms": (row["first"] - row["start"]) * 1000,
                    "release_to_token_ms": (row["first"] - release) * 1000,
                    "hold_ms": (release - row["start"]) * 1000,
                    "ids": row["ids"],
                    "hits": row["hits"],
                }
            print(json.dumps(result), file=out, flush=True)


if __name__ == "__main__":
    main()
