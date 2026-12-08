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


def prompt_pair(
    seed,
    a_tail,
    b_tail=None,
    *,
    prefix_len=8192,
    filler_len=6656,
    filler_count=3,
    prefix_seed=None,
):
    stable = random.Random(seed if prefix_seed is None else prefix_seed)
    fresh = stable if prefix_seed is None else random.Random(seed)

    def tokens(rng, n):
        return [rng.randrange(300, 30000) for _ in range(n)]

    a, b = tokens(stable, prefix_len), tokens(stable, prefix_len)
    ta = tokens(fresh, a_tail)
    tb = tokens(fresh, a_tail if b_tail is None else b_tail)
    fillers = [tokens(stable, filler_len) for _ in range(filler_count)]
    return a, b, ta, tb, fillers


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


def paired(pool, clients, api, scheduler_pid, items, hold_ms=25):
    jobs = {}
    os.kill(scheduler_pid, signal.SIGSTOP)
    try:
        for name, ids, rid in items:
            jobs[name] = pool.submit(generate, api, clients[name], ids, rid)
            # Fix both arrival order and spacing before releasing the scheduler.
            time.sleep(0.005)
        time.sleep(hold_ms / 1000)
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
    parser.add_argument("--prefix-len", type=int, default=8192)
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        action="append",
        metavar=("A_NEW", "B_NEW"),
        help="Repeat for multiple fresh-token pairs. Defaults to 128/128 and 512/512.",
    )
    parser.add_argument(
        "--b-tier",
        choices=("host", "device"),
        default="host",
        help="Prime both prefixes without eviction pressure for the device control.",
    )
    parser.add_argument(
        "--a-only",
        action="store_true",
        help="Prime the same cache state and send only A.",
    )
    parser.add_argument("--filler-len", type=int, default=6656)
    parser.add_argument("--filler-count", type=int, default=3)
    parser.add_argument("--seed", type=int, default=79031)
    parser.add_argument(
        "--prefix-seed",
        type=int,
        help="Reuse the same base prefixes and fillers across pairs, with fresh suffixes per trial.",
    )
    parser.add_argument(
        "--hold-ms",
        type=int,
        default=25,
        help="Additional time for both inputs to reach the scheduler before release.",
    )
    args = parser.parse_args()
    shapes = args.shape or [(128, 128), (512, 512)]
    if (
        min(
            args.rounds,
            args.prefix_len,
            args.filler_len,
            args.filler_count,
            *(n for pair in shapes for n in pair),
        )
        < 1
        or args.hold_ms < 0
    ):
        parser.error(
            "Token lengths, filler count and rounds must be positive, and hold time nonnegative."
        )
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
        for step in range(-len(shapes), args.rounds * len(shapes)):
            a_new, b_new = shapes[step % len(shapes)]
            seed = args.seed + step
            a, b, a_tail, b_tail, fillers = prompt_pair(
                seed,
                a_new,
                b_new,
                prefix_len=args.prefix_len,
                filler_len=args.filler_len,
                filler_count=args.filler_count if args.b_tier == "host" else 0,
                prefix_seed=args.prefix_seed,
            )
            prime(api, session, a, b, fillers)
            items = [("A", a + a_tail, f"A-{seed}"), ("B", b + b_tail, f"B-{seed}")]
            if args.a_only:
                items = items[:1]
            if (step // len(shapes)) % 2:
                items.reverse()
            release, rows = paired(
                pool, clients, api, args.scheduler_pid, items, args.hold_ms
            )
            device_hit = {"device": args.prefix_len, "host": 0}
            host_hit = {"device": 0, "host": args.prefix_len}
            assert rows["A"]["hits"] == device_hit, rows
            if not args.a_only:
                assert rows["B"]["hits"] == (
                    host_hit if args.b_tier == "host" else device_hit
                ), rows
            assert all(r["ids"] and len(r["ids"]) == 1 for r in rows.values()), rows
            result = {
                "step": step,
                "seed": seed,
                "tail": a_new if a_new == b_new else None,
                "a_new": a_new,
                "b_new": b_new,
                "prefix_len": args.prefix_len,
                "b_tier": args.b_tier,
                "a_only": args.a_only,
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
