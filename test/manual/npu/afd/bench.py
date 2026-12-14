"""Stream a deterministic JSONL workload through SGLang /generate or a P/D pair."""

import argparse
import gzip
import hashlib
import json
import math
import random
import secrets
import statistics
import time
from concurrent import futures
from pathlib import Path

import requests


def read_workload(args):
    raw = args.dataset.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if args.sha256 and digest != args.sha256:
        raise ValueError("Dataset SHA256 mismatch")
    rows = []
    for i, line in enumerate(raw.splitlines()):
        item = json.loads(line)
        if args.max_input and item["metadata"]["input_length"] > args.max_input:
            continue
        rows.append((i, item["prompt"]))
    measured = args.count * args.repeats * len(args.rates)
    if args.restart_after_warmup:
        required = args.offset + max(args.warmup, measured)
    else:
        required = args.offset + args.warmup + measured
    if len(rows) < required:
        raise ValueError(f"Need {required} distinct rows, got {len(rows)}")
    selected = rows[args.offset : required]
    if args.restart_after_warmup:
        selected = selected[: args.warmup] + selected[:measured]
    return digest, iter(selected)


def post(url, payload, stream):
    with requests.Session() as session:
        session.trust_env = False
        with session.post(
            url + "/generate",
            json={**payload, "stream": stream},
            stream=stream,
            timeout=(10, 600),
        ) as response:
            response.raise_for_status()
            if not stream:
                return response.json()
            first = None
            last = None
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    break
                event = json.loads(line[5:])
                if event.get("error"):
                    raise RuntimeError(str(event["error"])[:200])
                if first is None and event["meta_info"].get("completion_tokens", 0):
                    first = time.perf_counter()
                last = event
            if first is None or last is None:
                raise RuntimeError("Missing streamed completion")
            return first, time.perf_counter(), last


def request(row, args, pool):
    index, prompt = row
    payload = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": args.output_tokens,
            "ignore_eos": True,
        },
    }
    if args.prefill:
        payload.update(
            bootstrap_host=args.bootstrap_host,
            bootstrap_port=args.bootstrap_port,
            bootstrap_room=secrets.randbits(63),
        )
    start = time.perf_counter()
    p = pool.submit(post, args.prefill, payload, False) if args.prefill else None
    first, last, response = post(args.url, payload, True)
    meta = response["meta_info"]
    if p:
        pre = p.result()["meta_info"]
        if (
            pre["completion_tokens"] != 1
            or pre["prompt_tokens"] != meta["prompt_tokens"]
        ):
            raise RuntimeError("P/D token count mismatch")
    if meta["completion_tokens"] != args.output_tokens:
        raise RuntimeError(f"Unexpected output length {meta['completion_tokens']}")
    return {
        "index": index,
        "input": meta["prompt_tokens"],
        "output": meta["completion_tokens"],
        "cached": (pre if p else meta)["cached_tokens"],
        "ttft_ms": 1000 * (first - start),
        "e2el_ms": 1000 * (last - start),
        "tpot_ms": 1000 * (last - first) / (args.output_tokens - 1)
        if args.output_tokens > 1
        else None,
        "finish": meta["finish_reason"],
    }


def metrics(values):
    ordered = sorted(values)
    out = {"mean": statistics.fmean(ordered)}
    for p in (25, 50, 90, 95, 99):
        k = (len(ordered) - 1) * p / 100
        lo = int(k)
        out[f"p{p}"] = ordered[lo] + (ordered[math.ceil(k)] - ordered[lo]) * (k - lo)
    return {k: round(v, 3) for k, v in out.items()}


def run(rows, args, pool, clients, rate, seed):
    rng = random.Random(seed)
    tasks = []
    start = arrival = time.perf_counter()
    for n, row in enumerate(rows):
        if n and rate != "inf":
            arrival += rng.expovariate(float(rate))
            time.sleep(max(0, arrival - time.perf_counter()))
        tasks.append((row[0], clients.submit(request, row, args, pool)))
    results = []
    failures = []
    for index, task in tasks:
        error = task.exception()
        if error is None:
            results.append(task.result())
        else:
            failures.append({"index": index, "error": repr(error)[:256]})
        if args.progress and (len(results) + len(failures)) % args.progress == 0:
            elapsed = time.perf_counter() - start
            print(
                f"completed={len(results)} failed={len(failures)} elapsed={elapsed:.1f}s",
                flush=True,
            )
    duration = time.perf_counter() - start
    summary = {
        "completed": len(results),
        "failed": len(failures),
        "duration_s": round(duration, 4),
        "requests_s": round(len(results) / duration, 3),
    }
    for key in ("input", "output", "cached"):
        summary[key + "_tokens"] = sum(r[key] for r in results)
    for key in ("input", "output"):
        summary[key + "_tokens_s"] = round(summary[key + "_tokens"] / duration, 3)
    for key in ("ttft_ms", "tpot_ms", "e2el_ms"):
        vals = [r[key] for r in results if r[key] is not None]
        if vals:
            summary[key] = metrics(vals)
    return {"summary": summary, "results": results, "failures": failures}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--prefill")
    parser.add_argument("--bootstrap-host", default="127.0.0.1")
    parser.add_argument("--bootstrap-port", type=int, default=32625)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--max-input", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument(
        "--restart-after-warmup",
        action="store_true",
        help="Restart at --offset to measure all rows. Disable the server prefix cache.",
    )
    parser.add_argument(
        "--progress", type=int, default=0, help="Report every N collected results"
    )
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--rates", nargs="+", default=["inf"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output-tokens", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        min(args.count, args.repeats, args.concurrency, args.output_tokens) < 1
        or min(args.warmup, args.offset, args.progress) < 0
    ):
        parser.error("Invalid workload size")
    if any(r != "inf" and not 0 < float(r) < math.inf for r in args.rates):
        parser.error("Rates must be positive or inf")
    digest, rows = read_workload(args)
    with (
        args.output.open("x") as log,
        futures.ThreadPoolExecutor(args.concurrency) as clients,
        futures.ThreadPoolExecutor(args.concurrency) as pool,
    ):
        print(
            json.dumps({"config": vars(args), "dataset_sha256": digest}, default=str),
            file=log,
            flush=True,
        )

        def measure(rate, repeat, count):
            result = run(
                [next(rows) for _ in range(count)],
                args,
                pool,
                clients,
                rate,
                args.seed + repeat,
            )
            print(
                json.dumps(dict(rate=rate, repeat=repeat, **result)),
                file=log,
                flush=True,
            )
            print(rate, repeat, result["summary"], flush=True)
            if result["failures"]:
                raise RuntimeError(result["failures"][0])

        if args.warmup:
            measure("inf", -1, args.warmup)
        for rate in args.rates:
            for repeat in range(args.repeats):
                measure(rate, repeat, args.count)


if __name__ == "__main__":
    main()
