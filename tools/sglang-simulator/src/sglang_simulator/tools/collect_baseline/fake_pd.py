"""Plan, run and optionally audit one-sided PD workloads against a collector."""

import argparse
import concurrent.futures
import itertools
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


def decode_plan(dp, capacity, context, limit, page, outputs, rounds, seed):
    """Vary the busiest rank independently of total batch and mean KV."""
    rng = random.Random(seed)
    for i in range(rounds):
        hot = i % dp
        # Cycle through local batch sizes. Keep a range of high-occupancy
        # examples even when a large global batch would require short KV.
        peak = (
            rng.randint(1, max(1, min(limit // dp, 8)))
            if i % 5
            else max(1, limit // dp)
        )
        budget = int(capacity * rng.uniform(0.35, 0.94))
        reserve = max(outputs) + 2 * page
        peak = min(peak, budget // (reserve + page))
        if peak < 1:
            raise ValueError("Not enough per-rank KV capacity for requested outputs")
        wave = []
        for offset in range(min(dp, limit)):
            j = (hot + offset) % dp
            n = peak if j == hot else rng.randint(0 if i % 3 == 0 else 1, peak)
            if not n:
                continue
            target = min(
                n * (context - reserve),
                int(budget * (1 if j == hot else rng.uniform(0.3, 1))) - n * reserve,
            )
            target = max(n * page, target)
            weights = [rng.uniform(0.1, 1) if i % 4 else 1 for _ in range(n)]
            for k, weight in enumerate(weights):
                length = min(
                    context - reserve,
                    page + int((target - n * page) * weight / sum(weights)),
                )
                wave.append(
                    {
                        "rank": j,
                        "length": length,
                        "output": rng.choice(outputs),
                        "delay_ms": 0 if i % 2 == 0 else k * 23,
                    }
                )
        rng.shuffle(wave)
        yield wave


def steady_plan(dp, capacity, context, limit, page, outputs, rounds, seed):
    """Cross local batch and KV pressure, with equal output limits per wave."""
    rng = random.Random(seed)
    max_local = max(1, limit // dp)
    for i in range(rounds):
        out = outputs[i % len(outputs)]
        reserve = out + 2 * page
        peak = 1 + (i % max_local)
        if capacity // peak < reserve + page:
            raise ValueError("Lower --max-batch or --outputs for this KV capacity")
        hot = i % dp
        wave = []
        for offset in range(min(dp, limit)):
            rank = (hot + offset) % dp
            count = peak if offset == 0 else rng.randint(max(1, peak // 2), peak)
            pressure = rng.uniform(0.8, 0.96) if offset == 0 else rng.uniform(0.5, 0.95)
            left = min(
                count * (context - reserve),
                max(count * page, int(capacity * pressure) - count * reserve),
            )
            for remaining in range(count, 0, -1):
                lo = max(page, left - (remaining - 1) * (context - reserve))
                hi = min(context - reserve, left - (remaining - 1) * page)
                n = rng.randint(lo, hi)
                wave.append({"rank": rank, "length": n, "output": out})
                left -= n
        rng.shuffle(wave)
        yield wave


def prefill_plan(dp, capacity, context, limit, page, chunk, rounds, seed):
    rng = random.Random(seed)
    for i in range(rounds):
        n = min(limit, dp * (1 + i % 3))
        cap = min(context - 1, capacity // ((n + dp - 1) // dp) - 2 * page)
        if cap < 1:
            raise ValueError("Prefill wave exceeds per-rank capacity")
        wave = []
        for k in range(n):
            ext = min(
                cap, rng.choice([1, page, chunk - 1, chunk, chunk + 1, 2 * chunk + 1])
            )
            prefix = 0 if i % 3 == 0 else rng.randrange((cap - ext) // page + 1) * page
            wave.append(
                {
                    "rank": (i + k) % dp,
                    "length": prefix + ext,
                    "prefix": prefix,
                    "output": 1,
                }
            )
        yield wave


def validate(wave, role, dp, capacity, context, limit, page):
    if not isinstance(wave, list) or not 0 < len(wave) <= limit:
        raise ValueError("Invalid wave size")
    used = [0] * dp
    for q in wave:
        if (
            not isinstance(q, dict)
            or not {"rank", "length", "output"} <= set(q)
            or not set(q) <= {"rank", "length", "output", "prefix", "delay_ms", "seed"}
        ):
            raise ValueError("Missing or unknown request field")
        rank, n, out = q["rank"], q["length"], q["output"]
        prefix = q.get("prefix", 0)
        if any(type(v) is not int for v in q.values()) or not (
            0 <= rank < dp
            and n > 0
            and out > 0
            and n + out <= context
            and q.get("delay_ms", 0) >= 0
        ):
            raise ValueError("Invalid rank, length, output or delay")
        if (
            not 0 <= prefix < n
            or prefix % page
            or (role == "decode" and prefix)
            or (role == "prefill" and out != 1)
        ):
            raise ValueError(
                "Prefill needs a page-aligned prefix and one output. Decode takes no prefix"
            )
        used[rank] += ((n + out + page - 1) // page + 1) * page
    if max(used) > capacity:
        raise ValueError("Wave exceeds per-rank KV budget")


def _rows(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _audit(waves, ledger_path, collector_dir):
    """Match measured responses to scheduler records after the collector drains."""
    if not collector_dir.is_dir():
        raise ValueError(f"Collector directory unavailable: {collector_dir}")
    observed = {}
    for path in collector_dir.glob("*.request.jsonl"):
        match = re.search(r"-ADP(\d+)", path.name)
        # Work is broadcast to TP peers. Only the representative of each
        # attention replica has an ADP tag. Without attention DP use TP0.
        if not match and not re.match(r"TP0[-.]", path.name):
            continue
        rank = int(match[1]) if match else 0
        for record in _rows(path):
            rid = record["rid"]
            if not rid:
                raise ValueError(f"Missing request ID in {path.name}")
            if rid in observed:
                raise ValueError("Duplicate request ID in collector output")
            observed[rid] = (
                rank,
                record["input_length"],
                record.get("device_cache_hit_length"),
            )

    stats = Counter()
    for i, (wave, ledger) in enumerate(
        itertools.zip_longest(waves, _rows(ledger_path))
    ):
        if (
            wave is None
            or ledger is None
            or ledger["wave"] != i
            or len(wave) != len(ledger["responses"])
        ):
            raise ValueError(f"Incomplete or misordered wave {i}")
        for req, resp in zip(wave, ledger["responses"]):
            stats["requests"] += 1
            item = observed.pop(resp["id"], None)
            if item is None:
                stats["missing_or_duplicate"] += 1
                continue
            rank, length, hit = item
            if rank != req["rank"]:
                stats["wrong_rank"] += 1
            if length != req["length"]:
                stats["wrong_input"] += 1
            if "prefix" in req:
                if req["prefix"] > 0:
                    stats["primed"] += 1
                if hit != req["prefix"]:
                    stats["wrong_prefix"] += 1
    if not stats["requests"]:
        raise ValueError("Empty plan")
    return dict(stats)


def run(args):
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("Invalid sampling temperature")
    opener = build_opener(ProxyHandler({}))
    key = os.environ.get("SGLANG_ADMIN_API_KEY")

    def call(path, body=None):
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        data = (
            body
            if body is None or isinstance(body, bytes)
            else json.dumps(body).encode()
        )
        with opener.open(
            Request(args.url.rstrip("/") + "/" + path, data, headers),
            timeout=args.timeout,
        ) as resp:
            return resp.read()

    info = json.loads(call("server_info"))
    role = info["disaggregation_mode"]
    if role not in ("prefill", "decode"):
        raise ValueError("Expected a PD worker")
    if args.steady and (args.plan or role != "decode"):
        raise ValueError("--steady requires automatic Decode planning")
    dp = info.get("attn_dp_size", 1)
    page = info["page_size"]
    capacity = min(
        info["max_total_num_tokens"],
        args.capacity if args.capacity is not None else info["max_total_num_tokens"],
    )
    context = min(
        args.context,
        info.get("context_length") or args.context,
        info.get("max_req_input_len") or args.context,
    )
    limit = min(args.max_batch, info.get("max_running_requests") or args.max_batch)
    if (
        min(
            dp,
            page,
            capacity,
            context,
            limit,
            args.rounds,
            args.vocab_size,
            *args.outputs,
        )
        <= 0
        or context < 2
        or (
            not args.plan
            and role == "decode"
            and context < 3 * page + max(args.outputs)
        )
    ):
        raise ValueError("Check positive serving limits and output lengths")
    sizes = dp, capacity, context, limit, page
    if args.plan:
        waves = list(_rows(args.plan))
    elif role == "decode":
        waves = list(
            (steady_plan if args.steady else decode_plan)(
                *sizes, args.outputs, args.rounds, args.seed
            )
        )
    else:
        chunk = info.get("chunked_prefill_size") or page
        waves = list(prefill_plan(*sizes, max(2, chunk), args.rounds, args.seed))
    if not waves:
        raise ValueError("Empty plan")
    rng = random.Random(args.seed)
    for wave in waves:
        validate(wave, role, *sizes)
        for q in wave:
            q.setdefault("seed", rng.getrandbits(63))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "plan.jsonl").write_text("".join(json.dumps(w) + "\n" for w in waves))
    params = {
        k: info.get(k)
        for k in [
            "disaggregation_mode",
            "tp_size",
            "ep_size",
            "attn_dp_size",
            "page_size",
            "chunked_prefill_size",
            "max_total_num_tokens",
            "speculative_algorithm",
            "speculative_num_draft_tokens",
            "disaggregation_transfer_backend",
            "dtype",
            "kv_cache_dtype",
            "disable_radix_cache",
            "disable_cuda_graph_padding",
            "attention_backend",
            "moe_runner_backend",
            "enable_dp_lm_head",
            "mem_fraction_static",
            "swa_full_tokens_ratio",
        ]
    }
    params["planning"] = {
        "context": context,
        "capacity": capacity,
        "max_batch": limit,
        "vocab_size": args.vocab_size,
        "seed": args.seed,
        "temperature": args.temperature,
        "mode": "custom" if args.plan else "steady" if args.steady else "mixed",
    }
    params["graph_buckets"] = [
        s.get("decode_cuda_graph_bs") for s in info.get("internal_states", [])
    ]
    profile = args.out / "profile.json"
    profile.write_text(json.dumps(params, indent=2))
    if args.plan_only:
        return
    if info.get("disable_radix_cache") and any(
        q.get("prefix") for wave in waves for q in wave
    ):
        raise ValueError("Prefix priming requires the Prefill radix cache")
    from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

    rooms = itertools.count(random.SystemRandom().randrange(1, 2**50))

    def prepare(q):
        n = q["length"]
        ids = random.Random(q["seed"]).choices(range(args.vocab_size), k=n)
        body = {
            "input_ids": ids,
            "sampling_params": {
                "max_new_tokens": q["output"],
                "temperature": args.temperature,
                "ignore_eos": True,
            },
            "bootstrap_host": FAKE_BOOTSTRAP_HOST,
            "bootstrap_port": info["disaggregation_bootstrap_port"],
            "bootstrap_room": next(rooms),
        }
        if dp > 1:
            body["routed_dp_rank"] = q["rank"]
        return json.dumps(body, separators=(",", ":")).encode()

    def request(q, body, start):
        time.sleep(max(0, start + q.get("delay_ms", 0) / 1000 - time.monotonic()))
        sent_ms = (time.monotonic() - start) * 1000
        result = json.loads(call("generate", body))["meta_info"]
        if (result.get("finish_reason") or {}).get("type") == "abort":
            raise RuntimeError("Aborted request")
        # The last speculative forward can compute extra tokens. Check the
        # client-visible completion length, not the worker's token count.
        if result.get("completion_tokens") != q["output"]:
            raise RuntimeError("Server changed the requested output length")
        if result.get("prompt_tokens") != q["length"]:
            raise RuntimeError("Server changed the requested input length")
        return {
            "sent_ms": sent_ms,
            **{
                k: result.get(k)
                for k in [
                    "id",
                    "prompt_tokens",
                    "completion_tokens",
                    "cached_tokens",
                    "spec_accept_length",
                ]
            },
        }

    ledger_path = args.out / "requests.jsonl"
    with concurrent.futures.ThreadPoolExecutor(max_workers=limit) as pool:

        def batch(w):
            payloads = [prepare(q) for q in w]
            start = time.monotonic()
            fs = [pool.submit(request, q, payloads[i], start) for i, q in enumerate(w)]
            concurrent.futures.wait(fs)
            return [f.result() for f in fs]

        batch(
            [
                {
                    "length": min(page, context - 1, waves[0][0]["length"]),
                    "rank": 0,
                    "output": 1
                    if role == "prefill"
                    else min(16, waves[0][0]["output"]),
                    "seed": args.seed,
                }
            ]
        )
        batch(waves[0])
        call("flush_cache", {})
        call("start_profile", {})
        try:
            with ledger_path.open("w") as ledger:
                for i, wave in enumerate(waves):
                    prime = [
                        dict(q, length=q["prefix"]) for q in wave if q.get("prefix")
                    ]
                    primed = batch(prime) if prime else []
                    responses = batch(wave)
                    print(
                        json.dumps(
                            {"wave": i, "primed": primed, "responses": responses}
                        ),
                        file=ledger,
                        flush=True,
                    )
                    print("completed", i + 1, len(waves), flush=True)
        finally:
            call("stop_profile", {})

    if args.collector_dir is not None:
        try:
            stats = _audit(waves, ledger_path, args.collector_dir)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            stats = {"error": str(exc)}
        failures = {k: v for k, v in stats.items() if k not in ("requests", "primed")}
        params["audit"] = {"passed": not failures, **stats}
        profile.write_text(json.dumps(params, indent=2))
        if failures:
            raise RuntimeError(f"Collector audit failed: {failures}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--collector-dir",
        type=Path,
        help="Audit this worker's exported request files after profiling stops.",
    )
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--vocab-size", type=int, required=True)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--capacity", type=int)
    p.add_argument("--max-batch", type=int, default=128)
    p.add_argument("--outputs", type=int, nargs="+", default=[128, 512, 1024])
    p.add_argument("--rounds", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--plan", type=Path)
    p.add_argument(
        "--steady",
        action="store_true",
        help="Sweep Decode local batch size under high KV pressure",
    )
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--timeout", type=float, default=900)
    run(p.parse_args())


if __name__ == "__main__":
    main()
