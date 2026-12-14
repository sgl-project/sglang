"""Native SGLang HTTP client. All times are client-side monotonic nanoseconds."""

import asyncio
import json
import math
import time
from collections import Counter
from itertools import zip_longest


def token_ids(value):
    if not isinstance(value, list) or any(type(t) is not int or t < 0 for t in value):
        raise ValueError("expected a list of nonnegative integer token IDs")
    return value


async def tokenize(session, prompt):
    async with session.post(
        "/tokenize", json={"prompt": prompt, "add_special_tokens": True}
    ) as resp:
        body = await resp.text()
        if resp.status != 200:
            raise RuntimeError(f"/tokenize HTTP {resp.status}: {body}")
        reply = json.loads(body)
        ids = token_ids(reply["tokens"])
        if not ids or len(ids) != reply["count"]:
            raise ValueError(f"invalid /tokenize response: {body}")
        return ids


async def read_events(content, raw):
    """A single transport read can complete multiple SSE events. Preserve that fact."""
    carry = b""
    data = []
    async for block in content.iter_any():
        received = time.monotonic_ns()
        *lines, carry = (carry + block).split(b"\n")
        for line in lines:
            line = line.rstrip(b"\r")
            if line.startswith(b"data:"):
                data.append(line[5:].removeprefix(b" "))
            elif not line and data:
                payload = b"\n".join(data).decode("utf-8")
                raw.append({"received_ns": received, "data": payload})
                data.clear()
    if carry or data:
        raw.append({"trailing_hex": b"\n".join([*data, carry]).hex()})
        raise ValueError("truncated SSE event")


def decode_events(row):
    """Decode cumulative output and mark tokens whose individual arrival is unknown."""
    ids = []
    observations = []
    reason = None
    done = False
    for event in row["sse"]:
        if done:
            raise ValueError("data after [DONE]")
        if event["data"] == "[DONE]":
            done = True
            continue
        if reason is not None:
            raise ValueError("data after finish_reason")
        msg = json.loads(event["data"])
        if "error" in msg:
            raise ValueError(f"SSE error: {msg['error']}")
        current = token_ids(msg["output_ids"])
        if current[: len(ids)] != ids:
            raise ValueError("output_ids is not a cumulative prefix")
        event["new_tokens"] = len(current) - len(ids)
        observations.extend([event["received_ns"]] * event["new_tokens"])
        ids = current
        meta = msg["meta_info"]
        reason = meta["finish_reason"]
        row.update(output_ids=ids, finish_reason=reason, text=msg.get("text"))
        if reason is not None:
            if msg.get("prompt_token_ids") != row["input_ids"]:
                raise ValueError(
                    "server prompt_token_ids differ from submitted input_ids"
                )
            if meta["completion_tokens"] != len(ids) or meta["prompt_tokens"] != len(
                row["input_ids"]
            ):
                raise ValueError("server final token counts differ from observed IDs")
            if reason.get("type") not in ("stop", "length"):
                raise ValueError(f"unsuccessful finish_reason: {reason}")
    if not done or not reason or not ids:
        raise ValueError(
            "incomplete generation ([DONE], finish_reason or output missing)"
        )
    counts = Counter(observations)
    row["coalesced_reads"] = sum(n > 1 for n in counts.values())
    arrivals = [t if counts[t] == 1 else None for t in observations]
    row["token_arrival_ns"] = arrivals
    row["itl_ms"] = [
        (b - a) / 1e6 if a is not None and b is not None else None
        for a, b in zip(arrivals, arrivals[1:])
    ]
    row["output_tokens_per_s"] = len(ids) * 1e9 / (row["end_ns"] - row["start_ns"])


async def generate(session, prompt, sampling):
    row = {**prompt, "sse": [], "start_ns": time.monotonic_ns()}
    try:
        async with session.post(
            "/generate",
            json={
                "input_ids": prompt["input_ids"],
                "stream": True,
                "return_prompt_token_ids": True,
                "sampling_params": sampling,
            },
        ) as resp:
            if resp.status != 200 or resp.content_type != "text/event-stream":
                raise RuntimeError(f"/generate HTTP {resp.status}: {await resp.text()}")
            await read_events(resp.content, row["sse"])
    except Exception as exc:
        row["error"] = repr(exc)
    finally:
        row["end_ns"] = time.monotonic_ns()
    return row


async def workload(session, prompts, sampling, concurrency):
    # The FIFO semaphore admits requests in dataset order. Continuous closed-loop
    # refill uses the next question as soon as a connection becomes available.
    slots = asyncio.Semaphore(concurrency)

    async def run_one(prompt):
        async with slots:
            return await generate(session, prompt, sampling)

    rows = await asyncio.gather(*(run_one(p) for p in prompts))
    # Keep JSON decoding and prefix validation out of the timed workload.
    for row in rows:
        try:
            decode_events(row)
        except Exception as exc:
            row.setdefault("error", repr(exc))
    return rows


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1] if values else None


def timing(rows):
    if not rows or any("error" in row for row in rows):
        raise ValueError("cannot time a failed or empty workload")
    intervals = []
    possible = tokens = 0
    for row in rows:
        arrivals = row["token_arrival_ns"]
        intervals.extend(
            (b - a) / 1e6
            for a, b in zip(arrivals, arrivals[1:])
            if a is not None and b is not None
        )
        possible += max(0, len(arrivals) - 1)
        tokens += len(arrivals)
    seconds = (max(r["end_ns"] for r in rows) - min(r["start_ns"] for r in rows)) / 1e9
    p50, p95 = percentile(intervals, 0.5), percentile(intervals, 0.95)
    complete = possible == len(intervals)
    return {
        "duration_s": seconds,
        "output_tokens": tokens,
        "tokens_per_s": tokens / seconds,
        "coalesced_reads": sum(r["coalesced_reads"] for r in rows),
        "observed_intervals": len(intervals),
        "possible_intervals": possible,
        "observed_itl_p50_ms": p50,
        "observed_itl_p95_ms": p95,
        "itl_p50_ms": p50 if complete else None,
        "itl_p95_ms": p95 if complete else None,
    }


def first_difference(left, right):
    """First mismatch in ordered dataset rows, then in increasing token position."""
    for a, b in zip_longest(left, right):
        if a is None or b is None or a["id"] != b["id"]:
            return {"field": "id", "left": a and a["id"], "right": b and b["id"]}
        for field in ("input_ids", "output_ids"):
            for step, (x, y) in enumerate(zip_longest(a[field], b[field])):
                if x != y:
                    return {
                        "id": a["id"],
                        "field": field,
                        "token_index_0based": step,
                        "left": x,
                        "right": y,
                    }
        if a["finish_reason"] != b["finish_reason"]:
            return {
                "id": a["id"],
                "field": "finish_reason",
                "left": a["finish_reason"],
                "right": b["finish_reason"],
            }
    return None
