# SPDX-License-Identifier: Apache-2.0
"""Measure action serving over concurrent SGLang OpenPI WebSocket connections."""

import argparse
import asyncio
import json
import time
from contextlib import AsyncExitStack
from pathlib import Path

import numpy as np
import websockets

from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    pack_msgpack,
    unpack_msgpack,
)


def _observation(metadata: dict, rng: np.random.Generator) -> dict:
    inputs = metadata["input"]
    outputs = metadata["output"]
    return {
        **{
            f"observation.images.{name}": rng.integers(
                0, 256, (*inputs["image_size"], 3), dtype=np.uint8
            )
            for name in inputs["image_keys"]
        },
        "observation.state": rng.uniform(-1, 1, inputs["state_dim"]).astype(np.float32),
        "observation.noise": rng.standard_normal(
            (outputs["action_horizon"], outputs["padded_action_dim"]), dtype=np.float32
        ),
        "prompt": "Stack the two blocks.",
    }


async def _request(ws, observation, shape, timeout_s, ready):
    payload = pack_msgpack(observation)
    start = time.perf_counter()
    async with asyncio.timeout(timeout_s):
        await ws.send(payload)
        response = unpack_msgpack(await ws.recv())
    elapsed_ms = (time.perf_counter() - start) * 1000
    if "error" in response:
        raise RuntimeError(response["error"])
    actions = np.asarray(response["actions"])
    if actions.shape != shape or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite actions shaped {shape}, got {actions.shape}")
    return (
        response["server_timing"]["infer_ms"],
        elapsed_ms,
        (start - ready) * 1000 + elapsed_ms,
    )


async def _run(args) -> dict:
    rng = np.random.default_rng(args.seed)
    samples = [unpack_msgpack(path.read_bytes()) for path in args.observation]
    timings, wall_s = [], 0.0
    async with AsyncExitStack() as stack:
        clients = []
        for _ in range(args.concurrency):
            ws = await stack.enter_async_context(
                websockets.connect(
                    f"{args.url.rstrip('/')}/openpi/policy",
                    compression=None,
                    max_size=None,
                    open_timeout=args.timeout_s,
                )
            )
            async with asyncio.timeout(args.timeout_s):
                metadata = unpack_msgpack(await ws.recv())
            clients.append(ws)
        outputs = metadata["output"]
        shape = (outputs["action_horizon"], outputs["action_dim"])
        for index in range(args.warmup + args.requests):
            payloads = [
                (
                    samples[(index * len(clients) + i) % len(samples)]
                    if samples
                    else _observation(metadata, rng)
                )
                for i in range(len(clients))
            ]
            start = time.perf_counter()
            replies = await asyncio.gather(
                *(
                    _request(ws, payload, shape, args.timeout_s, start)
                    for ws, payload in zip(clients, payloads, strict=True)
                )
            )
            if index >= args.warmup:
                wall_s += time.perf_counter() - start
                timings.extend(replies)
    infer_ms, round_trip_ms, action_ready_ms = zip(*timings, strict=True)
    return {
        "model": metadata["model"],
        "dtype": metadata["runtime"]["materialize_dtype"],
        "cuda_graph_available": metadata["capabilities"]["cuda_graph"],
        "action_shape": shape,
        "num_inference_steps": metadata["defaults"]["num_inference_steps"],
        "concurrency": args.concurrency,
        "warmup_rounds": args.warmup,
        "requests": len(timings),
        "requests_per_second": len(timings) / wall_s,
        "seed": args.seed,
        **{
            f"{name}_p{p}": float(np.percentile(values, p))
            for name, values in (
                ("infer_ms", infer_ms),
                ("round_trip_ms", round_trip_ms),
                ("action_ready_ms", action_ready_ms),
            )
            for p in (50, 95, 99)
        },
        **(
            {
                "deadline_ms": args.deadline_ms,
                "on_time_requests": sum(
                    ms <= args.deadline_ms for ms in action_ready_ms
                ),
            }
            if args.deadline_ms is not None
            else {}
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default="ws://127.0.0.1:30000", help="WebSocket base URL"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--requests", type=int, default=50, help="Measured rounds per client"
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--deadline-ms", type=float, help="Observation-ready to decoded action budget"
    )
    parser.add_argument(
        "--observation",
        type=Path,
        action="append",
        default=[],
        help="Replay a packed OpenPI observation (repeat for more samples)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--timeout-s", type=int, default=180, help="Per-operation timeout in seconds"
    )
    args = parser.parse_args()
    if args.deadline_ms is not None and not (0 < args.deadline_ms < float("inf")):
        parser.error("--deadline-ms must be finite and positive")
    if args.warmup < 0 or args.requests < 1 or args.seed < 0:
        parser.error(
            "--warmup and --seed must be nonnegative and --requests must be positive"
        )
    if args.timeout_s <= 0 or args.concurrency < 1:
        parser.error("--timeout-s and --concurrency must be positive")
    try:
        result = asyncio.run(_run(args))
    except TimeoutError:
        parser.exit(
            1, f"Timed out communicating with {args.url} after {args.timeout_s}s\n"
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
