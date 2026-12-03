# SPDX-License-Identifier: Apache-2.0
"""Measure LingBot-VLA-2.0 action latency on a running OpenPI WebSocket server."""

import argparse
import asyncio
import json
import time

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


async def _run(
    url: str, warmup: int, requests: int, seed: int, timeout_s: float
) -> dict:
    rng = np.random.default_rng(seed)
    infer_ms, round_trip_ms = [], []
    async with websockets.connect(
        f"{url.rstrip('/')}/openpi/policy",
        compression=None,
        max_size=None,
        open_timeout=timeout_s,
    ) as ws:
        async with asyncio.timeout(timeout_s):
            metadata = unpack_msgpack(await ws.recv())
        if metadata.get("policy_family") != "lingbot_vla_v2":
            raise ValueError(f"Expected a LingBot-VLA-2.0 service at {url}")
        outputs = metadata["output"]
        shape = (outputs["action_horizon"], outputs["action_dim"])
        for index in range(warmup + requests):
            payload = pack_msgpack(_observation(metadata, rng))
            start = time.perf_counter()
            async with asyncio.timeout(timeout_s):
                await ws.send(payload)
                response = unpack_msgpack(await ws.recv())
            elapsed_ms = (time.perf_counter() - start) * 1000
            if "error" in response:
                raise RuntimeError(response["error"])
            actions = np.asarray(response["actions"])
            if actions.shape != shape:
                raise ValueError(f"Expected action shape {shape}, got {actions.shape}")
            if not np.isfinite(actions).all():
                raise ValueError("Server returned non-finite actions")
            if index >= warmup:
                infer_ms.append(response["server_timing"]["infer_ms"])
                round_trip_ms.append(elapsed_ms)

    return {
        "model": metadata["model"],
        "dtype": metadata["runtime"]["materialize_dtype"],
        "cuda_graph_available": metadata["capabilities"]["cuda_graph"],
        "action_shape": shape,
        "num_inference_steps": metadata["defaults"]["num_inference_steps"],
        "warmup": warmup,
        "requests": requests,
        "seed": seed,
        "infer_ms_p50": np.percentile(infer_ms, 50),
        "infer_ms_p95": np.percentile(infer_ms, 95),
        "round_trip_ms_p50": np.percentile(round_trip_ms, 50),
        "round_trip_ms_p95": np.percentile(round_trip_ms, 95),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default="ws://127.0.0.1:30000", help="WebSocket base URL"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--timeout-s", type=int, default=180, help="Per-operation timeout in seconds"
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.requests < 1 or args.seed < 0:
        parser.error(
            "--warmup and --seed must be nonnegative and --requests must be positive"
        )
    if args.timeout_s <= 0:
        parser.error("--timeout-s must be positive")
    try:
        result = asyncio.run(
            _run(args.url, args.warmup, args.requests, args.seed, args.timeout_s)
        )
    except TimeoutError:
        parser.exit(
            1, f"Timed out communicating with {args.url} after {args.timeout_s}s\n"
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
