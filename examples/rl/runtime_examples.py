# SPDX-License-Identifier: Apache-2.0
"""SGLang runtime counterparts of vLLM examples/rl; see README.md."""

import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

import numpy as np
import sglang as sgl
from transformers import AutoConfig

PROMPTS = ["Hello, my name is", "The capital of France is", "The future of AI is"]


def require_success(result):
    if isinstance(result, tuple) and not result[0]:
        raise RuntimeError(str(result))
    if isinstance(result, dict) and result.get("success") is False:
        raise RuntimeError(str(result))


async def pause_test(engine, dp, seconds):
    from sglang.srt.managers.io_struct import (
        ContinueGenerationReqInput,
        PauseGenerationReqInput,
    )

    times = [[] for _ in range(dp)]
    outputs = [None] * dp
    ready = [asyncio.Event() for _ in range(dp)]

    async def consume(rank):
        stream = await engine.async_generate(
            prompt="Write a long story about a dragon. Once upon a time",
            sampling_params={
                "temperature": 0,
                "max_new_tokens": 256,
                "ignore_eos": True,
            },
            stream=True,
            routed_dp_rank=rank if dp > 1 else None,
        )
        async for part in stream:
            count = part["meta_info"]["completion_tokens"]
            if not times[rank] or count > times[rank][-1][0]:
                times[rank].append((count, time.monotonic()))
            outputs[rank] = part
            if count >= 5:
                ready[rank].set()

    tasks = [asyncio.create_task(consume(rank)) for rank in range(dp)]
    paused = False
    try:
        await asyncio.wait_for(asyncio.gather(*(e.wait() for e in ready)), 60)
        if any(t.done() for t in tasks):
            raise AssertionError("Generation ended before pause was exercised")
        await engine.tokenizer_manager.pause_generation(
            PauseGenerationReqInput(mode="in_place")
        )
        paused = True
        # Allow in-flight transport messages to drain before checking stillness.
        await asyncio.sleep(0.3)
        counts = [len(t) for t in times]
        start = time.monotonic()
        await asyncio.sleep(seconds)
        end = time.monotonic()
        assert counts == [len(t) for t in times], "Tokens advanced during pause"
        await engine.tokenizer_manager.continue_generation(ContinueGenerationReqInput())
        paused = False
        await asyncio.wait_for(asyncio.gather(*tasks), 120)
        assert all(o["meta_info"]["completion_tokens"] == 256 for o in outputs)
        assert all(any(stamp >= end for _, stamp in t) for t in times)
        return {
            "pause_seconds": end - start,
            "token_timestamps": times,
            "all_ranks_resumed": True,
        }
    finally:
        if paused:
            await engine.tokenizer_manager.continue_generation(
                ContinueGenerationReqInput()
            )
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def main(mode):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", required=True, help="Local checkpoint; no download needed"
    )
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--ep", type=int, default=1)
    p.add_argument("--dp", type=int, default=2 if mode == "dp_pause" else 1)
    p.add_argument("--pause-seconds", type=float, default=2)
    p.add_argument("--report", default=f"{mode}.json")
    args = p.parse_args()
    if args.ep < 1 or args.tp % args.ep:
        p.error("ep must be positive and divide tp")
    if args.tp < 1 or args.dp < 1 or args.pause_seconds <= 0:
        p.error("tp, dp and pause-seconds must be positive")
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    experts = getattr(config, "num_experts", getattr(config, "n_routed_experts", 0))
    if mode == "routed" and not experts:
        p.error(
            "Routed-expert validation requires a local MoE checkpoint; dense models cannot exercise it"
        )
    engine = sgl.Engine(
        model_path=args.model,
        tp_size=args.tp,
        ep_size=args.ep,
        dp_size=args.dp,
        dtype="bfloat16",
        load_format="dummy" if mode == "dummy" else "safetensors",
        context_length=512,
        mem_fraction_static=0.35,
        disable_cuda_graph=True,
        attention_backend="triton",
        random_seed=42,
        enable_deterministic_inference=mode in ("batch", "dummy", "routed"),
        disable_radix_cache=True,
        enable_return_routed_experts=mode == "routed",
    )
    report = {
        "mode": mode,
        "model": args.model,
        "tp": args.tp,
        "dp": args.dp,
        "ep": args.ep,
    }
    sampling = {"temperature": 0, "max_new_tokens": 16, "ignore_eos": True}
    try:
        if mode in ("pause", "dp_pause"):
            report.update(
                engine.loop.run_until_complete(
                    pause_test(engine, args.dp, args.pause_seconds)
                )
            )
        elif mode == "dummy":
            before = engine.generate(PROMPTS, sampling)
            require_success(
                engine.update_weights_from_disk(args.model, load_format="safetensors")
            )
            after = engine.generate(PROMPTS, sampling)
            require_success(
                engine.update_weights_from_disk(args.model, load_format="safetensors")
            )
            reference = engine.generate(PROMPTS, sampling)
            ids = lambda outputs: [o["output_ids"] for o in outputs]
            report.update(before=before, after=after, reference=reference)
            assert ids(before) != ids(after), "Dummy weights were not replaced"
            assert ids(after) == ids(reference), "Reload was not stable"
            report.update(before=before, after=after, reference=reference)
        elif mode == "batch":
            sampling.update(temperature=0.8, top_p=0.95, sampling_seed=42)
            singles = [
                engine.generate(prompt, sampling)["output_ids"] for prompt in PROMPTS
            ]
            engine.flush_cache()
            batch = [o["output_ids"] for o in engine.generate(PROMPTS, sampling)]
            engine.flush_cache()
            reverse = [
                o["output_ids"] for o in engine.generate(PROMPTS[::-1], sampling)
            ][::-1]
            report.update(singles=singles, batch=batch, reverse=reverse)
            assert singles == batch == reverse, (
                "Batch shape/order changed greedy outputs"
            )
        else:
            first = engine.generate(PROMPTS, sampling, return_routed_experts=True)
            engine.flush_cache()
            second = engine.generate(PROMPTS, sampling, return_routed_experts=True)
            report.update(first=first, second=second)
            for left, right in zip(first, second):
                a = np.frombuffer(
                    base64.b64decode(left["meta_info"]["routed_experts"]),
                    dtype=np.int32,
                )
                b = np.frombuffer(
                    base64.b64decode(right["meta_info"]["routed_experts"]),
                    dtype=np.int32,
                )
                assert a.size and np.all((a >= 0) & (a < experts))
                assert (
                    np.array_equal(a, b) and left["output_ids"] == right["output_ids"]
                )
            report.update(first=first, second=second)
        report["passed"] = True
    except Exception as exc:
        report.update(passed=False, error=repr(exc))
        raise
    finally:
        Path(args.report).write_text(json.dumps(report, indent=2))
        engine.shutdown()
