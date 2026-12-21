"""Measure long decode and replay full and padded decode batches on one GPU."""

import json
import os
import random
import tempfile
from pathlib import Path

import requests

from sglang.benchmark.server_traffic import run_benchmark
from sglang.benchmark.traffic_args import TrafficArgs
from sglang.srt.debug_utils.replay_engine_step import records, replay
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

MODEL = os.getenv("SGLANG_SNAPSHOT_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


def measure():
    result = run_benchmark(
        TrafficArgs(
            model=MODEL,
            base_url=DEFAULT_URL_FOR_TEST,
            dataset_name="random-ids",
            tokenize_prompt=True,
            random_input_len=4096,
            random_output_len=32,
            random_range_ratio=1.0,
            num_prompts=32,
            max_concurrency=4,
            warmup_requests=4,
            flush_cache=True,
            seed=42,
            output_file=os.devnull,
        )
    )
    assert result["completed"] == 32
    assert result["total_input_tokens"] == 32 * 4096
    assert result["total_output_tokens"] == 32 * 32
    return {key: result[key] for key in ("output_throughput", "mean_tpot_ms")}


def record_step(path, rng, name, lengths):
    rids = [f"{name}-{i}" for i in range(len(lengths))]
    response = requests.post(
        DEFAULT_URL_FOR_TEST + "/generate",
        json={
            "rid": rids,
            "input_ids": [rng.choices(range(1000, 20000), k=n) for n in lengths],
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 32,
                "ignore_eos": True,
            },
        },
        timeout=120,
    )
    response.raise_for_status()

    # After 16 generated tokens, decode consumes token 16 and predicts 17.
    seq_lens = [n + 16 for n in lengths]
    target = next(
        (
            row
            for row in records(path)
            if row.get("mode") == "DECODE"
            and row["rids"] == rids
            and row["seq_lens"] == seq_lens
        ),
        None,
    )
    assert target is not None, (
        f"Expected {name} requests in one decode step at {seq_lens}"
    )
    assert target["graph_size"] == 4, (
        f"{name}: expected bucket 4, got {target['graph_size']}"
    )
    assert target["tokens"] == [out["output_ids"][16] for out in response.json()]
    return target["step"]


def main():
    results = {}
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        path = Path(tmp) / "steps.jsonl"
        for setting in ("off", "on"):
            flags = [
                "--random-seed",
                "42",
                "--chunked-prefill-size",
                "-1",
                "--max-prefill-tokens",
                "32768",
                "--cuda-graph-bs-decode",
                "1",
                "2",
                "4",
            ]
            if setting == "on":
                flags.extend(["--engine-step-trace", str(path)])
            server = popen_launch_server(
                MODEL,
                DEFAULT_URL_FOR_TEST,
                DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=flags,
            )
            try:
                results[setting] = [measure(), measure()]
                if setting == "on":
                    rng = random.Random(42)
                    steps = [
                        record_step(path, rng, "long", [4096] * 4),
                        record_step(path, rng, "padded", [128, 512, 2048]),
                    ]
            finally:
                terminate_and_kill_process_tree(server)

        print(json.dumps(results, indent=2))
        for step in steps:
            replay(path, step, MODEL)


if __name__ == "__main__":
    main()
