"""Compare throughput, latency and JSONL size with engine step tracing off and on."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from sglang.benchmark.server_traffic import run_benchmark
from sglang.benchmark.traffic_args import TrafficArgs
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

MODEL = os.getenv("SGLANG_SNAPSHOT_TEST_MODEL", "Qwen/Qwen3-8B")
# Prompt length, generation length, concurrency, request count.
WORKLOADS = {
    "short-decode": (128, 128, 4, 64),
    "long-decode": (4096, 128, 4, 64),
    "short-prefill": (128, 1, 4, 64),
    "long-prefill": (4096, 1, 4, 64),
    "high-concurrency": (1024, 128, 32, 128),
}


def trace_sizes(path, offset):
    # Include warmup in storage statistics only. Parse after the timed run.
    requests, steps = [], []
    with path.open("rb") as f:
        f.seek(offset)
        for line in f:
            row = json.loads(line)
            (requests if "rid" in row else steps).append(len(line))
    assert requests and steps, "No complete requests or steps were recorded"
    return {
        "trace_bytes": sum(requests) + sum(steps),
        "mean_request_bytes": sum(requests) / len(requests),
        "mean_step_bytes": sum(steps) / len(steps),
    }


def measure(model, name, path):
    input_len, output_len, concurrency, count = WORKLOADS[name]
    offset = path.stat().st_size if path else 0
    result = run_benchmark(
        TrafficArgs(
            model=model,
            base_url=DEFAULT_URL_FOR_TEST,
            dataset_name="random-ids",
            tokenize_prompt=True,
            random_input_len=input_len,
            random_output_len=output_len,
            random_range_ratio=1.0,
            num_prompts=count,
            max_concurrency=concurrency,
            warmup_requests=4,
            flush_cache=True,
            seed=42,
            output_file=os.devnull,
        )
    )
    assert result["completed"] == count
    assert result["total_input_tokens"] == count * input_len
    assert result["total_output_tokens"] == count * output_len
    metrics = {
        key: result[key]
        for key in (
            "output_throughput",
            "request_throughput",
            "mean_ttft_ms",
            "mean_e2e_latency_ms",
        )
    }
    if output_len > 1:
        metrics["mean_tpot_ms"] = result["mean_tpot_ms"]
    if path:
        metrics.update(trace_sizes(path, offset))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=MODEL)
    parser.add_argument(
        "--workload", nargs="+", choices=WORKLOADS, default=list(WORKLOADS)
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    results = {"model": args.model_path, "off": [], "on": []}
    for _ in range(args.runs):
        for setting in ("off", "on"):
            with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
                path = Path(tmp) / "steps.jsonl" if setting == "on" else None
                flags = ["--random-seed", "42"]
                if path:
                    flags.extend(["--engine-step-trace", str(path)])
                server = popen_launch_server(
                    args.model_path,
                    DEFAULT_URL_FOR_TEST,
                    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                    other_args=flags,
                )
                try:
                    results[setting].append(
                        {
                            name: measure(args.model_path, name, path)
                            for name in args.workload
                        }
                    )
                finally:
                    terminate_and_kill_process_tree(server)

    report = json.dumps(results, indent=2)
    print(report)
    if args.report:
        args.report.write_text(report + "\n")


if __name__ == "__main__":
    main()
