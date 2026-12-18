# SPDX-License-Identifier: Apache-2.0
"""Compare running SGLang servers with the same seeded random-ID workload.

Start one server at a time, for example

    sglang serve --model-path Qwen/Qwen2.5-1.5B-Instruct --attention-backend kvarn \
        --kv-cache-dtype kvarn_k4v4 --page-size 64 --max-running-requests 16 \
        --chunked-prefill-size 1024 --cuda-graph-backend-prefill disabled
    python benchmark/kvarn/bench_kvarn_serving.py --tag k4v4 --concurrency 1 4 8

For a dense baseline use --attention-backend triton and omit --kv-cache-dtype.
Use --gpu-index only when the client and server share a machine. The sampled
peak includes all processes on that physical GPU, including during warmup.
"""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread


@contextmanager
def sample_memory(index):
    stats = {}
    if index is None:
        yield stats
        return

    import pynvml

    pynvml.nvmlInit()
    try:
        gpu = pynvml.nvmlDeviceGetHandleByIndex(index)
        stop = Event()

        def sample():
            used = pynvml.nvmlDeviceGetMemoryInfo(gpu).used / (1024**2)
            stats["peak_device_mib"] = max(used, stats.get("peak_device_mib", 0))

        def monitor():
            while not stop.wait(0.1):
                sample()

        sample()
        thread = Thread(target=monitor, daemon=True)
        thread.start()
        try:
            yield stats
        finally:
            stop.set()
            thread.join()
            sample()
    finally:
        pynvml.nvmlShutdown()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", help="Defaults to the model reported by the server")
    parser.add_argument(
        "--tag", default="kvarn", help="Label for this server configuration"
    )
    parser.add_argument("--input-len", type=int, default=2048)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--range-ratio", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument(
        "--num-prompts", type=int, help="Default is max(3, 2 * concurrency)"
    )
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument(
        "--flush-cache", action="store_true", help="Clear the server cache after warmup"
    )
    parser.add_argument(
        "--gpu-index", type=int, help="Sample local GPU memory via NVML every 100 ms"
    )
    parser.add_argument(
        "--output-file", type=Path, help="Append one JSONL summary per concurrency"
    )
    args = parser.parse_args()
    if min(args.input_len, args.output_len, *args.concurrency) < 1 or (
        args.num_prompts is not None and args.num_prompts < 1
    ):
        parser.error("Lengths, concurrency and prompt count must be positive")
    if not 0 < args.range_ratio <= 1:
        parser.error("--range-ratio must be in (0, 1]")
    if args.output_file:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)

    from sglang.benchmark.server_traffic import run_benchmark
    from sglang.benchmark.traffic_args import TrafficArgs

    for concurrency in args.concurrency:
        workload = TrafficArgs(
            backend="sglang",
            base_url=args.base_url.rstrip("/"),
            model=args.model,
            tag=args.tag,
            dataset_name="random-ids",
            tokenize_prompt=True,
            random_input_len=args.input_len,
            random_output_len=args.output_len,
            random_range_ratio=args.range_ratio,
            num_prompts=args.num_prompts or max(3, 2 * concurrency),
            max_concurrency=concurrency,
            seed=args.seed,
            warmup_requests=1,
            flush_cache=args.flush_cache,
            output_file=os.devnull,
        )
        with sample_memory(args.gpu_index) as memory:
            result = run_benchmark(workload)
        if result["completed"] != workload.num_prompts:
            raise RuntimeError(
                f"Only {result['completed']} of {workload.num_prompts} requests completed"
            )
        summary = {
            key: result[key]
            for key in (
                "tag",
                "max_concurrency",
                "completed",
                "request_throughput",
                "output_throughput",
                "median_ttft_ms",
                "median_tpot_ms",
                "p99_ttft_ms",
                "p99_tpot_ms",
            )
        }
        summary.update(
            input_len=args.input_len,
            output_len=args.output_len,
            seed=args.seed,
            range_ratio=args.range_ratio,
            **memory,
        )
        line = json.dumps(summary)
        print(line, flush=True)
        if args.output_file:
            with args.output_file.open("a") as output:
                print(line, file=output)


if __name__ == "__main__":
    main()
