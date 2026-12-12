"""Report-only serving benchmarks for the Xeon nightly.

The nightly one-batch performance gates use batch 16 on a single server, which
keeps the decode GEMM/MoE M dimension large. Small-M decode regressions (for
example, CPU INT4 MoE scheduling changes) can hide behind that shape, so this
helper additionally measures a small-concurrency serving workload that mirrors
the weekly CPU serving benchmark:

    sglang serve ... --tp 3 --dp-size 2  (one rank per NUMA/SNC node on GNR)
    python3 -m sglang.benchmark.server_traffic --dataset-name random \
        --random-input-len 2048 --random-output-len 2048 --random-range-ratio 1.0 \
        --request-rate inf --max-concurrency 4 --num-prompts 4 --warmup-requests 4

The results are written as JSON for the nightly trend report. There is no
absolute performance threshold here: the test only fails if the server cannot
start or the benchmark does not complete every request.
"""

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional

from sglang.srt.utils import kill_process_tree
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, popen_launch_server

RESULTS_DIR = "performance_results_serving"

# Server flags of the weekly CPU serving benchmark. Unlike the nightly
# one-batch tests, it does not enable torch.compile.
XEON_SERVING_BASE_ARGS = [
    "--device",
    "cpu",
    "--trust-remote-code",
    "--disable-radix-cache",
    "--disable-overlap-schedule",
]


@dataclass(frozen=True)
class XeonServingConfig:
    tp_size: int = 3
    dp_size: int = 2
    input_len: int = 2048
    output_len: int = 2048
    max_concurrency: int = 4
    num_prompts: int = 4
    warmup_requests: int = 4
    random_range_ratio: float = 1.0
    seed: int = 1
    # Per-benchmark client timeout; the server launch timeout is separate.
    bench_timeout_s: int = 3600

    @property
    def name(self) -> str:
        return (
            f"serving_tp{self.tp_size}_dp{self.dp_size}_"
            f"{self.input_len}x{self.output_len}_c{self.max_concurrency}"
        )


@dataclass
class XeonServingResult:
    model_path: str
    config: str
    passed: bool
    error: Optional[str] = None
    completed: Optional[int] = None
    num_prompts: Optional[int] = None
    mean_itl_ms: Optional[float] = None
    median_itl_ms: Optional[float] = None
    p99_itl_ms: Optional[float] = None
    mean_tpot_ms: Optional[float] = None
    mean_ttft_ms: Optional[float] = None
    median_ttft_ms: Optional[float] = None
    output_throughput: Optional[float] = None
    total_throughput: Optional[float] = None
    duration_s: Optional[float] = None
    server_args: List[str] = field(default_factory=list)
    bench_command: List[str] = field(default_factory=list)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None


def _local_tokenizer(model_path: str) -> str:
    """Prefer the cached snapshot so the client does not stall on the HF Hub."""
    try:
        from sglang.srt.utils import find_local_repo_dir

        local_dir = find_local_repo_dir(model_path, revision=None)
        if local_dir and os.path.isdir(local_dir):
            return local_dir
    except Exception:
        pass
    return model_path


def _safe_name(model_path: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_path)


def _write_summary(results: List[XeonServingResult], title: str) -> None:
    lines = [
        f"### {title}",
        "",
        "Report-only (no threshold). Compared with recent runs on the same "
        "machine in the nightly trend report.",
        "",
        "| model | config | status | mean ITL (ms) | median ITL (ms) | "
        "mean TTFT (ms) | output tok/s | completed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def fmt(v, digits=2):
        return "-" if v is None else f"{v:.{digits}f}"

    for r in results:
        status = "✅" if r.passed else f"❌ {r.error or ''}".strip()
        lines.append(
            f"| {r.model_path} | {r.config} | {status} | {fmt(r.mean_itl_ms)} | "
            f"{fmt(r.median_itl_ms)} | {fmt(r.mean_ttft_ms, 1)} | "
            f"{fmt(r.output_throughput)} | {r.completed}/{r.num_prompts} |"
        )
    text = "\n".join(lines) + "\n\n"
    print(text)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(text)


def run_xeon_serving_benchmark(
    model_path: str,
    extra_server_args: List[str],
    launch_timeout: float,
    config: XeonServingConfig = XeonServingConfig(),
    base_url: str = DEFAULT_URL_FOR_TEST,
) -> XeonServingResult:
    server_args = list(extra_server_args) + [
        "--tp",
        str(config.tp_size),
        "--dp-size",
        str(config.dp_size),
    ]
    bench_command = [
        sys.executable,
        "-m",
        "sglang.benchmark.server_traffic",
        "--backend",
        "sglang",
        "--base-url",
        base_url,
        "--model",
        model_path,
        "--tokenizer",
        _local_tokenizer(model_path),
        "--dataset-name",
        "random",
        "--random-input-len",
        str(config.input_len),
        "--random-output-len",
        str(config.output_len),
        "--random-range-ratio",
        str(config.random_range_ratio),
        "--request-rate",
        "inf",
        "--max-concurrency",
        str(config.max_concurrency),
        "--num-prompts",
        str(config.num_prompts),
        "--warmup-requests",
        str(config.warmup_requests),
        "--seed",
        str(config.seed),
    ]
    result = XeonServingResult(
        model_path=model_path,
        config=config.name,
        passed=False,
        num_prompts=config.num_prompts,
        server_args=server_args,
        bench_command=bench_command,
    )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = int(time.time())
    raw_path = os.path.join(
        RESULTS_DIR, f"raw_{_safe_name(model_path)}_{config.name}_{stamp}.jsonl"
    )
    bench_command += ["--output-file", raw_path]

    process = None
    try:
        print(f"Launching {model_path} with {' '.join(server_args)}", flush=True)
        process = popen_launch_server(
            model_path,
            base_url,
            timeout=launch_timeout,
            other_args=server_args,
        )
        print(f"Running command: {' '.join(bench_command)}", flush=True)
        result.started_at = time.time()
        subprocess.run(bench_command, check=True, timeout=config.bench_timeout_s)
        result.finished_at = time.time()

        with open(raw_path, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        if not records:
            raise RuntimeError(f"benchmark wrote no result to {raw_path}")
        raw = records[-1]
        result.completed = raw.get("completed")
        for key in (
            "mean_itl_ms",
            "median_itl_ms",
            "p99_itl_ms",
            "mean_tpot_ms",
            "mean_ttft_ms",
            "median_ttft_ms",
            "output_throughput",
            "total_throughput",
        ):
            setattr(result, key, raw.get(key))
        result.duration_s = raw.get("duration")
        if result.completed != config.num_prompts:
            raise RuntimeError(
                f"completed {result.completed}/{config.num_prompts} requests"
            )
        result.passed = True
    except Exception as e:  # report every model even when one fails
        result.error = f"{type(e).__name__}: {e}"
        print(f"✗ {model_path} serving benchmark failed: {result.error}", flush=True)
    finally:
        if process is not None:
            kill_process_tree(process.pid)
            # Let the DP/TP workers release memory before the next model.
            time.sleep(5)

    out_path = os.path.join(
        RESULTS_DIR, f"result_{_safe_name(model_path)}_{config.name}_{stamp}.json"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2)
    return result


def run_xeon_serving_suite(
    models: List[tuple],
    launch_timeout: float,
    title: str,
    config: XeonServingConfig = XeonServingConfig(),
) -> List[XeonServingResult]:
    """Run each (model_path, extra_server_args) and append one summary table."""
    results = [
        run_xeon_serving_benchmark(path, args, launch_timeout, config)
        for path, args in models
    ]
    _write_summary(results, title)
    return results
