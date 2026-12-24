"""Shared MI35x DeepSeek V4 launch and 8k/1k server_batch probe."""

import json
import os
import subprocess

from sglang.test.test_utils import (
    is_in_ci,
    popen_launch_server,
    write_github_step_summary,
)


def launch_deepseek_v4(model, base_url, timeout, env):
    other_args = [
        "--trust-remote-code",
        "--tp",
        "8",
        "--disable-radix-cache",
        "--attention-backend",
        "dsv4",
        "--max-running-requests",
        "256",
        "--page-size",
        "256",
        "--mem-fraction-static",
        "0.90",
        "--swa-full-tokens-ratio",
        "0.1",
        "--chunked-prefill-size",
        "8192",
        "--disable-shared-experts-fusion",
        "--tool-call-parser",
        "deepseekv4",
        "--reasoning-parser",
        "deepseek-v4",
    ]

    return popen_launch_server(
        model, base_url, timeout=timeout, other_args=other_args, env=env
    )


def check_perf_8k_1k(case, label, json_output):
    if os.path.exists(json_output):
        os.remove(json_output)

    # First "1" is a warmup; the markdown report below skips it.
    batch_sizes = ["1", "1", "2", "4", "8", "16", "32"]
    cmd = [
        "python3",
        "-m",
        "sglang.benchmark.server_batch",
        "--base-url",
        case.base_url,
        "--batch-size",
        *batch_sizes,
        "--input-len",
        "8192",
        "--output-len",
        "1024",
        "--show-report",
        f"--pydantic-result-filename={json_output}",
        "--no-append-to-github-summary",
        "--trust-remote-code",
    ]
    print(f"Running benchmark: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(f"STDERR: {result.stderr}")
        case.fail(f"server_batch failed (rc={result.returncode})")

    case.assertTrue(
        os.path.exists(json_output),
        f"Benchmark JSON output {json_output} not found",
    )
    with open(json_output) as f:
        results_data = json.load(f)
    case.assertTrue(results_data, "No benchmark results returned")

    if (
        len(results_data) > 1
        and results_data[0]["batch_size"] == results_data[1]["batch_size"]
    ):
        report_results = results_data[1:]
    else:
        report_results = results_data

    summary_lines = [
        f"### test_perf_8k_1k ({label})",
        "input_len=8192 output_len=1024",
        "",
        "| batch size | latency (s) | input throughput (tok/s) | output throughput (tok/s) | ITL (ms) |",
        "| ---------- | ----------- | ------------------------ | ------------------------- | -------- |",
    ]
    for r in report_results:
        bs = r["batch_size"]
        latency = r.get("latency", 0.0)
        in_tp = r.get("input_throughput", 0.0)
        out_tp = r.get("output_throughput", 0.0)
        itl = 1 / (out_tp / bs) * 1000 if out_tp > 0 else float("inf")
        summary_lines.append(
            f"| {bs} | {latency:.2f} | {in_tp:.2f} | {out_tp:.2f} | {itl:.2f} |"
        )
        print(
            f"bs={bs} latency={latency:.2f}s "
            f"in_tp={in_tp:.2f} tok/s out_tp={out_tp:.2f} tok/s ITL={itl:.2f}ms"
        )

    if is_in_ci():
        write_github_step_summary("\n".join(summary_lines) + "\n")
