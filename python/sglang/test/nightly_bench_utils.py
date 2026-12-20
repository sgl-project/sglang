import json
import os
from math import inf
from typing import List, Optional

from pydantic import BaseModel

# TODO:
# There is huge redundancy between BenchmarkResult and ServerBatchResult, and redundancy between to_markdown_row, generate_markdown_report, get_report_summary.
# We should refactor them to reduce the code duplication.
# 1. Delete the BenchmarkResult use ServerBatchResult directly.
# 2. Merge all related markdown rendering functions into ServerBatchResult


def _raw_itl_ms(batch_size: int, output_throughput: float) -> float:
    return 1 / (output_throughput / batch_size) * 1000


def safe_itl_ms(batch_size: int, output_throughput: float) -> Optional[float]:
    if batch_size <= 0 or not 0 < output_throughput < inf:
        return None

    try:
        itl = _raw_itl_ms(batch_size=batch_size, output_throughput=output_throughput)
    except ZeroDivisionError:
        # NOTE: A positive per-request throughput can underflow to zero.
        return None
    return itl if 0 < itl < inf else None


def safe_cost_per_million(
    throughput: float, hourly_cost: float, util: float = 1.0
) -> Optional[float]:
    if not (0 < throughput < inf and 0 < hourly_cost < inf and 0 < util < inf):
        return None

    effective_throughput = throughput * util
    if not 0 < effective_throughput < inf:
        return None

    cost = 1e6 / effective_throughput / 3600 * hourly_cost
    return cost if 0 < cost < inf else None


def _fmt_metric(value: Optional[float], fmt: str = ".2f") -> str:
    return format(value, fmt) if value is not None and 0 < value < inf else "n/a"


class BenchmarkResult(BaseModel):
    """Pydantic model for benchmark results table data, for a single isl and osl"""

    model_path: str
    run_name: str
    batch_size: int
    input_len: int
    output_len: int
    total_output_tokens: Optional[int] = None
    latency: float
    input_throughput: float
    output_throughput: float
    overall_throughput: float
    last_ttft: float
    last_gen_throughput: float
    acc_length: Optional[float] = None
    profile_link_extend: Optional[str] = None
    profile_link_decode: Optional[str] = None
    server_args: Optional[List[str]] = None

    def to_markdown_row(
        self,
        acc_latency: Optional[float] = None,
        include_latency_breakdown: bool = False,
    ) -> str:
        """Convert this benchmark result to a markdown table row."""

        itl = safe_itl_ms(
            batch_size=self.batch_size, output_throughput=self.output_throughput
        )
        input_throughput = _fmt_metric(self.input_throughput)
        output_throughput = _fmt_metric(self.output_throughput)

        if not include_latency_breakdown:
            hourly_cost = 2  # NOTE: The report assumes one H100 at $2/hour.
            accept_length = (
                round(self.acc_length, ndigits=2)
                if self.acc_length is not None and 0 < self.acc_length < inf
                else "n/a"
            )
            input_cost = safe_cost_per_million(
                throughput=self.input_throughput, hourly_cost=hourly_cost, util=0.7
            )
            output_cost = safe_cost_per_million(
                throughput=self.output_throughput, hourly_cost=hourly_cost
            )

            return (
                f"| {self.batch_size} | {self.input_len} | {self.latency:.2f} | "
                f"{input_throughput} | {output_throughput} | {accept_length} | "
                f"{_fmt_metric(itl)} | {_fmt_metric(input_cost)} | {_fmt_metric(output_cost)} |\n"
            )

        acc_latency_str = f"{acc_latency:.2f}" if acc_latency is not None else "n/a"

        return (
            f"| {self.batch_size} | {self.input_len} | {self.output_len} | "
            f"{self.latency:.2f} | {self.last_ttft:.2f} | {_fmt_metric(itl)} | "
            f"{input_throughput} | {output_throughput} | {acc_latency_str} |\n"
        )


def generate_markdown_report(
    results: List[BenchmarkResult],
    variant: Optional[str] = None,
    acc_latency: Optional[float] = None,
    include_latency_breakdown: bool = False,
) -> str:
    """Generate a markdown report from a list of BenchmarkResult object from a single run."""
    if not results:
        return ""

    # Build model header with run_name if it's not "default"
    model_header = results[0].model_path
    if results[0].run_name and results[0].run_name != "default":
        model_header += f" ({results[0].run_name})"

    # Include GPU config in model header if available
    gpu_config = os.getenv("GPU_CONFIG", "")
    if gpu_config:
        model_header += f" [{gpu_config}]"

    if variant:
        model_header += f" ({variant})"

    summary = f"### {model_header}\n"

    if include_latency_breakdown:
        summary += "| batch size | input len | output len | perf latency (s) | FTL (s) | ITL (ms) | input throughput (tok/s) | next token throughput (tok/s) | acc latency (s) |\n"
        summary += "| ---------- | --------- | ---------- | ---------------- | ------- | -------- | ------------------------------ | ----------------------------- | --------------- |\n"
    else:
        summary += "| batch size | input len | latency (s) | input throughput (tok/s)  | output throughput (tok/s) | acc length | ITL (ms) | input cost ($/1M) | output cost ($/1M) |\n"
        summary += "| ---------- | --------- | ----------- | ------------------------- | ------------------------- | ---------- | -------- | ----------------- | ------------------ |\n"

    # all results should share the same isl & osl
    for result in results:
        summary += result.to_markdown_row(
            acc_latency=acc_latency,
            include_latency_breakdown=include_latency_breakdown,
        )

    return summary


def generate_simple_markdown_report(
    results: List[BenchmarkResult],
    default_gpu_config: str = "",
    *,
    guard_itl: bool = True,
) -> str:
    """Generate a markdown report without the H100-priced cost columns.

    Drops the leading result when it is a warmup run, which the caller requests
    by repeating the first batch size. Some suites require the raw ITL
    calculation to fail on zero throughput.
    """
    if not results:
        return ""

    model_header = results[0].model_path
    if results[0].run_name and results[0].run_name != "default":
        model_header += f" ({results[0].run_name})"

    gpu_config = os.getenv("GPU_CONFIG", default_gpu_config)
    if gpu_config:
        model_header += f" [{gpu_config}]"

    summary = f"### {model_header}\n"
    summary += "| batch size | input len | latency (s) | input throughput (tok/s) | output throughput (tok/s) | ITL (ms) |\n"
    summary += "| ---------- | --------- | ----------- | ------------------------ | ------------------------- | -------- |\n"

    report_results = (
        results[1:]
        if len(results) > 1 and results[0].batch_size == results[1].batch_size
        else results
    )

    for result in report_results:
        if guard_itl:
            itl = safe_itl_ms(
                batch_size=result.batch_size, output_throughput=result.output_throughput
            )
            itl_str = _fmt_metric(itl)
            input_throughput = _fmt_metric(result.input_throughput)
            output_throughput = _fmt_metric(result.output_throughput)
        else:
            itl = _raw_itl_ms(
                batch_size=result.batch_size, output_throughput=result.output_throughput
            )
            itl_str = f"{itl:.2f}"
            input_throughput = f"{result.input_throughput:.2f}"
            output_throughput = f"{result.output_throughput:.2f}"
        summary += (
            f"| {result.batch_size} | {result.input_len} | {result.latency:.2f} | "
            f"{input_throughput} | {output_throughput} | {itl_str} |\n"
        )

    return summary


def save_results_as_pydantic_models(
    results: List,
    pydantic_result_filename: str,
    model_path: str,
    server_args: Optional[List[str]] = None,
):
    """Save benchmark results as JSON using Pydantic models."""
    json_results = []

    for res in results:
        profile_link_extend = None
        profile_link_decode = None

        if res.profile_link:
            # Collect all trace files, preferring TP-0 to match upload behavior
            # (only TP-0 traces are published to avoid duplicates)
            extend_files = []
            decode_files = []
            for file in os.listdir(res.profile_link):
                if file.endswith(".trace.json.gz") or file.endswith(".trace.json"):
                    if "extend" in file.lower() or "prefill" in file.lower():
                        extend_files.append(file)
                    elif "decode" in file.lower():
                        decode_files.append(file)

            # Sort to prefer TP-0 files (TP-0 < TP-1 < TP-2... alphabetically)
            extend_files.sort()
            decode_files.sort()

            if extend_files:
                profile_link_extend = os.path.join(res.profile_link, extend_files[0])
            if decode_files:
                profile_link_decode = os.path.join(res.profile_link, decode_files[0])

        benchmark_result = BenchmarkResult(
            model_path=model_path,
            run_name=res.run_name,
            batch_size=res.batch_size,
            input_len=res.input_len,
            output_len=res.output_len,
            total_output_tokens=res.total_output_tokens,
            latency=res.latency,
            input_throughput=res.input_throughput,
            output_throughput=res.output_throughput,
            overall_throughput=res.overall_throughput,
            last_gen_throughput=res.last_gen_throughput,
            last_ttft=res.last_ttft,
            acc_length=res.acc_length,
            profile_link_extend=profile_link_extend,
            profile_link_decode=profile_link_decode,
            server_args=server_args,
        )
        json_results.append(benchmark_result.model_dump())

    with open(pydantic_result_filename, "w", encoding="utf-8") as f:
        json.dump(json_results, f, indent=2, ensure_ascii=False)
