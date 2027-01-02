# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/6366efc67b0aedd2c1721c14385370e50b297fb3/benchmarks/benchmark_serving.py

"""Metrics of a serving traffic benchmark run, computed from its request outputs."""

from __future__ import annotations

import importlib.util
import shutil
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from sglang.benchmark.datasets import DatasetRow
    from sglang.benchmark.traffic_requests import RequestFuncOutput

TERM_PLOTLIB_AVAILABLE = (importlib.util.find_spec("termplotlib") is not None) and (
    shutil.which("gnuplot") is not None
)


@dataclass
class BenchmarkMetrics:
    # Request counts and token totals
    completed: int
    total_input: int
    total_input_text: int
    total_input_vision: int
    total_output: int
    total_output_retokenized: int

    # Throughput (req/s and tok/s)
    request_throughput: float
    input_throughput: float
    output_throughput: float
    output_throughput_retokenized: float
    total_throughput: float
    total_throughput_retokenized: float

    # TTFT - Time to First Token (ms)
    mean_ttft_ms: float
    median_ttft_ms: float
    std_ttft_ms: float
    p90_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float

    # TPOT - Time per Output Token, excluding the first token (ms)
    mean_tpot_ms: float
    median_tpot_ms: float
    std_tpot_ms: float
    p90_tpot_ms: float
    p95_tpot_ms: float
    p99_tpot_ms: float

    # ITL - Inter-Token Latency (ms)
    # Which convention produced the values below: "per-token" divides each streamed
    # chunk's gap by the tokens it carried, "per-chunk" reports the gap as-is.
    itl_convention: str
    mean_itl_ms: float
    median_itl_ms: float
    std_itl_ms: float
    p90_itl_ms: float
    p95_itl_ms: float
    p99_itl_ms: float
    max_itl_ms: float

    # E2E - End-to-End request latency (ms)
    mean_e2e_latency_ms: float
    median_e2e_latency_ms: float
    std_e2e_latency_ms: float
    p90_e2e_latency_ms: float
    p95_e2e_latency_ms: float
    p99_e2e_latency_ms: float

    # Concurrency and peak metrics
    concurrency: float
    max_output_tokens_per_s: float = 0.0
    max_concurrent_requests: int = 0


def retokenize_output_len(
    output: RequestFuncOutput,
    tokenizer: PreTrainedTokenizerBase,
) -> int:
    """Retokenize generated_text and any extra_generated_texts independently."""
    if not output.success:
        return 0
    return len(tokenizer.encode(output.generated_text, add_special_tokens=False)) + sum(
        len(tokenizer.encode(extra, add_special_tokens=False))
        for extra in (getattr(output, "extra_generated_texts", None) or ())
        if extra
    )


def calculate_metrics(
    input_requests: Optional[List[DatasetRow]],
    outputs: List[RequestFuncOutput],
    dur_s: float,
    tokenizer: PreTrainedTokenizerBase,
    backend: str,
    accept_length: Optional[float] = None,
    plot_throughput: bool = False,
) -> Tuple[BenchmarkMetrics, List[int]]:
    output_lens: List[int] = []
    retokenized_output_lens: List[int] = []
    total_input = 0
    total_input_text = 0
    total_input_vision = 0
    completed = 0
    itls: List[float] = []
    tpots: List[float] = []
    ttfts: List[float] = []
    e2e_latencies: List[float] = []
    retokenized_itls: List[float] = []

    # Per-token ITL divides each streamed chunk's gap by the tokens that chunk carried.
    # It only differs from the per-chunk gap when chunks carry more than one token, which
    # is observable from the response stream for any streaming backend. Gating it on the
    # backend name instead means one run can measure two systems under two definitions.
    # backend and accept_length are no longer read here; callers still pass them.
    # text_chunks holds every chunk after the first, so a stream of single-token chunks
    # has output_len == len(text_chunks) + 1. output_len is only a token count when
    # output_len_exact is set; otherwise it may be the requested max of a stream that
    # stopped early, and the gaps stay per-chunk.
    # completion_tokens also counts tokens that stream no text: the EOS or stop token
    # and the tokens of a matched stop string. Each request may carry 2 such tokens. The
    # surplus beyond that must exceed 10% of the run's chunks, so a few requests with a
    # long stop string or swallowed markup cannot relabel the run.
    counted = [o for o in outputs if o.success and o.output_len_exact and o.text_chunks]
    surplus_tokens = sum(
        max(0, o.output_len - (len(o.text_chunks) + 1) - 2) for o in counted
    )
    num_chunks = sum(len(o.text_chunks) + 1 for o in counted)
    use_retokenized_itl = surplus_tokens > 0.1 * num_chunks

    for i in range(len(outputs)):
        if outputs[i].success:
            output_len = outputs[i].output_len
            output_lens.append(output_len)
            retokenized_output_len = retokenize_output_len(outputs[i], tokenizer)
            retokenized_output_lens.append(retokenized_output_len)
            if input_requests is not None:
                total_input += input_requests[i].prompt_len
                total_input_text += input_requests[i].text_prompt_len
                total_input_vision += input_requests[i].vision_prompt_len
            if output_len > 1:
                tpots.append((outputs[i].latency - outputs[i].ttft) / (output_len - 1))
            if use_retokenized_itl and len(outputs[i].itl) != len(
                outputs[i].text_chunks
            ):
                # Gaps that cannot be matched to their text stay as recorded.
                retokenized_itls += outputs[i].itl
            elif use_retokenized_itl:
                pending_itl = 0.0
                for k, itl in enumerate(outputs[i].itl):
                    chunk = outputs[i].text_chunks[k]
                    if isinstance(chunk, str):
                        num_tokens = len(
                            tokenizer.encode(chunk, add_special_tokens=False)
                        )
                    else:
                        num_tokens = sum(
                            len(tokenizer.encode(segment, add_special_tokens=False))
                            for segment in chunk
                            if segment
                        )
                    if num_tokens <= 0:
                        pending_itl += itl
                        continue
                    adjusted_itl = (itl + pending_itl) / num_tokens
                    pending_itl = 0.0
                    retokenized_itls.extend([adjusted_itl] * num_tokens)
            itls += outputs[i].itl
            ttfts.append(outputs[i].ttft)

            e2e_latencies.append(outputs[i].latency)

            completed += 1
        else:
            output_lens.append(0)
            retokenized_output_lens.append(0)

    if completed == 0:
        warnings.warn(
            "All requests failed. This is likely due to a misconfiguration "
            "on the benchmark arguments.",
            stacklevel=2,
        )

    max_output_tokens_per_s = 0.0
    max_concurrent_requests = 0

    successful_outputs = [output for output in outputs if output.success]
    if successful_outputs:
        min_start_time = min(output.start_time for output in successful_outputs)
        max_end_time = max(
            output.start_time + output.latency for output in successful_outputs
        )

        duration_seconds = int(np.ceil(max_end_time - min_start_time)) + 1
        tokens_per_second = np.zeros(duration_seconds)
        concurrent_requests_per_second = np.zeros(duration_seconds)

        for output, retokenized_output_len in zip(outputs, retokenized_output_lens):
            if not output.success:
                continue

            first_token_offset = (
                output.latency
                if output.ttft == 0.0 and not output.itl and output.latency > 0.0
                else output.ttft
            )
            token_times = [output.start_time + first_token_offset]
            current_time = token_times[0]
            for itl_value in output.itl:
                current_time += itl_value
                token_times.append(current_time)

            # A streaming chunk can bundle multiple tokens (e.g., under
            # speculative decoding), so estimate the per-second distribution by
            # weighting each chunk with the request's mean tokens per chunk,
            # matching steady_state.py. When the server did not report
            # completion_tokens, output.output_len is the requested max_tokens,
            # so fall back to the retokenized count to avoid overestimating
            # early-EOS replies.
            peak_output_len = (
                output.output_len
                if getattr(output, "output_len_reported", True)
                else retokenized_output_len
            )
            tokens_per_chunk = peak_output_len / len(token_times)

            for token_time in token_times:
                second_bucket = int(token_time - min_start_time)
                if 0 <= second_bucket < duration_seconds:
                    tokens_per_second[second_bucket] += tokens_per_chunk

            request_start_second = int(output.start_time - min_start_time)
            request_end_second = int(
                (output.start_time + output.latency) - min_start_time
            )

            for second in range(
                request_start_second, min(request_end_second + 1, duration_seconds)
            ):
                concurrent_requests_per_second[second] += 1

        if len(tokens_per_second) > 0:
            max_output_tokens_per_s = float(np.max(tokens_per_second))
            max_concurrent_requests = int(np.max(concurrent_requests_per_second))

        if plot_throughput:
            if TERM_PLOTLIB_AVAILABLE:
                import termplotlib as tpl

                fig = tpl.figure()
                fig.plot(
                    np.arange(len(tokens_per_second)),
                    tokens_per_second,
                    title="Output tokens per second",
                    xlabel="Time (s)",
                )
                fig.plot(
                    np.arange(len(concurrent_requests_per_second)),
                    concurrent_requests_per_second,
                    title="Concurrent requests per second",
                    xlabel="Time (s)",
                )
                fig.show()
            else:
                print("tip: install termplotlib and gnuplot to plot the metrics")

    chunk_itls = itls
    itls = retokenized_itls if use_retokenized_itl else itls
    # The native sglang backend already splits each chunk's gap over its tokens.
    split_by_request = any(o.success and o.multi_token_chunks for o in outputs)
    itl_convention = (
        "per-token" if use_retokenized_itl or split_by_request else "per-chunk"
    )
    if use_retokenized_itl and chunk_itls and itls:
        ratio = float(np.median(chunk_itls)) / max(float(np.median(itls)), 1e-12)
        if ratio > 1.1:
            print(
                f"warning: ITL is reported with the '{itl_convention}' convention. The "
                f"per-chunk convention would report a {ratio:.2f}x larger median, because "
                f"chunks carry multiple tokens here. Harnesses differ on this, so do not "
                f"compare these ITL numbers against a tool that uses the other convention."
            )
    metrics = BenchmarkMetrics(
        completed=completed,
        itl_convention=itl_convention,
        total_input=total_input,
        total_input_text=total_input_text,
        total_input_vision=total_input_vision,
        total_output=sum(output_lens),
        total_output_retokenized=sum(retokenized_output_lens),
        request_throughput=completed / dur_s,
        input_throughput=total_input / dur_s,
        output_throughput=sum(output_lens) / dur_s,
        output_throughput_retokenized=sum(retokenized_output_lens) / dur_s,
        total_throughput=(total_input + sum(output_lens)) / dur_s,
        total_throughput_retokenized=(total_input + sum(retokenized_output_lens))
        / dur_s,
        mean_ttft_ms=np.mean(ttfts or 0)
        * 1000,  # ttfts is empty if streaming is not supported by backend
        median_ttft_ms=np.median(ttfts or 0) * 1000,
        std_ttft_ms=np.std(ttfts or 0) * 1000,
        p90_ttft_ms=np.percentile(ttfts or 0, 90) * 1000,
        p95_ttft_ms=np.percentile(ttfts or 0, 95) * 1000,
        p99_ttft_ms=np.percentile(ttfts or 0, 99) * 1000,
        mean_tpot_ms=np.mean(tpots or 0) * 1000,
        median_tpot_ms=np.median(tpots or 0) * 1000,
        std_tpot_ms=np.std(tpots or 0) * 1000,
        p90_tpot_ms=np.percentile(tpots or 0, 90) * 1000,
        p95_tpot_ms=np.percentile(tpots or 0, 95) * 1000,
        p99_tpot_ms=np.percentile(tpots or 0, 99) * 1000,
        mean_itl_ms=np.mean(itls or 0) * 1000,
        median_itl_ms=np.median(itls or 0) * 1000,
        std_itl_ms=np.std(itls or 0) * 1000,
        p90_itl_ms=np.percentile(itls or 0, 90) * 1000,
        p95_itl_ms=np.percentile(itls or 0, 95) * 1000,
        p99_itl_ms=np.percentile(itls or 0, 99) * 1000,
        max_itl_ms=np.max(itls or 0) * 1000,
        mean_e2e_latency_ms=np.mean(e2e_latencies or 0) * 1000,
        median_e2e_latency_ms=np.median(e2e_latencies or 0) * 1000,
        std_e2e_latency_ms=np.std(e2e_latencies or 0) * 1000,
        p90_e2e_latency_ms=np.percentile(e2e_latencies or 0, 90) * 1000,
        p95_e2e_latency_ms=np.percentile(e2e_latencies or 0, 95) * 1000,
        p99_e2e_latency_ms=np.percentile(e2e_latencies or 0, 99) * 1000,
        concurrency=np.sum(e2e_latencies or 0) / dur_s,
        max_output_tokens_per_s=max_output_tokens_per_s,
        max_concurrent_requests=max_concurrent_requests,
    )

    return metrics, output_lens
