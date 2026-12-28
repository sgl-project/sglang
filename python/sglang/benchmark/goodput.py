"""Goodput for the serving benchmark: the requests that met every given latency SLO."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec

from sglang.benchmark.result_table import print_rows, print_section

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from sglang.benchmark.traffic_requests import RequestFuncOutput

GOODPUT_SLO_METRICS = ("ttft", "tpot", "e2el")


class GoodputMetrics(msgspec.Struct, frozen=True):
    """Field names are the keys written to the benchmark result file."""

    goodput_slos_ms: dict[str, float]
    request_goodput: float  # good requests per second
    slo_attainment: float  # good requests / requests sent
    slo_attainment_by_metric: dict[str, float]


def _generated_output_len(
    output: RequestFuncOutput, tokenizer: PreTrainedTokenizerBase | None
) -> int | None:
    """Tokens actually generated, or None when that count cannot be determined.

    Without streaming usage, ``output_len`` keeps the requested ``max_tokens``
    cap, so estimate the count by retokenizing the generated text instead.
    """
    if getattr(output, "output_len_reported", True):
        return output.output_len
    if tokenizer is None:
        return None
    from sglang.benchmark.traffic_metrics import retokenize_output_len

    retokenized_len = retokenize_output_len(output, tokenizer)
    return retokenized_len if retokenized_len > 0 else None


def calculate_goodput(
    outputs: list[RequestFuncOutput],
    goodput_slos: dict[str, float],
    dur_s: float,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> GoodputMetrics:
    num_good = 0
    num_met = dict.fromkeys(goodput_slos, 0)
    for output in outputs:
        if not output.success:
            continue
        output_len = _generated_output_len(output, tokenizer)
        # A single-token response has no inter-token interval; its TPOT counts as 0.
        # An undetermined length leaves TPOT unknown, which meets no TPOT SLO.
        tpot: float | None = 0.0
        if output_len is None:
            tpot = None
        elif output_len > 1:
            tpot = (output.latency - output.ttft) / (output_len - 1)
        observed_ms = {
            "ttft": output.ttft * 1000,
            "tpot": None if tpot is None else tpot * 1000,
            "e2el": output.latency * 1000,
        }
        met = [
            name
            for name, slo in goodput_slos.items()
            if observed_ms[name] is not None and observed_ms[name] <= slo
        ]
        for name in met:
            num_met[name] += 1
        if len(met) == len(goodput_slos):
            num_good += 1
    return GoodputMetrics(
        goodput_slos_ms=goodput_slos,
        request_goodput=num_good / dur_s,
        slo_attainment=num_good / len(outputs),
        slo_attainment_by_metric={
            name: count / len(outputs) for name, count in num_met.items()
        },
    )


def print_goodput(goodput: GoodputMetrics) -> None:
    slos = " ".join(f"{name}:{slo:g}" for name, slo in goodput.goodput_slos_ms.items())
    print_section("Goodput")
    print_rows(
        [
            ("SLOs (ms):", slos, ""),
            ("Request goodput (req/s):", goodput.request_goodput, ".2f"),
            ("SLO attainment (%):", goodput.slo_attainment * 100, ".2f"),
        ]
        + [
            (f"{name.upper()} SLO attainment (%):", attainment * 100, ".2f")
            for name, attainment in goodput.slo_attainment_by_metric.items()
        ]
    )
