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


def calculate_goodput(
    outputs: list[RequestFuncOutput],
    goodput_slos: dict[str, float],
    dur_s: float,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> GoodputMetrics:
    num_good = 0
    num_met = dict.fromkeys(goodput_slos, 0)
    retokenize_output_len = None
    for output in outputs:
        if not output.success:
            continue
        if getattr(output, "output_len_reported", True):
            output_len: int | None = output.output_len
        elif tokenizer is not None:
            if retokenize_output_len is None:
                from sglang.benchmark.traffic_metrics import (
                    retokenize_output_len as _retokenize_output_len,
                )

                retokenize_output_len = _retokenize_output_len
            output_len = retokenize_output_len(output, tokenizer)
        else:
            output_len = None

        observed_ms: dict[str, float | None] = {
            "ttft": output.ttft * 1000,
            "e2el": output.latency * 1000,
        }
        if output_len is None or output_len <= 0:
            observed_ms["tpot"] = None
        elif output_len == 1:
            # A single-token response has no inter-token interval; its TPOT counts as 0.
            observed_ms["tpot"] = 0.0
        else:
            observed_ms["tpot"] = (
                (output.latency - output.ttft) / (output_len - 1)
            ) * 1000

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
