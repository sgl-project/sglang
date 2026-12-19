"""Serving cost per million tokens, from the hourly price of the deployment under test."""

from __future__ import annotations

from typing import Optional

import msgspec

from sglang.benchmark.goodput import GoodputMetrics
from sglang.benchmark.result_table import print_rows, print_section


class CostMetrics(msgspec.Struct, frozen=True):
    """Field names are the keys written to the benchmark result file.

    A cost is None when its throughput is 0, since no token was served.
    """

    cost_per_hour: float  # price of the whole deployment, e.g. $/GPU-hour x GPUs
    cost_per_1m_output_tokens: Optional[float]
    cost_per_1m_total_tokens: Optional[float]  # input + output tokens
    # Only output tokens of the requests that met every --goodput SLO, so the
    # cost of late tokens is charged to the tokens that were on time.
    cost_per_1m_good_output_tokens: Optional[float]


def _cost_per_1m(cost_per_hour: float, tokens_per_s: float) -> Optional[float]:
    if tokens_per_s <= 0:
        return None
    return cost_per_hour / (tokens_per_s * 3600) * 1e6


def calculate_cost(
    cost_per_hour: float,
    output_throughput: float,
    total_throughput: float,
    goodput: Optional[GoodputMetrics] = None,
) -> CostMetrics:
    return CostMetrics(
        cost_per_hour=cost_per_hour,
        cost_per_1m_output_tokens=_cost_per_1m(cost_per_hour, output_throughput),
        cost_per_1m_total_tokens=_cost_per_1m(cost_per_hour, total_throughput),
        cost_per_1m_good_output_tokens=(
            _cost_per_1m(cost_per_hour, goodput.output_token_goodput)
            if goodput is not None
            else None
        ),
    )


def _fmt(cost: Optional[float]) -> str:
    return "n/a" if cost is None else f"{cost:.4f}"


def print_cost(cost: CostMetrics, with_goodput: bool = False) -> None:
    print_section("Cost")
    rows = [
        ("Deployment cost ($/hour):", cost.cost_per_hour, ".2f"),
        ("Cost per 1M output tokens ($):", _fmt(cost.cost_per_1m_output_tokens), ""),
        ("Cost per 1M total tokens ($):", _fmt(cost.cost_per_1m_total_tokens), ""),
    ]
    if with_goodput:
        rows.append(
            (
                "Cost per 1M good output tokens ($):",
                _fmt(cost.cost_per_1m_good_output_tokens),
                "",
            )
        )
    print_rows(rows)
