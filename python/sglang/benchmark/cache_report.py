"""Prefix-cache hits of a serving traffic benchmark run, for ``--cache-report``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List

from sglang.benchmark.result_table import print_percent, print_rows, print_section

if TYPE_CHECKING:
    from sglang.benchmark.traffic_requests import RequestFuncOutput


def _pct(part: int, whole: int) -> float:
    return part / whole * 100 if whole > 0 else 0.0


def calculate_cache_report(outputs: List[RequestFuncOutput]) -> Dict[str, Any]:
    """Prefix-cache hits over the successful requests, as the result's ``cache_report``.

    The device and host totals are None when no response split its cached tokens by tier.
    """
    total_prompt_tokens = total_cached = 0
    total_device = total_host = total_storage = 0
    storage_backend = None
    has_tier_details = False
    for output in outputs:
        if not output.success:
            continue
        total_prompt_tokens += output.prompt_len
        total_cached += output.cached_tokens
        details = output.cached_tokens_details
        if details:
            has_tier_details = True
            total_device += details.get("device") or 0
            total_host += details.get("host") or 0
            storage = details.get("storage") or 0
            if storage:
                total_storage += storage
                storage_backend = details.get("storage_backend")
    return {
        "total_prompt_tokens": total_prompt_tokens,
        "total_cached_tokens": total_cached,
        "cache_hit_rate_pct": round(_pct(total_cached, total_prompt_tokens), 2),
        "device_cached_tokens": total_device if has_tier_details else None,
        "host_cached_tokens": total_host if has_tier_details else None,
        "storage_cached_tokens": total_storage or None,
        "storage_backend": storage_backend,
    }


def print_cache_report(report: Dict[str, Any]) -> None:
    prompt_tokens = report["total_prompt_tokens"]
    cached_tokens = report["total_cached_tokens"]
    storage_tokens = report["storage_cached_tokens"]
    storage_backend = report["storage_backend"]
    show_tiers = report["device_cached_tokens"] is not None and cached_tokens > 0
    tiers = [
        ("  Device:", report["device_cached_tokens"]),
        ("  Host:", report["host_cached_tokens"]),
    ]
    if storage_tokens:
        storage_label = (
            f"  Storage ({storage_backend}):" if storage_backend else "  Storage:"
        )
        tiers.append((storage_label, storage_tokens))

    rows = [
        ("Total prompt tokens:", prompt_tokens, ""),
        ("Total cached tokens:", cached_tokens, ""),
    ]
    if show_tiers:
        rows += [(label, tokens, "") for label, tokens in tiers]
    print_section("Cache Hit Details")
    print_rows(rows)
    # From the token totals: the JSON's rate is rounded to 2 decimals.
    print_percent("Cache hit rate:", _pct(cached_tokens, prompt_tokens))
    if show_tiers:
        for label, tokens in tiers:
            print_percent(label, _pct(tokens, cached_tokens))
