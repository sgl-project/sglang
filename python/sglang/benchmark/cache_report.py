"""Prefix-cache hits of a serving traffic benchmark run, for ``--cache-report``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from sglang.benchmark.result_table import print_percent, print_rows, print_section

if TYPE_CHECKING:
    from sglang.benchmark.traffic_requests import RequestFuncOutput


@dataclass(frozen=True)
class CacheReport:
    """Prefix-cache hits over the successful requests."""

    total_prompt_tokens: int
    total_cached_tokens: int
    # Whether any response split its cached tokens by tier; the tier totals are
    # meaningful only then.
    has_tier_details: bool
    device_cached_tokens: int
    host_cached_tokens: int
    storage_cached_tokens: int
    storage_backend: Optional[str]

    @property
    def hit_rate_pct(self) -> float:
        if self.total_prompt_tokens == 0:
            return 0.0
        return self.total_cached_tokens / self.total_prompt_tokens * 100

    def as_result(self) -> Dict[str, Any]:
        return {
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "cache_hit_rate_pct": round(self.hit_rate_pct, 2),
            "device_cached_tokens": (
                self.device_cached_tokens if self.has_tier_details else None
            ),
            "host_cached_tokens": (
                self.host_cached_tokens if self.has_tier_details else None
            ),
            "storage_cached_tokens": self.storage_cached_tokens or None,
            "storage_backend": self.storage_backend,
        }


def calculate_cache_report(outputs: List[RequestFuncOutput]) -> CacheReport:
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
    return CacheReport(
        total_prompt_tokens=total_prompt_tokens,
        total_cached_tokens=total_cached,
        has_tier_details=has_tier_details,
        device_cached_tokens=total_device,
        host_cached_tokens=total_host,
        storage_cached_tokens=total_storage,
        storage_backend=storage_backend,
    )


def print_cache_report(report: CacheReport) -> None:
    show_tiers = report.has_tier_details and report.total_cached_tokens > 0
    storage_label = (
        f"  Storage ({report.storage_backend}):"
        if report.storage_backend
        else "  Storage:"
    )
    tiers = [
        ("  Device:", report.device_cached_tokens),
        ("  Host:", report.host_cached_tokens),
    ]
    if report.storage_cached_tokens > 0:
        tiers.append((storage_label, report.storage_cached_tokens))

    rows = [
        ("Total prompt tokens:", report.total_prompt_tokens, ""),
        ("Total cached tokens:", report.total_cached_tokens, ""),
    ]
    if show_tiers:
        rows += [(label, tokens, "") for label, tokens in tiers]
    print_section("Cache Hit Details")
    print_rows(rows)
    print_percent("Cache hit rate:", report.hit_rate_pct)
    if show_tiers:
        for label, tokens in tiers:
            print_percent(label, tokens / report.total_cached_tokens * 100)
