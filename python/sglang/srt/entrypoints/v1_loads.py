# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""
/v1/loads API endpoint for comprehensive load metrics.

This module provides the /v1/loads endpoint which returns detailed scheduler
metrics for load balancing, monitoring, and capacity planning.
"""

import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from sglang.srt.runtime_context import (
    get_parallel,
)
from sglang.srt.utils import get_device_name
from sglang.version import __version__

router = APIRouter()


@lru_cache(maxsize=1)
def _accelerator_name() -> Optional[str]:
    """Accelerator marketing name (e.g. "NVIDIA GB300"), None if unavailable."""
    return get_device_name()


@lru_cache(maxsize=1)
def _process_start_time() -> float:
    """This server process's start, in Unix seconds (psutil's ``create_time``).

    It changes whenever the engine restarts, so a router can tell whether the
    engine that served a session before still holds its device cache.
    """
    try:
        import psutil

        return psutil.Process().create_time()
    except Exception:
        return time.time()


def _num_accelerators_per_dp_rank() -> int:
    """Accelerators behind one DP rank.

    Not cached: the arguments were the cache key, so an ``lru_cache`` here
    would freeze the first answer past a post-publish override.
    """
    parallel = get_parallel()
    num_accelerators = parallel.tp_size * parallel.pp_size
    if parallel.attn_dp_enabled:
        num_accelerators //= parallel.num_dp_ranks
    return num_accelerators


def _get_tokenizer_manager():
    """Dependency to get tokenizer_manager from global state."""
    from sglang.srt.entrypoints.http_server import get_global_state

    return get_global_state().tokenizer_manager


def _format_loads_prometheus(load_results, include=None) -> Response:
    """Format load metrics in Prometheus text exposition format."""
    section_prefixes = {"speculative": "spec", "disaggregation": "disagg"}
    metric_samples = {}

    for load in load_results:
        load_dict = load.to_dict(include)
        dp_rank = load_dict.pop("dp_rank")

        for key, value in load_dict.items():
            if isinstance(value, dict):
                prefix = section_prefixes.get(key, key)
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, (int, float)):
                        metric_samples.setdefault(
                            f"sglang_{prefix}_{sub_key}", []
                        ).append((dp_rank, sub_value))
            elif isinstance(value, (int, float)):
                metric_samples.setdefault(f"sglang_{key}", []).append((dp_rank, value))

    lines = []
    for metric_name, samples in metric_samples.items():
        lines.append(f"# TYPE {metric_name} gauge")
        for dp_rank, value in samples:
            lines.append(f'{metric_name}{{dp_rank="{dp_rank}"}} {value}')

    return Response(
        content="\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get("/v1/loads")
async def get_loads(
    dp_rank: Optional[int] = None,
    include: Optional[str] = None,
    format: Optional[str] = None,
    tokenizer_manager=Depends(_get_tokenizer_manager),
):
    """
    Get comprehensive load metrics for all DP ranks.

    Query Parameters:
        dp_rank: Filter to specific DP rank (optional)
        include: Comma-separated sections to include (optional)
                 Options: core, memory, spec, lora, disagg, queues, all
                 Default: all
        format: Response format - 'json' (default) or 'prometheus'

    Returns:
        JSON response with timestamp, version, accelerator metadata, the
        process start time (Unix seconds), and per-DP-rank loads
    """
    include_list = [s.strip() for s in include.split(",")] if include else None
    include_set = set(include_list) if include_list else None

    # Reject an unknown section at the query boundary rather than inside
    # ``LoadSnapshot.to_dict``: the check there does not run at all when no
    # snapshot is read (an out-of-range ``dp_rank``, or a shared-memory segment
    # that is not attached yet), so the same bad query would answer 200. The
    # Rust frontend validates ``include`` up front
    # (``rust/sglang-server/src/api_server/http/loads.rs``), and this matches it.
    #
    # ``all`` keeps its opt-out. It means "every section", so the Rust
    # ``parse_include`` ignores the other names once it sees it; matching that
    # is what keeps the two frontends answering the same thing.
    if include_set is not None and "all" not in include_set:
        # Imported here so this entrypoint module stays importable where
        # ``load_snapshot`` (and the ``fcntl`` it needs) is not.
        from sglang.srt.managers.load_snapshot import LoadSnapshot

        invalid = include_set - LoadSnapshot.VALID_SECTIONS
        if invalid:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid include sections: {invalid}. "
                f"Valid options: {sorted(LoadSnapshot.VALID_SECTIONS)}",
            )

    start = time.perf_counter()
    try:
        load_results = await tokenizer_manager.get_loads(
            include=include_list,
            dp_rank=dp_rank,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        mc = getattr(tokenizer_manager, "metrics_collector", None)
        if mc is not None:
            mc.get_loads_duration_seconds.labels(**mc.labels).observe(
                time.perf_counter() - start
            )

    if format == "prometheus":
        return _format_loads_prometheus(load_results, include_set)

    loads = [load.to_dict(include_set) for load in load_results]

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": __version__,
        "accelerator": _accelerator_name(),
        "num_accelerators": _num_accelerators_per_dp_rank(),
        "process_start_time": _process_start_time(),
        "loads": loads,
    }
