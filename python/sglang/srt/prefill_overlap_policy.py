# SPDX-License-Identifier: Apache-2.0
"""Resolve the requested TP prefill overlap plan before graph capture."""

from typing import NamedTuple

from sglang.srt.prefill_overlap_plans import QWEN35, candidate_modes


class PrefillOverlapRequest(NamedTuple):
    source: str = "off"
    mode: str = "off"
    ar1: str = "off"
    ar2: str = "off"
    allow_tp4: bool = False
    ar1_rows: int | None = None
    ar2_rows: int | None = None


def resolve_prefill_overlap_request(
    architecture, graph, tp_size, *, plan_mode=None, source="calibrated"
):
    """Select a requested plan. The Graph planner still checks eligibility."""
    if not getattr(graph, "enable_tp_chunk_overlap_prefill", False):
        return PrefillOverlapRequest()
    modes = candidate_modes(architecture, tp_size)
    if not modes:
        return PrefillOverlapRequest("unsupported")
    if plan_mode == "off":
        return PrefillOverlapRequest(source)
    if plan_mode not in modes:
        plan_mode, source = modes[-1], "default"
    if architecture == QWEN35:
        ar1_rows = {"ar1-2048": 2048, "ar1-4096": 4096}.get(plan_mode)
        return PrefillOverlapRequest(
            source,
            ar1="parallel",
            ar2="parallel",
            allow_tp4=tp_size == 4,
            ar1_rows=ar1_rows,
            ar2_rows=2048 if plan_mode == "ar2-2048" else None,
        )
    return PrefillOverlapRequest(source, mode=plan_mode)


def prefill_overlap_graph_config():
    """An embedded constructor may run before a server config is published."""
    from sglang.srt.runtime_context import get_exec

    try:
        return get_exec().graph
    except ValueError:
        return None


def model_prefill_overlap_request(architecture):
    from sglang.srt.runtime_context import get_parallel

    graph = prefill_overlap_graph_config()
    enabled = getattr(graph, "enable_tp_chunk_overlap_prefill", False)
    tp_size = get_parallel().tp_size if enabled else None
    return resolve_prefill_overlap_request(architecture, graph, tp_size)


def supports_qwen35_geometry(config):
    return (
        config.model_type == "qwen3_5_moe_text"
        and config.hidden_size == 2048
        and config.num_hidden_layers == 40
    )
