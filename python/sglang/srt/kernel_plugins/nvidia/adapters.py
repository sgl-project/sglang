# SPDX-License-Identifier: Apache-2.0
"""Model-specific adapters for the NVIDIA graph runners."""

from __future__ import annotations

import importlib
import logging
from types import MappingProxyType
from typing import (
    Any,
    Mapping,
    Optional,
)

from sglang.srt.kernel_plugins.megakernel.binding import (
    MegakernelBinding,
    megakernel_agree,
)
from sglang.srt.kernel_plugins.nvidia.eagle_binding import EagleBinding
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
)

logger = logging.getLogger(__name__)

# HF architecture -> the binding its megakernel gets; every other architecture gets
# MegakernelBinding.
_BINDINGS: dict[str, type] = {
    arch: EagleBinding
    for arch in (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForCausalLMMTP",
    )
}


def build_widths(
    max_rows: int, tokens: int, architectures: Any, *, is_draft: bool
) -> tuple[int, ...]:
    """Omit unreachable q6 widths without changing eager or graph dispatch.

    Preparation precedes KV sizing. For ordinary TP8, the resolved request
    limit bounds the eventual pool, and unaligned graph buckets are clamped
    to that pool. Keep every intervening width for eager execution and buckets
    added during sizing. Unknown bounds or other layouts retain full preparation.
    """
    widths = tuple(range(tokens, max_rows + 1, tokens))
    if is_draft or tuple(architectures or ()) != ("KimiK3ForConditionalGeneration",):
        return widths
    from sglang.srt.layers.dp_attention import get_cuda_graph_batch_size_alignment

    config, parallel, disagg = get_spec(), get_parallel(), get_disagg()
    graph = get_exec().graph.cuda_graph_config
    request_limit = get_schedule().max_running_requests
    if (
        tokens == 6
        and config.speculative_algorithm == "DSPARK"
        and not config.speculative_adaptive
        and type(request_limit) is int
        and request_limit > 0
        and parallel.tp_size == 8
        and parallel.pp_size
        == parallel.dp_size
        == parallel.attn_cp_size
        == parallel.dcp_size
        == 1
        and disagg.disaggregation_mode == "null"
        and not disagg.enable_pd_role_switch
        and graph is not None
        and graph.decode.backend == Backend.FULL
        and get_cuda_graph_batch_size_alignment() == 1
    ):
        widths = tuple(range(tokens, min(max_rows, request_limit * tokens) + 1, tokens))
    # Every target rank participates, including ranks retaining full preparation.
    megakernel_agree(widths, what="Kimi preparation widths")
    return widths


# Provider binding key -> the binding SGLang builds for that spec.
BINDING_KINDS: Mapping[str, type] = MappingProxyType(
    {"default": MegakernelBinding, "eagle_hybrid": EagleBinding}
)

# Tensor-entry kind (a spec's tensor_verify_binding_kind or a build's
# tensor_binding_kind) -> "module:class" of its host adapter, imported lazily.
# A tensor-verify adapter exposes aux_hidden_stream and aux_stream_supported.
TENSOR_ENTRY_KINDS: Mapping[int, str] = MappingProxyType(
    {
        31: "sglang.srt.kernel_plugins.nvidia.kimi_k31_verify_dsa_binding"
        ":K31SparseVerifyHostBinding",
        32: "sglang.srt.kernel_plugins.nvidia.kimi_k31_decode_binding"
        ":K31DecodeHostBinding",
    }
)


def supports_tensor_verify(tensor_entry: Any, *, spec_name: str) -> bool:
    stream = tensor_entry.aux_hidden_stream
    megakernel_agree(stream, what=f"DSPARK aux hidden stream for {spec_name}")
    if not tensor_entry.aux_stream_supported:
        logger.info(
            "NVIDIA megakernel: %s does not support the %r aux stream; "
            "keeping standard forward and CUDA graphs",
            spec_name,
            stream,
        )
    return tensor_entry.aux_stream_supported


def tensor_entry(kind: int, binding: MegakernelBinding) -> Any:
    if kind not in TENSOR_ENTRY_KINDS:
        raise ValueError(f"unknown megakernel tensor binding {kind}")
    module, name = TENSOR_ENTRY_KINDS[kind].split(":")
    return getattr(importlib.import_module(module), name)(binding)


def binding_class(architectures: Optional[list[str]], kind: str = "") -> type:
    """Return the binding the spec names, else that of the first known architecture."""
    if kind:
        return BINDING_KINDS[kind]
    for arch in architectures or ():
        if arch in _BINDINGS:
            return _BINDINGS[arch]
    return MegakernelBinding
