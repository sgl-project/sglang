"""Adapter for the optional Ascend FusedLightningIndexerManage native extension.

sgl-kernel-npu provides the 17-tensor in-place operator for causal TopK
selection and resident-cache management.
"""

from __future__ import annotations

import torch


def load_fused_lim_operator():
    """Resolve the operator from the installed sgl-kernel-npu wheel."""
    try:
        from sgl_kernel_npu.operators.indexer import (
            fused_lightning_indexer_manage as operator,
        )

        # Resolve eagerly before graph capture, including the native registration.
        schema = torch.ops.npu.fused_lightning_indexer_manage.default._schema
    except (ImportError, AttributeError) as error:
        raise RuntimeError(
            "LIM requires an sgl-kernel-npu A2/A3 build containing "
            "npu::fused_lightning_indexer_manage. Build/install the matching "
            "kernel wheel; no external LIM library or custom vendor is loaded."
        ) from error
    # An older wheel accepts 17 tensors but defaults to stable-prefix selection.
    if len(schema.arguments) != 17:
        raise RuntimeError(
            "LIM requires the 17-tensor causal TopK schema. Install the matching kernel wheel."
        )
    return operator


def load_fp8_lim_operator():
    """Resolve the fully visible FP8 LIM operator before graph capture."""
    try:
        from sgl_kernel_npu.operators.indexer.fused_quant_lightning_indexer_manage_full_visible import (
            fused_quant_lightning_indexer_manage_full_visible as operator,
        )

        torch.ops.npu.fused_quant_lightning_indexer_manage_full_visible.default
    except (ImportError, AttributeError) as error:
        raise RuntimeError(
            "FP8 KV offload on arch35 requires the paired fully visible LIM wheel."
        ) from error
    return operator


def fused_lightning_indexer_manage(
    *,
    weights: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    block_table: torch.Tensor,
    query_ends: torch.Tensor,
    seq_lens: torch.Tensor,
    cache_sizes: torch.Tensor,
    request_state: torch.Tensor,
    request_slots: torch.Tensor,
    slot_pool: torch.Tensor,
    source_ids: torch.Tensor,
    device_slots: torch.Tensor,
    topk_misses: torch.Tensor,
    miss_sources: torch.Tensor,
    miss_slots: torch.Tensor,
    miss_counts: torch.Tensor,
    operator=None,
) -> None:
    """Launch BF16/FP16, page-128, TopK-2048 native LIM.

    ``source_ids`` and ``device_slots`` are preallocated ``[T, 2048]`` tables.
    Each query selects from its causal range within the full key sequence.
    """
    if operator is None:
        operator = load_fused_lim_operator()
    operator(
        weights,
        query,
        key,
        block_table,
        query_ends,
        seq_lens,
        seq_lens,  # Offloaded requests use the same key length.
        cache_sizes,
        request_state,
        request_slots,
        slot_pool,
        source_ids,
        device_slots,
        topk_misses,
        miss_sources,
        miss_slots,
        miss_counts,
    )
