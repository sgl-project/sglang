"""gfx950 decode weight that stacks the --dcp-replicate-q-proj full-head q_b and the
DSA indexer's wq_b, so one GEMM on the shared q_lora serves both."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.aiter import use_aiter_gfx95

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

_use_aiter_gfx95 = use_aiter_gfx95()
# Largest row count ROCm/aiter#10063 tunes for this GEMM; bounds the tuned-size probe.
MAX_MERGED_TOKENS = 96


def prepare_merged_q_proj(*, model: torch.nn.Module) -> None:
    # Must run before any graph capture: captured graphs keep this storage.
    if not _use_aiter_gfx95:
        return
    # Imported here: the model files import this module.
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

    for module in model.modules():
        if isinstance(module, DeepseekV2AttentionMLA):
            merge_layer_q_proj(attn=module)


def _can_merge_q_b_wq_b(*, attn: DeepseekV2AttentionMLA) -> bool:
    from sglang.srt.lora.layers import BaseLayerWithLoRA

    indexer, qrep = attn.indexer, attn.q_b_proj_qrep_weight
    if (
        not attn.has_q_b_proj
        or qrep is None
        or indexer is None
        or indexer.rocm_nope_prologue is None
        or not indexer.fp4_index_k
        or isinstance(indexer.wq_b, BaseLayerWithLoRA)
        or isinstance(attn.q_b_proj, BaseLayerWithLoRA)
    ):
        return False
    wq_b = indexer.wq_b
    return (
        isinstance(wq_b.quant_method, UnquantizedLinearMethod)
        and wq_b.bias is None
        and qrep.dtype == wq_b.weight.dtype == torch.bfloat16
        and qrep.shape[1] == wq_b.weight.shape[1]
    )


def merge_layer_q_proj(*, attn: DeepseekV2AttentionMLA) -> None:
    # Every alias is rebound to the merged tensor, so no second copy stays resident.
    if not _can_merge_q_b_wq_b(attn=attn) or attn.indexer.use_gfx950_fused_indexer:
        return
    from sglang.srt.layers.quantization.unquant_hip import a16w16_is_tuned

    q_b_proj, wq_b, qrep = attn.q_b_proj, attn.indexer.wq_b, attn.q_b_proj_qrep_weight
    n_qb, k_dim = qrep.shape
    local_rows = q_b_proj.weight.shape[0]
    first_row = get_parallel().attn_dcp_rank * local_rows
    local = slice(first_row, first_row + local_rows)
    # _prepare_replicated_q_proj leaves the local weight as this view of qrep.
    if not q_b_proj.weight.is_set_to(qrep[local]):
        return
    n_total = n_qb + wq_b.weight.shape[0]
    if not any(
        a16w16_is_tuned(m, n_total, k_dim, False)
        for m in range(1, MAX_MERGED_TOKENS + 1)
    ):
        return
    merged = torch.cat([qrep, wq_b.weight.data], dim=0)
    attn.q_b_proj_qrep_weight = merged[:n_qb]
    q_b_proj.weight.data = merged[local]
    wq_b.weight.data = merged[n_qb:]
    attn._q_b_qrep_wq_b_merged = merged


def merged_q_proj_weight(
    *,
    attn: DeepseekV2AttentionMLA,
    q_lora: torch.Tensor,
    x: torch.Tensor,
    forward_batch: ForwardBatch,
) -> Optional[torch.Tensor]:
    merged = attn._q_b_qrep_wq_b_merged
    if (
        merged is None
        or not 0 < q_lora.shape[0] <= MAX_MERGED_TOKENS
        or q_lora.dtype != torch.bfloat16
        or torch.compiler.is_compiling()
        or not _can_merge_q_b_wq_b(attn=attn)
        or attn.indexer.__dict__.get("_mono_pre") is not None
        or not attn.indexer.takes_front_query(x=x, forward_batch=forward_batch)
    ):
        return None
    from sglang.srt.layers.quantization.unquant_hip import a16w16_is_tuned

    qrep, wq_b_weight = attn.q_b_proj_qrep_weight, attn.indexer.wq_b.weight
    if (
        not a16w16_is_tuned(q_lora.shape[0], *merged.shape, False)
        # A source rebound since the merge no longer matches these rows.
        or not qrep.is_set_to(merged[: qrep.shape[0]])
        or not wq_b_weight.is_set_to(merged[qrep.shape[0] :])
    ):
        return None
    return merged
