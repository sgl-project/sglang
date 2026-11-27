from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.compilation.compilation_config import register_split_op
from sglang.srt.layers.cp.interleave import is_interleave_extend
from sglang.srt.layers.cp.utils import cp_live_store_rows
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.utils import is_cuda, is_gfx1250_supported, is_hip, is_mlu
from sglang.srt.utils.custom_op import register_custom_op

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_mlu = is_mlu()
_is_gfx1250_supported = is_gfx1250_supported()

GRAPH_WEIGHTS_PROJ_LORA_ERROR = (
    "DSA indexer weights_proj LoRA is incompatible with "
    "piecewise/breakable CUDA graph; remove the explicit "
    "prefill cuda-graph backend override or drop "
    "indexer.weights_proj from the LoRA target modules."
)


def _is_in_piecewise_or_breakable_cuda_graph() -> bool:
    return is_in_tc_piecewise_cuda_graph() or is_in_breakable_cuda_graph()


@register_custom_op(mutates_args=["topk_result"])
@register_split_op()
def pcg_dsa_indexer_prefill_split(
    layer_id: int,
    x: torch.Tensor,
    q_lora: torch.Tensor,
    positions: torch.Tensor,
    topk_result: torch.Tensor,
    x_s: Optional[torch.Tensor] = None,
    x_bf16: Optional[torch.Tensor] = None,
) -> None:
    # In-graph prefill indexer (also interleave CP under BCG): runs the indexer
    # (q/k proj, head gate, k-cache store, topk) as one eager split op. PCG calls
    # this as a split op; BCG uses the explicit eager wrapper below.
    #
    # Output contract (differs from the eager `forward` path): a split op returns
    # None, so results are delivered only by mutating `topk_result` in place. The
    # call site pre-allocates it at a static, padded shape and a downstream
    # captured graph reads it at a fixed address; eager code instead allocates
    # and returns a fresh, naturally-sized tensor each call.
    #
    # A quantized activation tuple (x, x_s[, x_bf16]) cannot cross the custom-op
    # schema, so the call site passes its parts separately.
    assert _is_cuda or _is_hip or _is_mlu, (
        "Internal error: DSA graph dispatch is only supported on CUDA, ROCm, and MLU"
    )
    forward_context = get_tc_piecewise_forward_context()
    forward_batch = forward_context.forward_batch
    indexer = forward_context.dsa_indexers[layer_id]
    # Empty buffer encodes return_indices=False for graph dispatch.
    return_indices = topk_result.numel() != 0

    if _is_mlu and (forward_batch.forward_mode.is_idle() or x.numel() == 0):
        topk_result.fill_(-1)
        return
    metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)

    if _is_mlu:
        num_tokens = metadata.attn_metadata.query_len_sum
        x = x[:num_tokens]
        q_lora = q_lora[:num_tokens]
        positions = positions[:num_tokens].to(dtype=torch.int32).contiguous()
        skip_logits = indexer._should_skip_logits_computation(forward_batch)
        if not return_indices or skip_logits:
            key = indexer._get_k_bf16(x=x, positions=positions)
        else:
            query, key, _ = indexer._get_q_k_bf16(
                q_lora=q_lora,
                x=x,
                positions=positions,
                enable_dual_stream=False,
                forward_batch=forward_batch,
            )
        indexer._store_index_k_cache(
            forward_batch=forward_batch,
            layer_id=layer_id,
            key=key,
            out_cache_loc=forward_batch.out_cache_loc[:num_tokens]
            .to(dtype=torch.int32)
            .contiguous(),
        )
        if not return_indices:
            return
        if skip_logits:
            dummy_logits = torch.zeros(
                (num_tokens, indexer.index_topk), dtype=torch.float32, device=x.device
            )
            topk_result[:num_tokens].copy_(
                metadata.topk_transform(logits=dummy_logits, topk=indexer.index_topk)
            )
        else:
            weights = indexer._project_and_scale_head_gates(x) * indexer.softmax_scale
            indexer._get_topk_ragged(
                forward_batch=forward_batch,
                layer_id=layer_id,
                q_fp8=query,
                weights=weights.contiguous().unsqueeze(-1),
                metadata=metadata,
                topk_result=topk_result,
            )
        topk_result[num_tokens:].fill_(-1)
        return

    if _is_hip and not _is_gfx1250_supported:
        from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant
    else:
        from sglang.kernels.ops.quantization.act_quant_triton import act_quant
    if x_s is not None:
        x = (x, x_s) if x_bf16 is None else (x, x_s, x_bf16)

    extend_num_tokens = forward_batch.extend_num_tokens
    in_cp = forward_batch.attn_cp_metadata is not None
    k_only = not return_indices or (
        indexer._should_skip_logits_computation(forward_batch)
        and not indexer.dsa_enable_prefill_cp
    )
    # The K-only path stores the local K without the CP all-gather, so a
    # top-k-reuse layer under CP takes the gathered store below instead.
    if k_only and not in_cp:
        indexer._forward_cuda_k_only(
            x,
            positions,
            forward_batch,
            layer_id,
            act_quant,
            metadata=metadata,
            return_indices=return_indices,
            num_tokens=extend_num_tokens,
            topk_result=topk_result,
        )
        return

    # Same fused Q/K writer as the eager ROCm path, sliced to the unpadded count.
    if indexer._aiter_fused_fp8_active(forward_batch):
        q_fp8, weights = indexer._aiter_fused_fp8_prepare_and_store(
            x,
            q_lora,
            positions,
            forward_batch,
            layer_id,
            num_tokens=extend_num_tokens,
        )
        indexer._get_topk_ragged(
            forward_batch,
            layer_id,
            q_fp8,
            weights,
            metadata,
            topk_result,
            x=x,
        )
        return

    # Fused path stores K and computes q_fp8 + head gate in the
    # fused kernels, sliced to the unpadded count. Single stream: the split op is
    # captured, so the dual-stream overlap is disabled.
    if indexer.use_dsa_indexer_fusion and not in_cp:
        q_fp8, weights = indexer._fused_q_prepare_and_store(
            x,
            q_lora,
            positions,
            forward_batch,
            layer_id,
            act_quant,
            num_tokens=extend_num_tokens,
            enable_dual_stream=False,
        )
        indexer._get_topk_ragged(
            forward_batch,
            layer_id,
            q_fp8,
            weights,
            metadata,
            topk_result,
            x=x,
        )
        return

    query, key, weights_raw = indexer._get_q_k_bf16(
        q_lora,
        x,
        positions,
        enable_dual_stream=False,
        forward_batch=forward_batch,
    )
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

    if indexer.fp4_index_k:
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip

        q_fp8, weights = dsa_indexer_hip.fp4_prefill_q(indexer, query, x)
    elif (
        _is_cuda
        and indexer.bf16_head_gate
        and indexer.skip_rope
        and indexer.head_dim == indexer.block_size == 128
        # The fused kernel writes the FP8 query; an FP4 indexer quantizes its own.
        and type(indexer)._quantize_query is Indexer._quantize_query
    ):
        # Kimi's no-RoPE indexer: one kernel for the Q quantization and the
        # BF16 head-gate scaling.
        from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate

        gate = indexer._project_head_gates(x)
        q_fp8, weights = indexer_q_quant_head_gate(
            query, gate, indexer.softmax_scale, indexer.scale_fmt
        )
    else:
        q_fp8, q_scale = indexer._quantize_query(query, act_quant)
        # Reuse the compiled head-gate util shared with the eager path.
        weights = (  # same head-gate choice as the eager CP branch
            indexer._scale_head_gates(weights_raw, q_scale)
            if indexer.use_dsa_indexer_fusion
            else indexer._get_logits_head_gate(x, q_scale)
        )
    # Store K cache + ragged top-k, sliced to the unpadded count and writing into
    # the static padded topk_result buffer (the graph contract). Mirrors the eager
    # path's store + _get_topk_ragged.
    # Under CP the key comes back gathered in global order, so it is sliced
    # like the non-CP path. BCG replay hands over the bucket-sized static
    # out_cache_loc and a gathered key whose padding sits at the tail; only
    # the live rows are stored.
    n_store = extend_num_tokens
    if in_cp:
        n_store = cp_live_store_rows(forward_batch, key.shape[0], "indexer K")
    indexer._store_index_k_cache(
        forward_batch=forward_batch,
        layer_id=layer_id,
        key=key[:n_store],
        act_quant=act_quant,
        out_cache_loc=forward_batch.out_cache_loc[:n_store],
    )
    if not return_indices:
        return
    indexer._get_topk_ragged(
        forward_batch,
        layer_id,
        q_fp8 if in_cp else q_fp8[:extend_num_tokens],
        weights,
        metadata,
        topk_result,
        x=x,
    )
    if is_interleave_extend(forward_batch):
        # Interleave BCG replays a bucket-sized local shard: the top-k rows
        # past this rank's logical tokens stay -1.
        from sglang.srt.layers.cp.bcg.interleave_bcg import cp_interleave_indexer_rows

        _, logical_tokens = cp_interleave_indexer_rows(forward_batch)
        topk_result[logical_tokens:].fill_(-1)


def _dsa_indexer_prefill_on_capture(
    layer_id, x, q_lora, positions, topk_result, **kwargs
):
    topk_result.fill_(-1)


bcg_dsa_indexer_prefill_split = eager_on_graph(
    True, on_capture=_dsa_indexer_prefill_on_capture
)(pcg_dsa_indexer_prefill_split)
