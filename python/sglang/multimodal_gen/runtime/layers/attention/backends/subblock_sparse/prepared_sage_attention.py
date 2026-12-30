# SPDX-License-Identifier: Apache-2.0
"""SM120 SubBlock/CAKE consumer of prepared Sage2 QKV operands.

FlashInfer's prepared Sage2 exchange supplies INT8 Q/K, FP8 V and scales.
Routing uses reconstructed quantized operands, so its selected blocks can
change relative to routing the original BF16 Q/K. This is an explicit
approximate path, including when layout/pooling fusion is disabled.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, NamedTuple

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
    SubBlockRouter,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.metadata import (
    _cached_block_sizes,
    _cached_dense_indices,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    SubBlockSparseSchedule,
    _load_sm120_sage_ops,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from flashinfer.comm.ulysses import UlyssesQKV

logger = init_logger(__name__)
BLOCK = 64


def load_bsa_attn_sm120_blk64_sage_fwd():
    return _load_sm120_sage_ops()[1]


def _dequantize_for_routing(
    q_int8: torch.Tensor, k_int8: torch.Tensor, k_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference quantized-operand estimator for the fused pooling path.

    Apply K's per-64-token scale after rounding both factors to BF16. Q scales
    and the centered K channel mean are omitted. This approximation can change
    SubBlock's pooled scores and top-k relative to original BF16 routing.
    """
    q_bf16 = q_int8.to(torch.bfloat16)
    seq_len = k_int8.shape[2]
    tiles = -(-seq_len // BLOCK)
    per_token = (
        k_scale[:, :, :tiles]
        .to(torch.bfloat16)
        .repeat_interleave(BLOCK, dim=-1)[:, :, :seq_len]
    )
    k_bf16 = k_int8.to(torch.bfloat16) * per_token.unsqueeze(-1)
    return (q_bf16, k_bf16)


class _CakeOperands(NamedTuple):
    q_bhsd: torch.Tensor
    k_bhsd: torch.Tensor
    v_bhds: torch.Tensor
    qs: torch.Tensor
    ks: torch.Tensor


class _BlockSelection(NamedTuple):
    index: torch.Tensor
    topk: int
    block_counts: torch.Tensor | None = None


def _pack_unfused(operands: UlyssesQKV) -> _CakeOperands:
    q_int8, k_int8, v_fp8 = operands.q, operands.k, operands.v
    q_scale, k_scale = operands.q_scale, operands.k_scale
    used_sequence = operands.used_sequence
    q_bhsd = q_int8[:, :used_sequence].transpose(1, 2).contiguous()
    k_bhsd = k_int8[:, :used_sequence].transpose(1, 2).contiguous()
    v_slots = (used_sequence + BLOCK - 1) // BLOCK * BLOCK
    v_bhds = v_fp8[..., :v_slots].transpose(1, 2).contiguous()
    qs = q_scale[:, :, : (used_sequence + 127) // 128 * 4].contiguous()
    ks = k_scale[:, :, : (used_sequence + BLOCK - 1) // BLOCK].contiguous()
    return _CakeOperands(q_bhsd, k_bhsd, v_bhds, qs, ks)


def _pack_fused(operands: UlyssesQKV) -> _CakeOperands:
    from .cake_prepost_kernels import pack_cake_operands

    q_int8, k_int8, v_fp8 = operands.q, operands.k, operands.v
    q_scale, k_scale = operands.q_scale, operands.k_scale
    used_sequence = operands.used_sequence
    q_bhsd, k_bhsd, v_bhds, qs, ks = pack_cake_operands(
        q_int8, k_int8, v_fp8, q_scale, k_scale, used_sequence
    )
    return _CakeOperands(q_bhsd, k_bhsd, v_bhds, qs, ks)


def _route_dense(q_bhsd: torch.Tensor) -> _BlockSelection:
    batch, heads, used_sequence, _ = q_bhsd.shape
    num_blocks = (used_sequence + BLOCK - 1) // BLOCK
    dense = _cached_dense_indices(batch, heads, num_blocks, q_bhsd.device)
    return _BlockSelection(dense, num_blocks)


def _attention_forward(
    operands: UlyssesQKV,
    packed: _CakeOperands,
    selection: _BlockSelection,
    *,
    softmax_scale: float,
    contiguous_block_indices: bool,
) -> torch.Tensor:
    q_bhsd, k_bhsd, v_bhds, qs, ks = packed
    index, topk, block_counts = selection
    used_sequence = operands.used_sequence
    v_scale = operands.v_scale
    return load_bsa_attn_sm120_blk64_sage_fwd()(
        q_bhsd,
        k_bhsd,
        v_bhds,
        qs,
        ks,
        v_scale,
        index,
        topk,
        block_sizes=_cached_block_sizes(used_sequence, q_bhsd.device),
        q2k_block_nums=block_counts,
        softmax_scale=softmax_scale,
        out=torch.empty_like(q_bhsd, dtype=torch.bfloat16),
        uniform_block_count=block_counts is None,
        contiguous_block_indices=contiguous_block_indices,
        backend="cake",
    )


def _output_unfused(
    attn: torch.Tensor, out: torch.Tensor, operands: UlyssesQKV
) -> None:
    used_sequence = operands.used_sequence
    global_sequence = operands.logical_sequence
    output_dtype = operands.input_dtype
    if used_sequence != global_sequence:
        out.zero_()
    out[:, :used_sequence] = attn.transpose(1, 2).to(output_dtype)


def _output_fused(attn: torch.Tensor, out: torch.Tensor, operands: UlyssesQKV) -> None:
    from .cake_prepost_kernels import write_cake_output

    used_sequence = operands.used_sequence
    global_sequence = operands.logical_sequence
    write_cake_output(attn, out, used_sequence, global_sequence)


class PreparedSubBlockSageAttention:
    """Compose layout packing, routing, CAKE forward and output writeback.

    Dense routing selects every key block without invoking the sparse router.
    Sparse routing and output writeback each have fused/unfused implementations.
    """

    def __init__(
        self,
        schedule: SubBlockSparseSchedule,
        query_block_mask=None,
        *,
        softmax_scale: float,
        dense: bool,
    ):
        self.schedule = schedule
        self._softmax_scale = softmax_scale
        self.query_block_mask = query_block_mask
        self._dense = dense
        self.router = SubBlockRouter(n_k=schedule.n_k, n_q=schedule.n_q)
        self._fused_prepost = (
            os.environ.get("SGLANG_DIFFUSION_H3_SAGE_FUSED_PREPOST", "1") != "0"
        )

    def _route_fused(self, operands: UlyssesQKV) -> _BlockSelection:
        from .cake_prepost_kernels import mixed_row_indices, route_prequantized

        softmax_scale = self._softmax_scale
        q_int8, k_int8, k_scale = operands.q, operands.k, operands.k_scale
        used_sequence = operands.used_sequence
        index, topk = route_prequantized(
            q_int8,
            k_int8,
            k_scale,
            used_sequence,
            self.schedule.n_q,
            self.schedule.n_k,
            self.schedule.sparsity,
            softmax_scale,
        )
        heads = q_int8.shape[2]
        num_blocks = (used_sequence + BLOCK - 1) // BLOCK
        logger.info_once(
            f"Prepared Sage SubBlock active (fused sparse): S={used_sequence} heads={heads} "
            f"keeping {topk}/{num_blocks} key blocks per sparse query block"
        )
        block_counts = None
        if self.query_block_mask is not None:
            index, block_counts = mixed_row_indices(
                index, self.query_block_mask, num_blocks
            )
            topk = num_blocks
        return _BlockSelection(index, topk, block_counts)

    def _route_unfused(self, packed: _CakeOperands) -> _BlockSelection:
        softmax_scale = self._softmax_scale
        q_bhsd, k_bhsd, _, _, ks = packed
        q_route, k_route = _dequantize_for_routing(q_bhsd, k_bhsd, ks)
        plan = self.router.route(
            q_route.transpose(1, 2),
            k_route.transpose(1, 2),
            sparsity=self.schedule.sparsity,
            softmax_scale=softmax_scale,
        )
        index, topk = plan.index, plan.topk
        batch, heads, used_sequence, _ = q_bhsd.shape
        num_blocks = (used_sequence + BLOCK - 1) // BLOCK
        logger.info_once(
            f"Prepared Sage SubBlock active (unfused sparse): S={used_sequence} heads={heads} "
            f"keeping {topk}/{num_blocks} key blocks per sparse query block"
        )
        block_counts = None
        if self.query_block_mask is not None:
            mask = self.query_block_mask.to(
                device=q_bhsd.device, dtype=torch.bool
            ).view(-1)
            if mask.numel() != num_blocks:
                raise ValueError(
                    "H3 sparse query-block mask does not match the live sequence"
                )
            # Mixed rows modify the table; the cached all-block table is read-only.
            dense = _route_dense(q_bhsd).index.clone()
            dense[..., :topk] = torch.where(
                mask.view(1, 1, -1, 1), index, dense[..., :topk]
            )
            block_counts = (
                torch.where(mask.view(1, 1, -1), topk, num_blocks)
                .expand(batch, heads, num_blocks)
                .to(torch.int32)
                .contiguous()
            )
            index = dense
            topk = num_blocks
        return _BlockSelection(index, topk, block_counts)

    def __call__(self, operands: UlyssesQKV) -> torch.Tensor:
        if operands.layout != "sage2_sm89_sm120":
            raise ValueError("SM120 SubBlock CAKE requires sage2_sm89_sm120 operands")
        q_int8 = operands.q
        output_dtype = operands.input_dtype
        out = torch.empty_like(q_int8, dtype=output_dtype)
        fused = self._fused_prepost and q_int8.is_cuda
        packed = _pack_fused(operands) if fused else _pack_unfused(operands)
        if self._dense:
            selection = _route_dense(packed.q_bhsd)
        elif fused:
            selection = self._route_fused(operands)
        else:
            selection = self._route_unfused(packed)
        attn = _attention_forward(
            operands,
            packed,
            selection,
            softmax_scale=self._softmax_scale,
            contiguous_block_indices=self._dense,
        )
        output = _output_fused if fused else _output_unfused
        output(attn, out, operands)
        return out


def prepared_subblock_sage_attention_forward(
    query,
    key,
    value,
    *,
    impl,
    cu_seqlens_host,
    max_seqlen,
    ulysses_active,
    ring_active,
    query_block_mask=None,
    transport=None,
):
    """Return rank-local output, or decline before prepared QKV exchange.

    SM120 Sage DiT warmup/skipped steps use dense Sage; admitted sparse
    steps use the SubBlock/CAKE consumer with the same prepared transport.
    Once prepare/scatter starts, errors propagate on this path.
    """
    if not impl.schedule.quantize_before_a2a:
        return None
    dense = (
        not impl.layer_enabled
        or not impl._step_enabled()
        or max_seqlen < impl.schedule.min_seq_len
    )
    if dense and impl.schedule.dense_compute_mode != "cake":
        dense_impl = getattr(impl, "dense_impl", None)
        if not getattr(dense_impl, "quantize_before_a2a", False):
            return None
        from sglang.multimodal_gen.runtime.layers.attention.backends.prepared_sage_attn import (
            prepared_dense_sage_attention_forward,
        )

        return prepared_dense_sage_attention_forward(
            query,
            key,
            value,
            impl=dense_impl,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
            transport=transport,
        )
    from sglang.multimodal_gen.runtime.distributed.device_communicators import (
        sage_ulysses,
    )
    from sglang.multimodal_gen.runtime.layers.attention.parallel.sage_ulysses_route import (
        resolve_prepared_sage_route,
    )

    decision, group = resolve_prepared_sage_route(
        query,
        key,
        value,
        cu_seqlens_host=cu_seqlens_host,
        max_seqlen=max_seqlen,
        ulysses_active=ulysses_active,
        ring_active=ring_active,
        transport=transport,
    )
    if not decision.enabled:
        logger.info_once(
            f"Prepared Sage QKV declined before exchange: {decision.reason}"
        )
        return None
    used = cu_seqlens_host[1]
    blocks = (used + BLOCK - 1) // BLOCK
    world = cu_seqlens_host[2] // query.shape[0]
    if (query.shape[1] // world) * blocks * blocks > 2**29:
        logger.info_once(
            "Prepared SubBlock Sage declined: routing metadata exceeds per-call limit"
        )
        return None
    if not dense and (
        query_block_mask is None
        or query_block_mask.numel() != (used + BLOCK - 1) // BLOCK
    ):
        raise ValueError(
            "H3 prepared Sage QKV requires the live sparse query-block mask"
        )
    attention = PreparedSubBlockSageAttention(
        impl.schedule,
        query_block_mask,
        softmax_scale=impl.softmax_scale,
        dense=dense,
    )
    result = sage_ulysses.prepared_sage_ulysses_forward(
        query,
        key,
        value,
        group=group,
        used_sequence=used,
        attention=attention,
        transport=transport,
        backend=impl.schedule.prepared_backend,
    )
    logger.info_once(
        "MiniMax H3 prepared Sage QKV + CAKE SSA active: "
        f"prepared_backend={impl.schedule.prepared_backend}"
    )
    return result
