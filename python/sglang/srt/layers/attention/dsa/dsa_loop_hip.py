"""ROCm split preparation and dual-bank attention for GLM LoopLM."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.utils import is_gfx942_supported

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def split_prep_applies(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    rotary_emb,
    positions: torch.Tensor,
) -> bool:
    """Check for Triton decode with interleaved MRoPE and unscaled BF16 or E4M3 KV."""
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    k_scale = getattr(layer, "k_scale_float", None)
    mode = forward_batch.forward_mode
    return (
        isinstance(backend, DeepseekSparseAttnBackend)
        and (mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2())
        and backend.dsa_decode_impl == "triton"
        and backend.dsa_index_kpool == 1
        and backend.attn_dcp_size == 1
        and backend.hisparse_coordinator is None
        and not backend.dsa_kv_cache_store_fp8
        and backend.kv_cache_dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and backend.kv_cache_dim == 576
        and layer.v_head_dim == 512
        and positions.ndim == 2
        and getattr(rotary_emb, "axis_map", None) is not None
        and getattr(rotary_emb, "mrope_interleaved_glm", False)
        and not rotary_emb.is_neox_style
        and rotary_emb.rotary_dim == rotary_emb.head_size == 64
        and q_pe.dtype == k_nope.dtype == k_pe.dtype == torch.bfloat16
        and q_pe.shape[0] > 0
        and (k_scale is None or k_scale == 1.0)
    )


def run_split_prep(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    rotary_emb,
    positions: torch.Tensor,
    q_absorb: Optional[tuple] = None,
):
    """Rotate query and key, store the KV row and optionally absorb the query."""
    from sglang.kernels.ops.attention.glm_loop_decode_prep_triton import (
        glm_loop_decode_prep_triton,
    )
    from sglang.kernels.ops.kvcache.mla_buffer import capture_mla_row_writes
    from sglang.kernels.ops.kvcache.paged_rows import paged_layout

    rows = k_nope.shape[0]
    k_nope_2d = k_nope.reshape(rows, -1)
    k_pe_2d = k_pe.reshape(rows, -1)
    if k_nope_2d.shape[-1] != 512 or k_pe_2d.shape[-1] != 64:
        return None
    with capture_mla_row_writes() as writes:
        backend.kv_layers.layer(layer.layer_id).store_mla(
            layer,
            dsa_loop.kv_write_loc(
                backend, layer=layer, loc=KVWriteLoc.for_layer(forward_batch, layer)
            ),
            k_nope_2d,
            k_pe_2d,
        )
    w = writes[0] if len(writes) == 1 else None
    if (
        w is None
        or w.cache_k_rope is None
        or w.cache_k_nope.data_ptr() != k_nope_2d.data_ptr()
        or w.cache_k_rope.data_ptr() != k_pe_2d.data_ptr()
        or w.kv_buffer.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or not (
            w.kv_buffer.dim() == 2
            or (w.kv_buffer.dim() == 3 and w.kv_buffer.shape[1] == 1)
        )
        or w.kv_buffer.shape[-1] < 576
        or paged_layout(w.kv_buffer) is not None
        or w.loc.numel() != rows
    ):
        return None
    q_pe_rotated = torch.empty(q_pe.shape, dtype=q_pe.dtype, device=q_pe.device)
    q_nope_absorbed = glm_loop_decode_prep_triton(
        w.kv_buffer,
        w.loc,
        k_nope_2d,
        k_pe_2d,
        q_pe,
        q_pe_rotated,
        rotary_emb,
        positions,
        skip_loc=w.reserved_skip_index,
        q_absorb=q_absorb,
    )
    if q_absorb is not None:
        return q_pe_rotated, q_nope_absorbed
    return q_pe_rotated


def fused_current_bank_window(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    num_rows: int,
    dtype: torch.dtype,
    leading_in_range: bool,
):
    """Gather current-bank slots when decode or target verification needs no translation."""
    from sglang.kernels.ops.attention.dsa.loop_window_slots import loop_window_slots

    mode = forward_batch.forward_mode
    if mode.is_decode_or_idle():
        tokens_per_req = 1
    elif mode.is_target_verify():
        tokens_per_req = forward_batch.spec_info.draft_token_num
    else:
        return None
    if forward_batch.attn_cp_metadata is not None and is_cp_active(forward_batch):
        return None
    if dsa_loop._in_window_pool(backend, layer):
        return None
    runner_ids = backend.runner_ids
    if runner_ids is not None and runner_ids.is_translating:
        return None
    req_to_token = backend.req_to_token_pool.req_to_token
    loc, positions = forward_batch.out_cache_loc, forward_batch.positions
    indices = forward_batch.req_pool_indices
    if (
        loc.dim() != 1
        or positions.dim() != 1
        or indices.dim() != 1
        or req_to_token.stride(1) != 1
        or not (loc.numel() == positions.numel() == indices.numel() * tokens_per_req)
        or not (loc.is_contiguous() and positions.is_contiguous())
        or not indices.is_contiguous()
    ):
        return None
    return loop_window_slots(
        out_cache_loc=loc,
        positions=positions,
        req_pool_indices=indices,
        tokens_per_req=tokens_per_req,
        req_to_token=req_to_token,
        num_rows=num_rows,
        window=layer.loop_window,
        leading_in_range=leading_in_range,
        dtype=dtype,
    )


TRITON_DUAL_BANK_FUSED_MAX_ROWS = 8


def forward_dual_bank_triton(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    prefix_slots: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Attend over both banks with one softmax: in one launch where a kernel takes both,
    otherwise one launch a bank and a merge of their LSEs."""
    from sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx942 import (
        MIN_ROWS_TWO_BANKS,
        sparse_mla_prefill_gfx942,
        supports_sparse_mla_prefill_gfx942,
    )
    from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
        triton_sparse_mla_decode_splitk,
    )
    from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
        sparse_mla_decode,
    )
    from sglang.kernels.ops.attention.merge_state import merge_attn_banks

    num_rows = q_nope.shape[0]
    num_heads = layer.tp_q_head_num
    if num_rows == 0:
        return q_nope.new_empty((0, num_heads, layer.v_head_dim))

    current_slots, valid_rows, _ = dsa_loop._current_bank_window(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        num_rows=num_rows,
        dtype=prefix_slots.dtype,
        leading_in_range=False,
    )
    prefix_kv = backend.kv_layers.read(layer.loop_prefix_layer_id).key()
    current_kv = backend.kv_layers.read(layer.layer_id).key()
    # bf16, or fp8 as raw 576-wide e4m3 rows without block scales (glm_loop_hook)
    prefix_kv = prefix_kv.view(-1, 1, prefix_kv.shape[-1])
    current_kv = current_kv.view(-1, 1, current_kv.shape[-1])
    prefix_slots = prefix_slots[:num_rows].to(torch.int32).contiguous()
    current_slots = current_slots.to(torch.int32).contiguous()

    # gfx950, 64 heads, fp8 cache: split-K beats the fused kernel at these rows too
    if num_rows <= TRITON_DUAL_BANK_FUSED_MAX_ROWS and num_heads < 64:
        return sparse_mla_decode(
            q=q_nope,
            q_rope=q_rope,
            num_heads=num_heads,
            kv_a=prefix_kv,
            idx_a=prefix_slots,
            kv_b=current_kv,
            idx_b=current_slots,
            sm_scale=sm_scale,
            d_v=layer.v_head_dim,
            workspace=backend.loop_split_decode_workspace,
            valid_rows=valid_rows,
        )

    if prefix_kv.stride(0) == current_kv.stride(0) and all(
        supports_sparse_mla_prefill_gfx942(
            q_nope, q_rope, kv, slots, layer.v_head_dim, two_banks=True
        )
        for kv, slots in ((prefix_kv, prefix_slots), (current_kv, current_slots))
    ):
        # one softmax over the keys of both banks, in one launch
        return sparse_mla_prefill_gfx942(
            q_nope,
            q_rope,
            prefix_kv,
            prefix_slots,
            sm_scale,
            kv_b=current_kv,
            indices_b=current_slots,
            valid_rows=valid_rows,
        ).squeeze(0)

    stream = int(torch.cuda.current_stream(q_nope.device).cuda_stream)
    workspace = backend._triton_sparse_mla_workspaces.setdefault(stream, [])
    if (
        (
            num_heads >= 64
            or (
                # longer batches would need a large split workspace
                num_rows < MIN_ROWS_TWO_BANKS
                and prefix_kv.dtype == torch.bfloat16
                and is_gfx942_supported()
            )
        )
        and prefix_kv.dtype == current_kv.dtype
        and prefix_kv.shape[-1] == current_kv.shape[-1]
        and current_kv.stride(0) == current_kv.shape[-1]
        and current_slots.shape[-1] % 64 == 0
    ):
        # both banks' splits in one launch; its reduce is the softmax over both
        return triton_sparse_mla_decode_splitk(
            q_nope=q_nope,
            q_rope=q_rope,
            kv=prefix_kv,
            indices=prefix_slots.unsqueeze(1),
            sm_scale=sm_scale,
            d_v=layer.v_head_dim,
            workspace=workspace,
            kv_b=current_kv,
            indices_b=current_slots,
            valid_rows=valid_rows,
        ).squeeze(0)
    banks = []
    for kv, slots in ((prefix_kv, prefix_slots), (current_kv, current_slots)):
        out, lse = triton_sparse_mla_decode_splitk(
            q_nope=q_nope,
            q_rope=q_rope,
            kv=kv,
            indices=slots.unsqueeze(1),
            sm_scale=sm_scale,
            d_v=layer.v_head_dim,
            workspace=workspace,
            return_lse=True,
            natural_lse=True,
        )
        banks.append((out.squeeze(0), lse))
    return merge_attn_banks(*banks[0], *banks[1], valid_rows=valid_rows)
