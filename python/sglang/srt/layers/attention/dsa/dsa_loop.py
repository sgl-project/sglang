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
"""GLM LoopLM dual-bank sparse attention.

A later-cycle loop slot attends two banks in one softmax:

* the prefix bank -- the paired cycle-0 slot's KV at the Top-K that slot
  selected, which the backend has already transformed into physical slots;
* the current bank -- this slot's own KV over the causal window
  ``[pos - loop_swa_window + 1, pos]``.

Both are read by one sparse kernel, FlashMLA, trtllm-gen or Prims-TS, and merged by their
log-sum-exp, which is one softmax over the concatenation (an overlapping token
appears in both banks as a distinct key, exactly as in training).
"""

from __future__ import annotations

import functools
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph import (
    _is_in_piecewise_or_breakable_cuda_graph,
)
from sglang.srt.layers.cp.utils import cp_shard_position_ids, is_cp_active
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.runtime_context import get_platform

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# FlashMLA sparse instantiates its index width at a 2 * B_TOPK granularity.
SPARSE_TOPK_GRANULARITY = 128

# Decode-phase row bounds below which split-K beats the backend sparse kernel:
# FlashMLA sparse prefill has a ~40 us floor up to 64 rows; trtllm-gen scales
# across KV CTAs and overtakes split-K past 16 rows.
SPLIT_DECODE_MAX_ROWS = 64
# SM90 in-place packed-FP8 decode avoids dequant_selected's [rows, topk, 576] BF16
# workspace and beats FlashMLA prefill up to 512 rows (H<=16) / 128 rows (H=64 dual-bank).
SM90_PACKED_FP8_LOW_HEAD_MAX_ROWS = 512
SM90_PACKED_FP8_DUAL_BANK_MAX_ROWS = 128
TRTLLM_SPLIT_DECODE_MAX_ROWS = 16


def _sm90_packed_fp8_max_rows(layer: RadixAttention, kv_cache: torch.Tensor) -> int:
    from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
        packed_fp8_decode_supported,
    )

    if not packed_fp8_decode_supported(kv_cache):
        return SPLIT_DECODE_MAX_ROWS
    if layer.tp_q_head_num <= 16:
        return SM90_PACKED_FP8_LOW_HEAD_MAX_ROWS
    if layer.loop_prefix_layer_id is not None:
        return SM90_PACKED_FP8_DUAL_BANK_MAX_ROWS
    return SPLIT_DECODE_MAX_ROWS


def split_decode_workspace_entries(num_heads: int) -> int:
    """Split-partial entries the largest split-decode call of ``num_heads`` uses."""
    from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
        max_workspace_entries,
    )

    return max(
        max_workspace_entries(rows=rows, num_heads=num_heads)
        for rows in range(1, SPLIT_DECODE_MAX_ROWS + 1)
    )


def packed_fp8_workspace_entries(num_heads: int) -> int:
    from sglang.kernels.arch import current_arch
    from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
        sm90_packed_fp8_reserved_entries,
    )

    if not current_arch().is_sm(9, 0):
        return 0
    return sm90_packed_fp8_reserved_entries(num_heads)


def _sm90_packed_fp8_workspace(backend):
    packed_workspace = getattr(backend, "loop_packed_fp8_decode_workspace", None)
    if packed_workspace is None:
        return None
    if packed_workspace is getattr(backend, "loop_split_decode_workspace", None):
        return None
    return packed_workspace


def _sm90_packed_fp8_applies(
    backend,
    *,
    layer: RadixAttention,
    rows: int,
    kv_cache: torch.Tensor,
    prefix_slots: Optional[torch.Tensor] = None,
) -> bool:
    from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
        packed_fp8_decode_plan_supported,
        packed_fp8_decode_supported,
    )

    packed_workspace = _sm90_packed_fp8_workspace(backend)
    if packed_workspace is None:
        return False
    kv_a = (
        backend.kv_layers.read(layer.loop_prefix_layer_id).key()
        if layer.loop_prefix_layer_id is not None
        else kv_cache
    )
    kv_b = kv_cache if layer.loop_prefix_layer_id is not None else None
    if not packed_fp8_decode_supported(kv_a, kv_b):
        return False
    topk_a = (
        prefix_slots.shape[1]
        if prefix_slots is not None
        else getattr(backend, "dsa_index_topk", None)
    )
    topk_b = (
        getattr(layer, "loop_window", None)
        if layer.loop_prefix_layer_id is not None
        else 0
    )
    if topk_a is None or topk_b is None:
        return False
    return packed_fp8_decode_plan_supported(
        rows=rows,
        num_heads=layer.tp_q_head_num,
        topk_a=topk_a,
        topk_b=topk_b,
        workspace=packed_workspace,
    )


def split_decode_applies(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_sink,
    prefix_slots: Optional[torch.Tensor] = None,
) -> bool:
    """Whether this flashmla_sparse decode-phase call runs ``forward_split_decode``."""
    rows = q_all.shape[0]
    packed = is_packed_kv(backend, kv_cache)
    max_rows = SPLIT_DECODE_MAX_ROWS
    if packed and rows > SPLIT_DECODE_MAX_ROWS:
        candidate = _sm90_packed_fp8_max_rows(layer, kv_cache)
        if rows <= candidate and _sm90_packed_fp8_applies(
            backend,
            layer=layer,
            rows=rows,
            kv_cache=kv_cache,
            prefix_slots=prefix_slots,
        ):
            max_rows = candidate
    return (
        _split_decode_call(backend, layer=layer, forward_batch=forward_batch)
        and attn_sink is None
        and 0 < rows <= max_rows
        and q_all.dtype == torch.bfloat16
        and q_all.shape[-1] == 576
        and (packed or (kv_cache.dtype == torch.bfloat16 and kv_cache.shape[-1] == 576))
    )


def is_packed_kv(backend, kv_cache: torch.Tensor) -> bool:
    """Whether the DSA KV rows contain a block-scaled latent and a BF16 RoPE tail."""
    return kv_cache.dtype == torch.float8_e4m3fn and backend.dsa_kv_cache_store_fp8


def gather_packed_kv(
    kv_cache: torch.Tensor, slots: torch.Tensor, *, allow_negative_slots: bool = False
) -> torch.Tensor:
    """Gather packed DSA rows in token order with BF16 latent and RoPE columns."""
    from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
        dequantize_k_cache_paged_dsa,
    )

    return dequantize_k_cache_paged_dsa(
        kv_cache, slots.contiguous(), allow_negative_slots=allow_negative_slots
    )


def dequant_selected(kv_cache: torch.Tensor, slots: torch.Tensor):
    """``(rows, indices)``: the bf16 rows of a packed cache at ``slots``
    ``[queries, keys]`` (-1 masked), and the indices that address them, query q's
    k-th key at row ``q * keys + k``. A masked key reads the reserved slot 0.
    """
    rows = gather_packed_kv(kv_cache, slots.reshape(-1), allow_negative_slots=True)
    local = torch.arange(slots.numel(), dtype=slots.dtype, device=slots.device)
    return rows, torch.where(slots >= 0, local.view_as(slots), -1)


def trtllm_split_decode_applies(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_nope: torch.Tensor,
    q_rope,
    cos_sin_cache,
    k_scale: float,
) -> bool:
    """Whether this trtllm decode-phase call runs ``forward_split_decode`` on the
    bf16 query instead of trtllm-gen, which reads the query and the softmax
    weights in the KV cache dtype: up to TRTLLM_SPLIT_DECODE_MAX_ROWS rows.

    The query must arrive rotated (no ``cos_sin_cache``) and the cache at unit scale.
    """
    rows = q_nope.shape[0]
    return (
        _split_decode_call(backend, layer=layer, forward_batch=forward_batch)
        and q_rope is not None
        and cos_sin_cache is None
        and 0 < rows <= TRTLLM_SPLIT_DECODE_MAX_ROWS
        and q_nope.dtype == q_rope.dtype == torch.bfloat16
        and q_nope.shape[-1] == 512
        and q_rope.shape[-1] == 64
        and backend.kv_cache_dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and backend.kv_cache_dim == 576
        and k_scale == 1.0
    )


# (max rows, CTAs per row, keys per tile, tiles in flight). Up to 32 rows keep the
# multi-CTA wave configs; 33..72 rows use 2 splits (1 wave on 148/152 SMs); above 72
# rows both single- and dual-bank stay on this kernel with coalesced single-split drain
# and fused MRoPE+FP8 prep with PDL overlap.
FUSED_H64_SPLITS = (
    (12, 9, 128, 2),
    (16, 6, 128, 2),
    (24, 5, 64, 4),
    (32, 4, 64, 4),
    (72, 2, 128, 2),
    (152, 1, 128, 2),
    (224, 2, 128, 2),
    (256, 1, 128, 2),
)
FUSED_H64_SINGLE_BANK_MAX_ROWS = 256
FUSED_H64_HEADS = 64


def fused_h64_decode_applies(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    rows: int,
    k_scale: float,
) -> bool:
    """Whether this trtllm decode-phase call runs ``forward_fused_h64_decode`` on the
    fp8 query instead of the split-K decode or trtllm-gen."""
    max_rows = (
        FUSED_H64_SPLITS[-1][0]
        if layer.loop_prefix_layer_id is not None
        else FUSED_H64_SINGLE_BANK_MAX_ROWS
    )
    return (
        bool(getattr(backend, "loop_fused_h64_decode", False))
        and _split_decode_call(backend, layer=layer, forward_batch=forward_batch)
        and layer.tp_q_head_num == FUSED_H64_HEADS
        and 0 < rows <= max_rows
        and backend.device_sm_major == 10
        and backend.kv_cache_dtype == torch.float8_e4m3fn
        and backend.kv_cache_dim == 576
        and k_scale == 1.0
    )


def fused_h64_prep_applies(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    rows: int,
    positions: torch.Tensor,
    rotary_emb,
) -> bool:
    """Whether forward_mla hands this decode call its q_pe and k_pe unrotated, for
    ``FusedH64Prep`` to rotate, cast and store right before the fused 64-head decode."""
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    k_scale = getattr(layer, "k_scale_float", None)
    return (
        isinstance(backend, DeepseekSparseAttnBackend)
        and backend.dsa_decode_impl == "trtllm"
        and backend.hisparse_coordinator is None
        and positions.ndim == 2
        and getattr(rotary_emb, "axis_map", None) is not None
        and not rotary_emb.is_neox_style
        and rotary_emb.rotary_dim == rotary_emb.head_size == 64
        and fused_h64_decode_applies(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            rows=rows,
            k_scale=1.0 if k_scale is None else k_scale,
        )
    )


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
    """Whether forward_mla may run ``run_split_prep`` on a GLM LoopLM decode call: the
    trtllm-route split-K decode of an fp8 KV cache at 16 / 8 heads, MRoPE on adjacent
    pairs."""
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    k_scale = getattr(layer, "k_scale_float", None)
    return (
        isinstance(backend, DeepseekSparseAttnBackend)
        and positions.ndim == 2
        and getattr(rotary_emb, "axis_map", None) is not None
        and not rotary_emb.is_neox_style
        and rotary_emb.rotary_dim == rotary_emb.head_size == 64
        and q_pe.dtype == k_nope.dtype == k_pe.dtype == torch.bfloat16
        # trtllm_split_decode_applies' row bound at these head counts
        and 0 < q_pe.shape[0] <= TRTLLM_SPLIT_DECODE_MAX_ROWS
        and _split_decode_call(backend, layer=layer, forward_batch=forward_batch)
        and backend.loop_padded_query_is_split(forward_batch)
        and layer.tp_q_head_num in (8, 16)
        and backend.device_sm_major >= 9
        and backend.kv_cache_dtype == torch.float8_e4m3fn
        and backend.kv_cache_dim == 576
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
) -> Optional[torch.Tensor]:
    """``q_pe`` rotated (bf16), with the layer's KV rows stored (rotated, e4m3) by the
    same kernel; None when the layer's KV store does not resolve to one plain e4m3 row
    scatter (then nothing is written)."""
    from sglang.kernels.ops.attention.glm_loop_decode_prep import glm_loop_decode_prep

    rows = k_nope.shape[0]
    w = _plain_row_write(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        rows=rows,
        nope_dim=512,
        rope_dim=64,
        device=k_nope.device,
    )
    if w is None or w.kv_buffer.shape[-1] < 576:
        return None
    q_pe_rotated = torch.empty(q_pe.shape, dtype=q_pe.dtype, device=q_pe.device)
    glm_loop_decode_prep(
        w.kv_buffer,
        w.loc,
        k_nope.reshape(rows, -1),
        k_pe.reshape(rows, -1),
        q_pe,
        q_pe_rotated,
        rotary_emb,
        positions,
        skip_loc=w.reserved_skip_index,
    )
    return q_pe_rotated


def run_split_prep_with_wuk_bmm(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    rotary_emb,
    positions: torch.Tensor,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Run W_UK small-M BF16 BMM and GLM LoopLM decode prep in one fused launch.

    Returns ``(q_nope_out, q_pe_rotated)``, or None when the KV store does not resolve
    to one plain e4m3 row scatter (leaving nothing written).
    """
    from sglang.kernels.ops.gemm.bf16_bmm_small_m import (
        bf16_bmm_small_m_with_decode_prep,
    )

    rows = k_nope.shape[0]
    w = _plain_row_write(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        rows=rows,
        nope_dim=512,
        rope_dim=64,
        device=k_nope.device,
    )
    if w is None or w.kv_buffer.shape[-1] < 576:
        return None
    q_pe_rotated = torch.empty(q_pe.shape, dtype=q_pe.dtype, device=q_pe.device)
    q_nope_out = bf16_bmm_small_m_with_decode_prep(
        q_nope,
        w_kc,
        kv_buffer=w.kv_buffer,
        loc=w.loc,
        k_nope=k_nope.reshape(rows, -1),
        k_rope=k_pe.reshape(rows, -1),
        q_rope=q_pe,
        q_out=q_pe_rotated,
        rotary_emb=rotary_emb,
        positions=positions,
        skip_loc=w.reserved_skip_index,
    )
    return q_nope_out, q_pe_rotated


@functools.cache
def _row_write_probes(rows: int, nope_dim: int, rope_dim: int, device: torch.device):
    """e4m3 stand-ins for one call's KV rows, compared by address only: their contents
    never matter, so one pair per shape serves every layer and CUDA graph."""
    fp8 = torch.float8_e4m3fn
    return (
        torch.empty((rows, nope_dim), dtype=fp8, device=device),
        torch.empty((rows, rope_dim), dtype=fp8, device=device),
    )


def _plain_row_write(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    rows: int,
    nope_dim: int,
    rope_dim: int,
    device: torch.device,
):
    """The ``MLARowWrite`` the layer's store_mla resolves ``rows`` e4m3 rows to, when it
    is one plain row scatter into a flat e4m3 buffer, else None."""
    from sglang.kernels.ops.kvcache.mla_buffer import capture_mla_row_writes
    from sglang.kernels.ops.kvcache.paged_rows import paged_layout

    nope, rope = _row_write_probes(rows, nope_dim, rope_dim, device)
    with capture_mla_row_writes() as writes:
        backend.kv_layers.layer(layer.layer_id).store_mla(
            layer,
            kv_write_loc(
                backend, layer=layer, loc=KVWriteLoc.for_layer(forward_batch, layer)
            ),
            nope,
            rope,
        )
    w = writes[0] if len(writes) == 1 else None
    if (
        w is not None
        and w.cache_k_nope.data_ptr() == nope.data_ptr()
        and w.cache_k_rope.data_ptr() == rope.data_ptr()
        and w.kv_buffer.element_size() == 1
        and w.kv_buffer.dim() <= 3
        and paged_layout(w.kv_buffer) is None
    ):
        return w
    return None


def rotate_deferred_mrope(loop_mrope, q_rope, k_rope):
    """``(q_rope, k_rope)`` rotated by the MRoPE forward_mla deferred, on a call that
    does not run ``FusedH64Prep``."""
    if loop_mrope is None:
        return q_rope, k_rope
    rotary_emb, positions = loop_mrope
    return rotary_emb.forward_triton(positions, q_rope, k_rope)


class FusedH64Prep:
    """A decode call's query and latent KV with their MRoPE still to apply: one kernel
    rotates both, casts them to e4m3 and stores the KV rows at the ids the layer's
    store_mla resolves, launched by ``forward_fused_h64_decode`` right before the
    decode so the decode can overlap it (PDL). ``q`` is that kernel's e4m3 output."""

    def __init__(
        self,
        backend,
        *,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        loop_mrope,
    ):
        fp8 = torch.float8_e4m3fn
        rows, heads, nope_dim = q_nope.shape
        rope_dim = q_pe.shape[-1]
        self.q_nope, self.q_pe, self.k_nope, self.k_pe = q_nope, q_pe, k_nope, k_pe
        self.mrope = loop_mrope
        self.q = torch.empty(
            (rows, heads, nope_dim + rope_dim), dtype=fp8, device=q_nope.device
        )
        w = _plain_row_write(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            rows=rows,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            device=q_nope.device,
        )
        if w is None or w.kv_buffer.shape[-1] != nope_dim + rope_dim:
            raise RuntimeError(
                f"layer {layer.layer_id}: the KV store did not resolve to one plain "
                "e4m3 row scatter, which the fused 64-head decode prep writes"
            )
        self.write = w

    @classmethod
    def try_create(
        cls,
        backend,
        *,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        loop_mrope,
    ) -> Optional[FusedH64Prep]:
        from sglang.kernels.ops.attention.set_mla_kv_concat_q import (
            covered_fp8 as set_mla_kv_concat_q_fp8_covered,
        )

        rows, _, nope_dim = q_nope.shape
        rope_dim = q_pe.shape[-1]
        w = _plain_row_write(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            rows=rows,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            device=q_nope.device,
        )
        if w is None or w.kv_buffer.shape[-1] != nope_dim + rope_dim:
            return None
        if not set_mla_kv_concat_q_fp8_covered(
            w.kv_buffer.view(w.kv_buffer.shape[0], -1),
            w.loc,
            k_nope,
            k_pe,
            q_nope,
            q_pe,
        ):
            return None
        prep = cls.__new__(cls)
        prep.q_nope, prep.q_pe, prep.k_nope, prep.k_pe = q_nope, q_pe, k_nope, k_pe
        prep.mrope = loop_mrope
        prep.q = torch.empty(
            (rows, q_nope.shape[1], nope_dim + rope_dim),
            dtype=torch.float8_e4m3fn,
            device=q_nope.device,
        )
        prep.write = w
        return prep

    def run(self) -> None:
        from sglang.kernels.ops.attention.set_mla_kv_concat_q import (
            set_mla_kv_concat_q_fp8,
        )

        set_mla_kv_concat_q_fp8(
            self.write.kv_buffer,
            self.write.loc,
            self.k_nope,
            self.k_pe,
            self.q_nope,
            self.q_pe,
            mrope=self.mrope,
            skip_loc=self.write.reserved_skip_index,
            q_out=self.q,
            trigger_first=True,
        )


def forward_fused_h64_decode(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    prefix_slots: torch.Tensor,
    sm_scale: float,
    prep: Optional[FusedH64Prep] = None,
) -> torch.Tensor:
    """``[rows, 1, 64, 512]`` bf16 from the e4m3 ``query`` ``[rows, 1, 64, 576]``: the
    slot's Top-K bank (``prefix_slots``, -1 masked) over ``kv_cache``, or on a later
    cycle that bank of the prefix layer plus the current layer's window, in one
    launch and one softmax. With ``prep``, its kernel writes ``query`` and the
    current KV rows first, right before the decode, so every index the decode reads
    is older than its immediate predecessor (what its PDL prologue relies on)."""
    from sglang.kernels.ops.attention.glm_loop_fp8_dual_bank_decode_h64 import (
        sparse_mla_dual_bank_decode_fp8_h64,
    )

    num_rows = query.shape[0]
    _, splits, tile_keys, stages = next(c for c in FUSED_H64_SPLITS if num_rows <= c[0])
    kv_a, kv_b, idx_b, valid_rows = kv_cache, None, None, None
    if layer.loop_prefix_layer_id is not None:
        idx_b, valid_rows, _ = _current_bank_window(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            num_rows=num_rows,
            dtype=prefix_slots.dtype,
            leading_in_range=True,
        )
        kv_a = backend.kv_layers.read(layer.loop_prefix_layer_id).key()
        kv_b = backend.kv_layers.read(layer.layer_id).key()
    else:
        # The kernel skips padding rows, whose Top-K may read the reserved slot 0.
        valid_rows = valid_query_rows(forward_batch, num_rows)
    kv_a_2d = kv_a.reshape(-1, kv_a.shape[-1])
    idx_a = prefix_slots
    kv_b_2d = kv_b.reshape(-1, kv_b.shape[-1]) if kv_b is not None else None
    if prep is not None:
        if query.data_ptr() != prep.q.data_ptr():
            raise RuntimeError(
                "the fused 64-head decode query was copied before its prep kernel ran"
            )
        prep.run()
    out = sparse_mla_dual_bank_decode_fp8_h64(
        q=query.view(num_rows, FUSED_H64_HEADS, -1),
        kv_a=kv_a_2d,
        idx_a=idx_a,
        kv_b=kv_b_2d,
        idx_b=idx_b,
        sm_scale=sm_scale,
        valid_rows=valid_rows,
        splits=splits,
        tile_keys=tile_keys,
        stages=stages,
        use_pdl=prep is not None,
    )
    return out.view(num_rows, 1, FUSED_H64_HEADS, -1)


def _split_decode_call(
    backend, *, layer: RadixAttention, forward_batch: ForwardBatch
) -> bool:
    mode = forward_batch.forward_mode
    return (
        layer.loop_split_decode
        and (mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2())
        and layer.v_head_dim == 512
        and backend.dsa_index_kpool == 1
        and backend.attn_dcp_size == 1
    )


def forward_split_decode(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q: torch.Tensor,
    prefix_slots: torch.Tensor,
    sm_scale: float,
    q_rope=None,
) -> torch.Tensor:
    """``[rows, heads, 512]``: the slot's Top-K bank, plus its current-bank window
    on a later cycle, in one split-K launch and one fp32 reduce.

    ``q`` holds ``layer.tp_q_head_num`` real heads, alone or leading a query
    padded for FlashMLA: the whole 576-dim query, or its latent 512 dims with
    the RoPE part in ``q_rope``.
    """
    from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
        packed_fp8_decode_plan_supported,
        packed_fp8_decode_supported,
        sparse_mla_decode,
    )

    num_rows = q.shape[0]
    current_kv = backend.kv_layers.read(layer.layer_id).key()
    packed = is_packed_kv(backend, current_kv)
    kv_a, idx_a = current_kv, prefix_slots
    kv_b = idx_b = valid_rows = None
    if layer.loop_prefix_layer_id is not None:
        idx_b, valid_rows, _ = _current_bank_window(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            num_rows=num_rows,
            dtype=prefix_slots.dtype,
            leading_in_range=False,
        )
        kv_a = backend.kv_layers.read(layer.loop_prefix_layer_id).key()
        kv_b = current_kv
    packed_workspace = _sm90_packed_fp8_workspace(backend)
    in_place_packed_fp8 = (
        packed
        and packed_workspace is not None
        and packed_fp8_decode_supported(kv_a, kv_b)
        and packed_fp8_decode_plan_supported(
            rows=num_rows,
            num_heads=layer.tp_q_head_num,
            topk_a=idx_a.shape[1],
            topk_b=0 if idx_b is None else idx_b.shape[1],
            workspace=packed_workspace,
        )
    )
    if packed and not in_place_packed_fp8:
        kv_a, idx_a = dequant_selected(kv_a, idx_a)
        if kv_b is not None:
            kv_b, idx_b = dequant_selected(kv_b, idx_b)
    elif not packed:
        if kv_a.dim() == 4:
            kv_a = kv_a.reshape(-1, kv_a.shape[-1])
        if kv_b is not None and kv_b.dim() == 4:
            kv_b = kv_b.reshape(-1, kv_b.shape[-1])
    return sparse_mla_decode(
        q=q,
        q_rope=q_rope,
        num_heads=layer.tp_q_head_num,
        kv_a=kv_a,
        idx_a=idx_a,
        kv_b=kv_b,
        idx_b=idx_b,
        sm_scale=sm_scale,
        d_v=layer.v_head_dim,
        workspace=(
            packed_workspace
            if in_place_packed_fp8
            else backend.loop_split_decode_workspace
        ),
        valid_rows=valid_rows,
        fused_fp8=backend.loop_fused_fp8_decode,
        packed_fp8=in_place_packed_fp8,
    )


def window_offsets(
    window: int, device: torch.device, *, leading_in_range: bool
) -> torch.Tensor:
    """The causal window relative to each query.

    ``leading_in_range`` puts a row's in-range slots first,
    ``[0, -1, ..., -(window-1)]``: the trtllm-gen sparse kernel reads only the
    leading ``min(seq_len, top_k)`` indices of a row and does not mask ``-1``.
    Otherwise the window ascends, ``[-(window-1), ..., 0]``: FlashMLA masks
    ``-1`` anywhere but accumulates its softmax in index order, and this is the
    order the reference implementation hands it.
    """
    if leading_in_range:
        return torch.arange(0, -window, -1, dtype=torch.int64, device=device)
    return torch.arange(-(window - 1), 1, dtype=torch.int64, device=device)


def request_rows(forward_batch: ForwardBatch) -> torch.Tensor:
    """The request-pool row that owns each packed query row."""
    request_indices = forward_batch.req_pool_indices
    mode = forward_batch.forward_mode
    if mode.is_decode_or_idle():
        return request_indices
    if mode.is_target_verify():
        if request_indices.numel() == 0:
            return request_indices
        tokens_per_req = forward_batch.spec_info.draft_token_num
        return request_indices.repeat_interleave(tokens_per_req)
    # extend_seq_lens_cpu counts only real query tokens, so the output size is
    # known without a device sync on repeat_interleave.
    lengths_cpu = forward_batch.extend_seq_lens_cpu
    return torch.repeat_interleave(
        request_indices,
        forward_batch.extend_seq_lens,
        output_size=int(sum(lengths_cpu)) if lengths_cpu is not None else None,
    )


def build_window_slots(
    *,
    req_to_token: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    valid_rows: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Physical KV slots of each query's causal window.

    ``-1`` marks an offset before the start of the sequence, which the sparse
    kernel masks. A padding row reads slot 0 throughout and its output is
    discarded by the caller, so no row is left entirely masked.
    """
    if not (positions.numel() == rows.numel() == valid_rows.numel()):
        raise ValueError(
            "GLM LoopLM window needs one position, request row and validity "
            f"flag per query: {positions.numel()}, {rows.numel()}, "
            f"{valid_rows.numel()}"
        )
    max_position = req_to_token.shape[1] - 1
    logical = positions.reshape(-1, 1) + offsets.reshape(1, -1)
    in_range = logical.ge(0) & logical.le(max_position)
    rows_2d = rows.reshape(-1, 1)
    safe_rows = torch.where(valid_rows.reshape(-1, 1), rows_2d, 0)
    slots = req_to_token[safe_rows, logical.clamp(0, max_position)]
    slots = torch.where(in_range, slots, -1)
    return torch.where(valid_rows.reshape(-1, 1), slots, 0)


def valid_query_rows(forward_batch: ForwardBatch, num_rows: int) -> torch.Tensor:
    """Rows that hold a real query; graph and DP padding rows read slot 0.

    KV slot 0 is the allocator's reserved dummy (see
    ``mem_cache/allocator/token.py``), so it is never a real token's slot and
    reading it cannot leak another request's keys.
    """
    valid = local_query_rows(forward_batch, forward_batch.out_cache_loc).ne(0)
    if valid.numel() < num_rows:
        return torch.nn.functional.pad(valid, (0, num_rows - valid.numel()))
    return valid[:num_rows]


def local_query_rows(forward_batch: ForwardBatch, per_token: torch.Tensor):
    """``per_token``, one entry per packed query token, for the rows this rank's
    query holds: all of them, or under prefill CP this CP rank's shard, padded
    as its query is. Positions and cache locations stay global under CP."""
    if forward_batch.attn_cp_metadata is None or not is_cp_active(forward_batch):
        return per_token
    return cp_shard_position_ids(per_token, forward_batch)


def _in_window_pool(backend, layer: RadixAttention) -> bool:
    """Whether the hybrid SWA pool keeps this slot's own KV in its window
    sub-pool, which is addressed by its own ids rather than the full ones."""
    return backend.kv_layers.plays(layer.layer_id, IdSpaceKind.SLIDING_WINDOW)


def window_write_ids(
    runner_ids,
    forward_batch: ForwardBatch,
    *,
    buffer: Optional[torch.Tensor] = None,
    in_capture: bool = False,
) -> Optional[Dict[str, torch.Tensor]]:
    """The batch's write ids in the window sub-pool the later cycles' KV goes
    to, keyed as ``KVWriteLoc.window_locs`` takes them; None on a pool whose
    window layers write the token ids.

    ``buffer`` is a capture-stable home to copy them into, which a replay
    refills before the captured store reads it.
    """
    if runner_ids is None or not runner_ids.window_sub_pools:
        return None
    ids = runner_ids.write_ids(forward_batch, IdSpaceKind.SLIDING_WINDOW)
    if ids is None:
        return None
    if buffer is not None and ids.shape[0] <= buffer.shape[0]:
        n = ids.shape[0]
        buffer[n:].zero_()
        if in_capture:
            buffer[:n].zero_()
        else:
            buffer[:n].copy_(ids)
        ids = buffer[:n]
    return window_write_locs(runner_ids, ids)


def kv_write_loc(backend, *, layer: RadixAttention, loc: KVWriteLoc):
    """The write target of ``layer``'s KV at the batch's full ids ``loc``: as
    given, or bundled with the window sub-pool's ids for a slot kept there.

    A unified pool's ids come from the iteration's plan, which the backend
    resolved once this forward (``DSAMetadata.window_locs``); a static pool
    translates the full ids through its own table.
    """
    if not _in_window_pool(backend, layer):
        return loc
    if backend.runner_ids is not None and backend.runner_ids.window_sub_pools:
        window_locs = backend.forward_metadata.window_locs
        assert window_locs is not None, (
            f"layer {layer.layer_id} writes a window sub-pool, but this "
            "forward's metadata carries no window write ids"
        )
        n = loc.loc.shape[0]
        if any(v.shape[0] != n for v in window_locs.values()):
            window_locs = {k: v[:n] for k, v in window_locs.items()}
        return replace(loc, window_locs={**(loc.window_locs or {}), **window_locs})
    pool = backend.token_to_kv_pool
    metadata = getattr(backend, "forward_metadata", None)
    if (
        metadata is not None
        and torch.cuda.is_current_stream_capturing()
        and not _is_in_piecewise_or_breakable_cuda_graph()
        and getattr(metadata, "window_locs_src", None) is loc.loc
        and metadata.window_locs is not None
        and pool.WINDOW_SUB_POOL in metadata.window_locs
    ):
        return replace(
            loc,
            window_locs={
                **(loc.window_locs or {}),
                pool.WINDOW_SUB_POOL: metadata.window_locs[pool.WINDOW_SUB_POOL],
            },
        )
    return replace(
        loc,
        window_locs={
            **(loc.window_locs or {}),
            pool.WINDOW_SUB_POOL: pool.translate_loc_from_full_to_swa(loc.loc),
        },
    )


class CurrentBankWindow:
    """The current bank's window slots, shared by one forward's later cycles.

    Every later-cycle slot reads the same query rows over the same window, so
    the slot that runs first, ``builder_layer_id``, builds the slots in every
    forward and the rest reuse them. A breakable prefill graph replays the
    attention eagerly without rerunning the forward around it, so the window
    must not depend on a reset between forwards.
    """

    __slots__ = (
        "builder_layer_id",
        "slots",
        "valid_rows",
        "lengths",
        "leading_in_range",
    )

    def __init__(self, builder_layer_id: Optional[int]):
        self.builder_layer_id = builder_layer_id
        self.reset()

    def reset(self) -> None:
        self.slots = None
        self.valid_rows = None
        self.lengths = None
        self.leading_in_range = None


class PaddedQueryBuffer:
    """The head-padded MLA query one forward's slots assemble in place.

    FlashMLA's sparse kernels run 64 or 128 query heads, more than an attention
    TP rank may hold. A slot writes only its real heads, so the zeros the first
    slot allocates stay in the padding heads for the rest of the forward and
    no slot pads or concatenates its query. The owner must ``reset`` it after
    each forward, as for :class:`CurrentBankWindow`.
    """

    __slots__ = ("query",)

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.query = None

    def take(
        self,
        *,
        num_rows: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """``[num_rows, num_heads, head_dim]``, zero outside what slots wrote."""
        query = self.query
        if query is None:
            query = torch.zeros(
                (num_rows, num_heads, head_dim), dtype=dtype, device=device
            )
            self.query = query
        elif query.shape != (num_rows, num_heads, head_dim):
            raise RuntimeError(
                "GLM LoopLM slots of one forward assemble different query shapes: "
                f"{tuple(query.shape)} vs {(num_rows, num_heads, head_dim)}"
            )
        return query


def _window_slot_ids(backend, slots: torch.Tensor, *, in_window: bool) -> torch.Tensor:
    """``slots``, built from the ids ``req_to_token`` holds, as the sub-pool
    the current bank reads indexes them.

    Both pools keep the sentinels the sparse kernels mask: -1 stays out of
    range (its page is past the table) and the padding row's 0 stays 0.
    """
    runner_ids = backend.runner_ids
    if runner_ids is None or not runner_ids.is_translating:
        if not in_window:
            return slots
        return backend.token_to_kv_pool.translate_loc_from_full_to_swa(slots)
    kind = IdSpaceKind.SLIDING_WINDOW if in_window else IdSpaceKind.FULL
    translated = runner_ids.ids_in(kind, slots.contiguous())
    return torch.where(slots < 0, slots.to(translated.dtype), translated)


def _current_bank_window(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    num_rows: int,
    dtype: torch.dtype,
    leading_in_range: bool,
):
    """``(slots, valid_rows, lengths)``; ``lengths`` counts each row's in-range
    slots (leading the row when ``leading_in_range``), and is 1 for a padding
    row reading slot 0."""
    shared = layer.loop_current_bank
    if (
        shared is not None
        and layer.layer_id != shared.builder_layer_id
        and shared.slots is not None
        and shared.leading_in_range == leading_in_range
    ):
        return shared.slots, shared.valid_rows, shared.lengths
    window = layer.loop_window
    mode = forward_batch.forward_mode
    runner_ids = backend.runner_ids
    if (
        (mode.is_decode_or_idle() or mode.is_target_verify())
        and not is_cp_active(forward_batch)
        and (runner_ids is None or not runner_ids.is_translating)
    ):
        tokens_per_req = (
            forward_batch.spec_info.draft_token_num if mode.is_target_verify() else 1
        )
        in_window = _in_window_pool(backend, layer)
        full_to_swa_map = (
            getattr(backend.token_to_kv_pool, "full_to_swa_index_mapping", None)
            if in_window
            else None
        )
        if tokens_per_req > 0 and (not in_window or full_to_swa_map is not None):
            from sglang.kernels.ops.attention.glm_loop_swa_window import (
                build_glm_loop_swa_window,
                can_use_glm_loop_swa_window,
            )

            if can_use_glm_loop_swa_window(
                req_to_token=backend.req_to_token_pool.req_to_token,
                req_pool_indices=forward_batch.req_pool_indices,
                positions=forward_batch.positions,
                out_cache_loc=forward_batch.out_cache_loc,
                dtype=dtype,
                full_to_swa_map=full_to_swa_map,
            ):
                slots, valid_rows, lengths = build_glm_loop_swa_window(
                    req_to_token=backend.req_to_token_pool.req_to_token,
                    req_pool_indices=forward_batch.req_pool_indices,
                    positions=forward_batch.positions,
                    out_cache_loc=forward_batch.out_cache_loc,
                    num_rows=num_rows,
                    window=window,
                    tokens_per_req=tokens_per_req,
                    dtype=dtype,
                    leading_in_range=leading_in_range,
                    full_to_swa_map=full_to_swa_map,
                )
                if shared is not None:
                    shared.slots, shared.valid_rows, shared.lengths = (
                        slots,
                        valid_rows,
                        lengths,
                    )
                    shared.leading_in_range = leading_in_range
                return slots, valid_rows, lengths
    valid_rows = valid_query_rows(forward_batch, num_rows)
    positions = _padded_positions(
        local_query_rows(forward_batch, forward_batch.positions), num_rows
    )
    slots = build_window_slots(
        req_to_token=backend.req_to_token_pool.req_to_token,
        rows=_padded_rows(
            local_query_rows(forward_batch, request_rows(forward_batch)), num_rows
        ),
        positions=positions,
        valid_rows=valid_rows,
        offsets=backend.loop_window_offsets(window, leading_in_range=leading_in_range),
    )
    # The table keeps -1 (out of range) as -1 and padding slot 0 as 0.
    slots = _window_slot_ids(backend, slots, in_window=_in_window_pool(backend, layer))
    slots = slots.to(dtype)
    lengths = torch.where(valid_rows, (positions + 1).clamp(max=window), 1).to(
        torch.int32
    )
    if shared is not None:
        shared.slots, shared.valid_rows, shared.lengths = slots, valid_rows, lengths
        shared.leading_in_range = leading_in_range
    return slots, valid_rows, lengths


def _ragged_token_ids(backend) -> torch.Tensor:
    """The full-pool ids of every token the batch's requests hold, request by
    request from position 0: the row order a RAGGED Top-K indexes."""
    metadata = backend.forward_metadata
    if metadata.page_table_1_flattened is not None:
        return metadata.page_table_1_flattened
    lens = metadata.indexer_seq_lens_cpu.tolist()
    if not lens:
        return metadata.page_table_1.new_empty((0,))
    return torch.cat([metadata.page_table_1[i, :n] for i, n in enumerate(lens)])


def _ragged_banks(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    prefix_kv: torch.Tensor,
    current_kv: torch.Tensor,
    num_rows: int,
    dtype: torch.dtype,
):
    """``(prefix rows, current rows, window slots, valid_rows)`` of a RAGGED
    prefill over a packed cache: both banks dequantized to bf16 in the
    batch's ragged row order, and each query's causal window over that order.

    The current bank is read back from the cache like the prefix one, so its
    keys carry the same rounding a later chunk or a decode step sees.
    """
    full_ids = _ragged_token_ids(backend)
    # A token past the window has no slot there and is read by no query.
    window_ids = _window_slot_ids(
        backend, full_ids, in_window=_in_window_pool(backend, layer)
    ).clamp_min(0)
    valid_rows = valid_query_rows(forward_batch, num_rows)
    positions = _padded_positions(
        local_query_rows(forward_batch, forward_batch.positions), num_rows
    )
    # Each query's request starts at this row of the ragged order.
    bases = _padded_positions(backend.forward_metadata.topk_indices_offset, num_rows)
    logical = positions.reshape(-1, 1) + backend.loop_window_offsets(
        layer.loop_window, leading_in_range=False
    ).reshape(1, -1)
    slots = torch.where(logical >= 0, logical + bases.reshape(-1, 1), -1)
    slots = torch.where(valid_rows.reshape(-1, 1), slots, 0).to(dtype)
    return (
        gather_packed_kv(prefix_kv, full_ids),
        gather_packed_kv(current_kv, window_ids),
        slots,
        valid_rows,
    )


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
    """Merge prefix and current-window attention with one softmax on ROCm."""
    from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
        triton_sparse_mla_decode_splitk,
    )
    from sglang.kernels.ops.attention.merge_state import merge_attn_banks

    rows = q_nope.shape[0]
    if not rows:
        return q_nope.new_empty((0, layer.tp_q_head_num, layer.v_head_dim))
    current_slots, valid_rows, _ = _current_bank_window(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        num_rows=rows,
        dtype=torch.int32,
        leading_in_range=False,
    )
    stream = int(torch.cuda.current_stream(q_nope.device).cuda_stream)
    workspace = backend._triton_sparse_mla_workspaces.setdefault(stream, [])
    banks = []
    for layer_id, slots in (
        (layer.loop_prefix_layer_id, prefix_slots[:rows]),
        (layer.layer_id, current_slots),
    ):
        kv = backend.kv_layers.read(layer_id).key()
        out, lse = triton_sparse_mla_decode_splitk(
            q_nope=q_nope,
            q_rope=q_rope,
            kv=kv.view(-1, 1, kv.shape[-1]),
            indices=slots.int().unsqueeze(1),
            sm_scale=sm_scale,
            d_v=layer.v_head_dim,
            workspace=workspace,
            return_lse=True,
            natural_lse=True,
        )
        banks.append((out.squeeze(0), lse))
    return merge_attn_banks(*banks[0], *banks[1], valid_rows=valid_rows)


def forward_dual_bank(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_all: torch.Tensor,
    prefix_slots: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
    ragged: bool = False,
) -> torch.Tensor:
    """Run the prefix and current banks and merge them into one softmax.

    ``q_all`` holds ``layer.tp_q_head_num`` real heads, alone or leading a
    query already padded to the kernel's head count. ``prefix_slots`` are
    physical slots, or with ``ragged`` rows of the batch's ragged token order.
    """
    num_rows = q_all.shape[0]
    if num_rows == 0:
        # An idle DP rank still runs every slot for the MoE collectives;
        # the merge cannot launch a zero-row grid.
        return q_all.new_empty((0, layer.tp_q_head_num, v_head_dim))

    window = layer.loop_window
    if prefix_slots.shape[-1] % SPARSE_TOPK_GRANULARITY or (
        window % SPARSE_TOPK_GRANULARITY
    ):
        raise ValueError(
            "GLM LoopLM dual-bank widths must be multiples of "
            f"{SPARSE_TOPK_GRANULARITY} (FlashMLA sparse index width): "
            f"prefix={prefix_slots.shape[-1]}, loop_swa_window={window}"
        )

    prefix_kv = backend.kv_layers.read(layer.loop_prefix_layer_id).key()
    current_kv = backend.kv_layers.read(layer.layer_id).key()
    packed = is_packed_kv(backend, prefix_kv)
    if ragged:
        prefix_kv, current_kv, current_slots, valid_rows = _ragged_banks(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            prefix_kv=prefix_kv,
            current_kv=current_kv,
            num_rows=num_rows,
            dtype=prefix_slots.dtype,
        )
    else:
        current_slots, valid_rows, _ = _current_bank_window(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            num_rows=num_rows,
            dtype=prefix_slots.dtype,
            leading_in_range=False,
        )
        if packed:
            prefix_kv, prefix_slots = dequant_selected(prefix_kv, prefix_slots)
            current_kv, current_slots = dequant_selected(current_kv, current_slots)
    for name, kv_cache in (("prefix", prefix_kv), ("current", current_kv)):
        if kv_cache.dtype == torch.float8_e4m3fn:
            raise NotImplementedError(
                f"GLM LoopLM dual-bank attention reads the {name} bank densely "
                "and needs a bf16 KV cache or packed fp8 rows; an unscaled fp8 "
                "cache is read by trtllm"
            )

    prefix_out, prefix_lse = backend._forward_flashmla_sparse(
        q_all=q_all,
        kv_cache=prefix_kv,
        page_table_1=prefix_slots,
        sm_scale=sm_scale,
        v_head_dim=v_head_dim,
        return_lse=True,
    )
    current_out, current_lse = backend._forward_flashmla_sparse(
        q_all=q_all,
        kv_cache=current_kv,
        page_table_1=current_slots,
        sm_scale=sm_scale,
        v_head_dim=v_head_dim,
        return_lse=True,
    )
    # The legacy sparse kernel reports base-2 statistics; the merge takes
    # natural-log LSEs.
    return _merge_banks(
        backend,
        prefix=(prefix_out, prefix_lse),
        current=(current_out, current_lse),
        num_heads=layer.tp_q_head_num,
        lse_scale=math.log(2.0),
        valid_rows=valid_rows,
    )


def forward_dual_bank_trtllm(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    query: torch.Tensor,
    prefix_slots: torch.Tensor,
    prefix_lens: torch.Tensor,
    attention_kwargs: dict,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The two banks on the trtllm-gen sparse MLA kernel, merged.

    ``query`` is ``[rows, 1, heads, head_dim]`` in the KV cache dtype,
    ``prefix_slots`` the physical Top-K slots with their valid entries leading
    each row, and ``prefix_lens`` their counts (the single-bank seq_lens).
    Caller-supplied ``out`` is supported on SM100+ only.
    """
    num_rows, _, num_heads, _ = query.shape
    if num_rows == 0:
        if out is not None:
            return out
        return torch.empty(
            (0, 1, num_heads, attention_kwargs["kv_lora_rank"]),
            dtype=torch.bfloat16,
            device=query.device,
        )

    current_slots, valid_rows, current_lens = _current_bank_window(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        num_rows=num_rows,
        dtype=prefix_slots.dtype,
        leading_in_range=True,
    )
    banks = [
        _trtllm_sparse_with_lse(
            query=query,
            kv_cache=kv_cache,
            slots=rows,
            lens=lens,
            attention_kwargs=attention_kwargs,
        )
        for (kv_cache, rows), lens in zip(
            _bank_rows(backend, layer, prefix_slots, current_slots),
            (prefix_lens, current_lens),
        )
    ]
    out = _merge_banks(
        backend,
        prefix=banks[0],
        current=banks[1],
        num_heads=num_heads,
        lse_scale=1.0,
        valid_rows=valid_rows,
        out=out.view(num_rows, num_heads, -1) if out is not None else None,
    )
    return out.view(num_rows, 1, num_heads, -1)


def _bank_rows(backend, layer: RadixAttention, prefix_slots, current_slots):
    banks = []
    for layer_id, slots in (
        (layer.loop_prefix_layer_id, prefix_slots),
        (layer.layer_id, current_slots),
    ):
        kv = (
            backend.kv_layers.read(layer_id)
            .key()
            .view(-1, 1, backend.physical_page_size, backend.kv_cache_dim)
        )
        banks.append((kv, slots))
    return banks


def forward_dual_bank_prims_ts(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    query: torch.Tensor,
    prefix_slots: torch.Tensor,
    prefix_lens: torch.Tensor,
    sm_scale: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``[rows, heads, 512]``: both banks in one Prims-TS launch, the window as
    its second pool.

    ``query`` is ``[rows, heads, 576]`` e4m3; ``prefix_slots`` / ``prefix_lens``
    are as in :func:`forward_dual_bank_trtllm`. A padding row gets no keys in
    either bank, so its output is zero.
    """
    num_rows = query.shape[0]
    current_slots, valid_rows, current_lens = _current_bank_window(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        num_rows=num_rows,
        dtype=torch.int32,
        leading_in_range=True,
    )
    prefix_lens = prefix_lens[:num_rows].clamp(max=prefix_slots.shape[1])
    (prefix_kv, prefix_rows), (current_kv, current_rows) = _bank_rows(
        backend, layer, prefix_slots, current_slots
    )
    out, _ = backend._prims_ts.forward(
        q=query,
        kv_cache=prefix_kv,
        indices=prefix_rows,
        lengths=torch.where(valid_rows, prefix_lens, 0),
        sm_scale=sm_scale,
        kv_scale=1.0,
        extra_kv_cache=current_kv,
        extra_indices=current_rows,
        extra_lengths=torch.where(valid_rows, current_lens, 0),
        out=out,
    )
    return out


def _merge_banks(
    backend,
    *,
    prefix: tuple,
    current: tuple,
    num_heads: int,
    lse_scale: float,
    valid_rows: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One softmax over both banks' ``(out, lse)`` real heads, as a contiguous
    ``[rows, num_heads, dim]``; ``lse * lse_scale`` must be natural-log.

    Padding rows read slot 0 in both banks and their logits are dropped.
    Caller-supplied ``out`` is supported on SM100+ only.
    """
    from sglang.kernels.ops.attention.merge_state import merge_attn_banks
    from sglang.srt.layers.attention.merge_state import merge_state

    (prefix_out, prefix_lse), (current_out, current_lse) = prefix, current
    prefix_out, current_out = prefix_out[:, :num_heads], current_out[:, :num_heads]
    prefix_lse, current_lse = prefix_lse[:, :num_heads], current_lse[:, :num_heads]
    if backend.device_sm_major >= 10:
        return merge_attn_banks(
            prefix_out,
            prefix_lse,
            current_out,
            current_lse,
            lse_scale=lse_scale,
            valid_rows=valid_rows,
            out=out,
        )
    if out is not None:
        raise ValueError("caller-supplied merge output requires SM100+")
    # sgl-kernel's SM90 merge_state is built with fast math, which the fused
    # merge does not reproduce; keep that kernel's rounding on Hopper.
    out, _ = merge_state(
        prefix_out.contiguous(),
        (prefix_lse * lse_scale).contiguous(),
        current_out.contiguous(),
        (current_lse * lse_scale).contiguous(),
    )
    return torch.where(valid_rows.reshape(-1, 1, 1), out, 0)


def _trtllm_sparse_with_lse(
    *,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    lens: torch.Tensor,
    attention_kwargs: dict,
):
    """``(out [rows, heads, v_dim], natural-log lse [rows, heads])``, in calls
    of at most the rows the LSE scratch in the workspace fits."""
    import flashinfer.decode

    from sglang.srt.layers.attention.dsa.dsa_dcp import trtllm_rows_per_call

    rows, _, heads, _ = query.shape
    kwargs = dict(attention_kwargs, kv_cache=kv_cache, sparse_mla_top_k=slots.shape[1])
    workspace = kwargs["workspace_buffer"]
    step = trtllm_rows_per_call(
        workspace_bytes=workspace.numel() * workspace.element_size(), heads=heads
    )
    if rows > step:
        kwargs["enable_pdl"] = False
    lse = torch.empty((rows, heads), dtype=torch.float32, device=query.device)
    output = torch.empty(
        (rows, 1, heads, attention_kwargs["kv_lora_rank"]),
        dtype=torch.bfloat16,
        device=query.device,
    )
    for start in range(0, rows, step):
        end = min(start + step, rows)
        flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
            query=query[start:end],
            block_tables=slots[start:end].unsqueeze(1),
            seq_lens=lens[start:end],
            out=output[start:end],
            return_lse=True,
            return_lse_base="basee",
            lse=lse[start:end],
            **kwargs,
        )
    return output.squeeze(1), lse


def _padded_rows(rows: torch.Tensor, num_rows: int) -> torch.Tensor:
    if rows.numel() >= num_rows:
        return rows[:num_rows]
    return torch.nn.functional.pad(rows, (0, num_rows - rows.numel()))


def _padded_positions(positions: torch.Tensor, num_rows: int) -> torch.Tensor:
    if positions.numel() >= num_rows:
        return positions[:num_rows]
    return torch.nn.functional.pad(positions, (0, num_rows - positions.numel()))


def check_dual_bank_supported(
    *,
    layer: RadixAttention,
    dsa_impl: str,
    fused_topk_is_ragged: bool,
    packed_kv: bool = False,
) -> None:
    """Reject the routes whose index space the two banks cannot share.

    A RAGGED transform hands back rows of the batch's gathered KV. Both banks
    follow it only over a packed cache, which flashmla_sparse dequantizes
    in that same row order (``_ragged_banks``).
    """
    supported = (
        ("triton",)
        if get_platform().is_hip
        else ("flashmla_sparse", "trtllm", "prims_ts")
    )
    if dsa_impl not in supported:
        raise NotImplementedError(
            f"GLM LoopLM later cycles run on {' or '.join(supported)}; got "
            f"{dsa_impl!r} for layer {layer.layer_id}"
        )
    if fused_topk_is_ragged and not (packed_kv and dsa_impl == "flashmla_sparse"):
        raise NotImplementedError(
            "GLM LoopLM later cycles need physical Top-K slots; the RAGGED "
            "transform is selected by flashmla_sparse_q8"
        )
