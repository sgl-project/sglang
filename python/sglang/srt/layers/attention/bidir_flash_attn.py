"""Block-bidirectional (prefix-LM) extend attention for FlashAttention (FA3/FA4).

Decomposes a mixed block-bidirectional extend batch into exact native FlashAttention
calls without a per-token custom mask:

1. Fresh state blocks (``prefix == 0``, ``P > 0``) and fresh empty-state prompts
   (``P == 0``): one dense non-causal varlen call over the extend tensors directly.
2. Non-causal KV-cache rows (hybrid ``extra_buffer`` partial-state tails
   ``0 < prefix < P``): one non-causal varlen call against cached state KV.
3. Question blocks (``P > 0``, ``E > P``): grouped by shared cached state block
   ``[0, P)`` so each unique state's KV is gathered once across all questions
   sharing it. One varlen call scores all grouped questions against their shared
   state, one varlen call scores each question against itself, and ``merge_state``
   combines the two outputs via their log-sum-exp.
4. Causal rows (``P < 0``) and retracted output tails (``L > E``): one causal
   varlen call against ``[0, L)``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Tuple

import torch

from sglang.srt.layers.attention.merge_state import merge_state

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv.alloc.runner_ids import ReadTable


def can_use_bidir_flash_dtypes(
    q_dtype: Optional[torch.dtype],
    k_dtype: Optional[torch.dtype],
    v_dtype: Optional[torch.dtype] = None,
) -> bool:
    """Return whether q/KV dtypes are eligible for the FA3/FA4 bidir fast path."""
    if q_dtype not in (torch.float16, torch.bfloat16):
        return False
    if k_dtype != q_dtype:
        return False
    return v_dtype is None or v_dtype == q_dtype


def load_bidir_flash_varlen(
    device_capability: Tuple[int, int],
) -> Tuple[Optional[Callable[..., object]], int]:
    """Load a FlashAttention varlen kernel for block-bidirectional extends.

    Uses FA4 on Blackwell (SM >= 10) and FA3 on Hopper (SM 9), verifying that
    the underlying native kernel implementation is actually loadable (not just
    its lazy Python wrapper). Returns ``(None, 0)`` on older architectures or
    when the kernel package is absent (e.g. aarch64 Hopper without sgl-fa3),
    letting the caller fall back to the masked Triton kernel.
    """
    major = device_capability[0]
    try:
        if major >= 10:
            from sglang.kernels.ops.attention.flash_attention_v4 import (
                is_flash_attention_v4_available,
            )
            from sglang.srt.layers.attention.flashattention_backend import (
                _load_fa4_kernels,
            )

            if not is_flash_attention_v4_available():
                return None, 0
            fn, _, _ = _load_fa4_kernels(device_capability)
            return fn, 4
        if major == 9:
            from sglang.kernels.ops.attention.flash_attention_v3 import (
                _is_fa3_supported,
                _load_fa3_kernels,
                flash_attn_varlen_func,
            )

            if not _is_fa3_supported():
                return None, 0
            kernels = _load_fa3_kernels()
            if not kernels or "flash_attn_varlen_func" not in kernels:
                return None, 0
            return flash_attn_varlen_func, 3
    except Exception:
        return None, 0
    return None, 0


@dataclass
class BidirFlashPlan:
    total_tokens: int

    # Bucket 1: fresh non-causal self-attention directly on extend q, k, v.
    fresh_idx: Optional[torch.Tensor] = None
    fresh_cu: Optional[torch.Tensor] = None
    fresh_max: int = 0
    fresh_is_identity: bool = False

    # Bucket 2: non-causal cross-attention against KV cache (e.g. hybrid state tail).
    nc_kv_q_idx: Optional[torch.Tensor] = None
    nc_kv_cu_q: Optional[torch.Tensor] = None
    nc_kv_slots: Optional[torch.Tensor] = None
    nc_kv_cu_k: Optional[torch.Tensor] = None
    nc_kv_max_q: int = 0
    nc_kv_max_k: int = 0

    # Bucket 3: question blocks [P, E) grouped by shared state [0, P).
    q_idx: Optional[torch.Tensor] = None
    q_is_identity: bool = False
    q_group_cu_q: Optional[torch.Tensor] = None
    q_group_cu_k: Optional[torch.Tensor] = None
    q_group_kv_slots: Optional[torch.Tensor] = None
    q_group_max_q: int = 0
    q_group_max_k: int = 0
    q_self_cu: Optional[torch.Tensor] = None
    q_self_max: int = 0

    # Bucket 4: causal rows (P < 0) and retracted output tails (L > E).
    causal_q_idx: Optional[torch.Tensor] = None
    causal_cu_q: Optional[torch.Tensor] = None
    causal_kv_slots: Optional[torch.Tensor] = None
    causal_cu_k: Optional[torch.Tensor] = None
    causal_max_q: int = 0
    causal_max_k: int = 0


def _cu_seqlens(lens: Sequence[int], device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [0, *itertools.accumulate(lens)], dtype=torch.int32, device=device
    )


def _is_identity(idx: Sequence[int], total: int) -> bool:
    return len(idx) == total and all(i == v for i, v in enumerate(idx))


def plan_bidir_flash_extend(
    *,
    bidir_blocks: Sequence[Tuple[int, int]],
    extend_prefix_lens_cpu: Optional[Sequence[int]],
    extend_seq_lens_cpu: Optional[Sequence[int]],
    bidir_state_group_ids: Optional[Sequence[int]],
    req_pool_indices: Sequence[int],
    req_to_token: torch.Tensor,
    device: torch.device,
    read_source: Optional[ReadTable] = None,
) -> Optional[BidirFlashPlan]:
    """Partition every extend token in a block-bidirectional batch into FA buckets.

    When ``read_source`` (from ``RunnerIds.read_source``) is provided, KV slot
    reads follow its row table and optional ``v2p`` mapping so virtual-id pools
    (``--enable-unified-memory``) address physical KV buffers after page moves.
    """
    if extend_prefix_lens_cpu is None or extend_seq_lens_cpu is None:
        return None
    if read_source is not None:
        assert read_source.entry_page_size == 1, (
            "bidir_prefix_len requires entry_page_size == 1, "
            f"got {read_source.entry_page_size}"
        )

    def _row_slots(lane_idx: int, req_slot: int, length: int) -> torch.Tensor:
        if read_source is None or read_source.ids is req_to_token:
            return req_to_token[req_slot, :length]
        # Prebuilt per-iteration translated table: indexed by batch lane via row_ids.
        return read_source.ids[read_source.row_ids[lane_idx], :length]

    def _finalize_slots(chunks: List[torch.Tensor]) -> torch.Tensor:
        slots = torch.cat(chunks)
        if read_source is not None and read_source.v2p is not None:
            slots = read_source.v2p[slots.to(torch.int64)]
        return slots

    fresh_idx: List[int] = []
    fresh_lens: List[int] = []

    nc_kv_q_idx: List[int] = []
    nc_kv_q_lens: List[int] = []
    nc_kv_k_lens: List[int] = []
    nc_kv_slot_chunks: List[torch.Tensor] = []

    # Ordered by first appearance: group_key -> (rep_lane, rep_req_slot, state_len, [(lo, hi), ...])
    q_groups: dict[object, Tuple[int, int, int, List[Tuple[int, int]]]] = {}

    causal_q_idx: List[int] = []
    causal_q_lens: List[int] = []
    causal_k_lens: List[int] = []
    causal_slot_chunks: List[torch.Tensor] = []

    off = 0
    for i, ((state_end, question_end), prefix_len, ext_len, req_slot) in enumerate(
        zip(
            bidir_blocks,
            extend_prefix_lens_cpu,
            extend_seq_lens_cpu,
            req_pool_indices,
        )
    ):
        seq_len = prefix_len + ext_len
        if ext_len == 0:
            continue
        if state_end < 0:
            causal_q_idx.extend(range(off, off + ext_len))
            causal_q_lens.append(ext_len)
            causal_k_lens.append(seq_len)
            causal_slot_chunks.append(_row_slots(i, req_slot, seq_len))
            off += ext_len
            continue

        # 1. State tokens [prefix_len, min(state_end, seq_len))
        s_hi = min(state_end, seq_len)
        if prefix_len < s_hi:
            n_state = s_hi - prefix_len
            if prefix_len == 0:
                fresh_idx.extend(range(off, off + n_state))
                fresh_lens.append(n_state)
            else:
                nc_kv_q_idx.extend(range(off, off + n_state))
                nc_kv_q_lens.append(n_state)
                nc_kv_k_lens.append(s_hi)
                nc_kv_slot_chunks.append(_row_slots(i, req_slot, s_hi))

        # 2. Question tokens [max(prefix_len, state_end), min(question_end, seq_len))
        q_lo = max(prefix_len, state_end)
        q_hi = min(question_end, seq_len)
        if q_lo < q_hi:
            n_q = q_hi - q_lo
            tok_lo = off + (q_lo - prefix_len)
            tok_hi = tok_lo + n_q
            if state_end == 0:
                if prefix_len == 0:
                    fresh_idx.extend(range(tok_lo, tok_hi))
                    fresh_lens.append(n_q)
                else:
                    nc_kv_q_idx.extend(range(tok_lo, tok_hi))
                    nc_kv_q_lens.append(n_q)
                    nc_kv_k_lens.append(q_hi)
                    nc_kv_slot_chunks.append(_row_slots(i, req_slot, q_hi))
            elif prefix_len <= state_end:
                gid = (
                    bidir_state_group_ids[i]
                    if bidir_state_group_ids is not None
                    and bidir_state_group_ids[i] >= 0
                    else ("req", i)
                )
                entry = q_groups.get(gid)
                if entry is None:
                    q_groups[gid] = (i, req_slot, state_end, [(tok_lo, tok_hi)])
                else:
                    entry[3].append((tok_lo, tok_hi))
            else:
                # Defensive path for prefix_len > state_end (synthetic tests).
                nc_kv_q_idx.extend(range(tok_lo, tok_hi))
                nc_kv_q_lens.append(n_q)
                nc_kv_k_lens.append(q_hi)
                nc_kv_slot_chunks.append(_row_slots(i, req_slot, q_hi))

        # 3. Retracted re-prefilled output tokens [max(prefix_len, question_end), seq_len)
        t_lo = max(prefix_len, question_end)
        if t_lo < seq_len:
            n_tail = seq_len - t_lo
            tok_lo = off + (t_lo - prefix_len)
            causal_q_idx.extend(range(tok_lo, tok_lo + n_tail))
            causal_q_lens.append(n_tail)
            causal_k_lens.append(seq_len)
            causal_slot_chunks.append(_row_slots(i, req_slot, seq_len))

        off += ext_len

    plan = BidirFlashPlan(total_tokens=off)

    if fresh_lens:
        plan.fresh_is_identity = _is_identity(fresh_idx, off)
        plan.fresh_idx = (
            None
            if plan.fresh_is_identity
            else torch.tensor(fresh_idx, dtype=torch.int64, device=device)
        )
        plan.fresh_cu = _cu_seqlens(fresh_lens, device)
        plan.fresh_max = max(fresh_lens)

    if nc_kv_q_lens:
        plan.nc_kv_q_idx = torch.tensor(nc_kv_q_idx, dtype=torch.int64, device=device)
        plan.nc_kv_cu_q = _cu_seqlens(nc_kv_q_lens, device)
        plan.nc_kv_cu_k = _cu_seqlens(nc_kv_k_lens, device)
        plan.nc_kv_slots = _finalize_slots(nc_kv_slot_chunks)
        plan.nc_kv_max_q = max(nc_kv_q_lens)
        plan.nc_kv_max_k = max(nc_kv_k_lens)

    if q_groups:
        q_idx_list: List[int] = []
        q_group_q_lens: List[int] = []
        q_group_k_lens: List[int] = []
        q_group_slot_chunks: List[torch.Tensor] = []
        q_self_lens: List[int] = []
        for rep_lane, rep_slot, state_len, spans in q_groups.values():
            group_q = 0
            for lo, hi in spans:
                q_idx_list.extend(range(lo, hi))
                q_self_lens.append(hi - lo)
                group_q += hi - lo
            q_group_q_lens.append(group_q)
            q_group_k_lens.append(state_len)
            q_group_slot_chunks.append(_row_slots(rep_lane, rep_slot, state_len))
        plan.q_is_identity = _is_identity(q_idx_list, off)
        plan.q_idx = (
            None
            if plan.q_is_identity
            else torch.tensor(q_idx_list, dtype=torch.int64, device=device)
        )
        plan.q_group_cu_q = _cu_seqlens(q_group_q_lens, device)
        plan.q_group_cu_k = _cu_seqlens(q_group_k_lens, device)
        plan.q_group_kv_slots = _finalize_slots(q_group_slot_chunks)
        plan.q_group_max_q = max(q_group_q_lens)
        plan.q_group_max_k = max(q_group_k_lens)
        plan.q_self_cu = _cu_seqlens(q_self_lens, device)
        plan.q_self_max = max(q_self_lens)

    if causal_q_lens:
        plan.causal_q_idx = torch.tensor(causal_q_idx, dtype=torch.int64, device=device)
        plan.causal_cu_q = _cu_seqlens(causal_q_lens, device)
        plan.causal_cu_k = _cu_seqlens(causal_k_lens, device)
        plan.causal_kv_slots = _finalize_slots(causal_slot_chunks)
        plan.causal_max_q = max(causal_q_lens)
        plan.causal_max_k = max(causal_k_lens)

    return plan


def _kv_view_3d(buf: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    if buf.ndim == 3 and buf.shape[1] == num_heads and buf.shape[2] == head_dim:
        return buf
    return buf.view(-1, num_heads, head_dim)


def _fa_output(result) -> torch.Tensor:
    return result[0] if isinstance(result, tuple) else result


def _fa_output_and_lse(result) -> Tuple[torch.Tensor, torch.Tensor]:
    return result[0], result[1]


class BidirKvGatherWorkspace:
    """Reusable staging buffer for gathered K/V slices in bidir FA extend.

    Avoids per-layer dynamic allocations when gathering cached KV rows into
    contiguous varlen tensors for FlashAttention.
    """

    def __init__(self) -> None:
        self._k_buf: Optional[torch.Tensor] = None
        self._v_buf: Optional[torch.Tensor] = None

    def gather(
        self,
        key_cache_3d: torch.Tensor,
        value_cache_3d: torch.Tensor,
        kv_slots: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = kv_slots.shape[0]
        k_tail = key_cache_3d.shape[1:]
        v_tail = value_cache_3d.shape[1:]
        if (
            self._k_buf is None
            or self._k_buf.shape[0] < n
            or self._k_buf.shape[1:] != k_tail
            or self._k_buf.dtype != key_cache_3d.dtype
            or self._k_buf.device != key_cache_3d.device
        ):
            self._k_buf = torch.empty(
                (n, *k_tail), dtype=key_cache_3d.dtype, device=key_cache_3d.device
            )
        if (
            self._v_buf is None
            or self._v_buf.shape[0] < n
            or self._v_buf.shape[1:] != v_tail
            or self._v_buf.dtype != value_cache_3d.dtype
            or self._v_buf.device != value_cache_3d.device
        ):
            self._v_buf = torch.empty(
                (n, *v_tail), dtype=value_cache_3d.dtype, device=value_cache_3d.device
            )
        idx = (
            kv_slots
            if kv_slots.dtype in (torch.int32, torch.int64)
            else kv_slots.to(torch.int64)
        )
        k_out = self._k_buf[:n]
        v_out = self._v_buf[:n]
        torch.index_select(key_cache_3d, 0, idx, out=k_out)
        torch.index_select(value_cache_3d, 0, idx, out=v_out)
        return k_out, v_out


def _prepare_kv_cache_call(
    q_sub: torch.Tensor,
    key_cache_3d: torch.Tensor,
    value_cache_3d: torch.Tensor,
    kv_slots: torch.Tensor,
    num_seqs: int,
    *,
    layer,
    ver: int,
    fa4_casts_fp8_kv: bool,
    kv_workspace: Optional[BidirKvGatherWorkspace] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    if kv_workspace is not None:
        k_sub, v_sub = kv_workspace.gather(key_cache_3d, value_cache_3d, kv_slots)
    else:
        k_sub = key_cache_3d[kv_slots]
        v_sub = value_cache_3d[kv_slots]
    if k_sub.dtype == q_sub.dtype:
        return q_sub, k_sub, v_sub, {}
    descale = {}
    if layer.k_scale is not None:
        shape = (num_seqs, layer.tp_k_head_num)
        descale["k_descale"] = layer.k_scale.expand(shape)
        descale["v_descale"] = layer.v_scale.expand(shape)
    if ver == 4 and fa4_casts_fp8_kv:
        return q_sub, k_sub, v_sub, descale
    if ver == 3 and layer.head_dim <= 256:
        return q_sub.to(k_sub.dtype), k_sub, v_sub, descale
    # Fallback when the kernel does not consume FP8 KV directly: dequantize gathered KV.
    k_out = k_sub.to(q_sub.dtype)
    v_out = v_sub.to(q_sub.dtype)
    if layer.k_scale is not None:
        k_out = k_out * layer.k_scale.view(1, -1, 1).to(q_sub.dtype)
        v_out = v_out * layer.v_scale.view(1, -1, 1).to(q_sub.dtype)
    return q_sub, k_out, v_out, {}


def forward_bidir_flash_extend(
    *,
    plan: BidirFlashPlan,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    layer,
    flash_attn_varlen_func: Callable[..., object],
    ver: int,
    fa4_casts_fp8_kv: bool = False,
    num_splits: int = 0,
    out: Optional[torch.Tensor] = None,
    kv_workspace: Optional[BidirKvGatherWorkspace] = None,
) -> torch.Tensor:
    """Run block-bidirectional extend attention using native FlashAttention varlen calls."""
    qk_dim = getattr(layer, "qk_head_dim", layer.head_dim)
    v_dim = layer.v_head_dim
    out_dtype = out.dtype if out is not None else q.dtype
    q3 = q.contiguous().view(-1, layer.tp_q_head_num, qk_dim)
    k3 = k.contiguous().view(-1, layer.tp_k_head_num, qk_dim)
    v3 = v.contiguous().view(-1, layer.tp_v_head_num, v_dim)
    key_cache_3d = _kv_view_3d(key_cache, layer.tp_k_head_num, qk_dim)
    value_cache_3d = _kv_view_3d(value_cache, layer.tp_v_head_num, v_dim)

    softcap = (layer.logit_cap or None) if ver == 4 else (layer.logit_cap or 0.0)
    # FA4 SM100 head_dim >= 256 forward kernels do not support SplitKV.
    effective_num_splits = 1 if ver == 4 and max(qk_dim, v_dim) >= 256 else num_splits
    common = {
        "softmax_scale": layer.scaling,
        "softcap": softcap,
        "num_splits": effective_num_splits,
    }
    if layer.pack_gqa is not None:
        common["pack_gqa"] = layer.pack_gqa

    total_rows = q3.shape[0]
    n = plan.total_tokens
    is_padded = total_rows > n

    def _finish_fast_path(active_out: torch.Tensor) -> torch.Tensor:
        res = active_out.to(out_dtype).view(-1, layer.tp_q_head_num * v_dim)
        if out is not None:
            (out[:n] if is_padded else out).copy_(res)
            return out
        if is_padded:
            full = torch.empty(
                (total_rows, layer.tp_q_head_num * v_dim),
                dtype=out_dtype,
                device=q3.device,
            )
            full[:n].copy_(res)
            return full
        return res

    # Fast path 1: pure fresh state-only (or empty-state) batch.
    if plan.fresh_is_identity:
        q_in, k_in, v_in = (q3[:n], k3[:n], v3[:n]) if is_padded else (q3, k3, v3)
        fresh_out = _fa_output(
            flash_attn_varlen_func(
                q=q_in,
                k=k_in,
                v=v_in,
                cu_seqlens_q=plan.fresh_cu,
                cu_seqlens_k=plan.fresh_cu,
                max_seqlen_q=plan.fresh_max,
                max_seqlen_k=plan.fresh_max,
                causal=False,
                **common,
            )
        )
        return _finish_fast_path(fresh_out)

    # Fast path 2: pure grouped cached-state question batch (zero q/k/v gather or o scatter).
    if plan.q_is_identity:
        q_in, k_in, v_in = (q3[:n], k3[:n], v3[:n]) if is_padded else (q3, k3, v3)
        q_s, k_s, v_s, descale = _prepare_kv_cache_call(
            q_in,
            key_cache_3d,
            value_cache_3d,
            plan.q_group_kv_slots,
            plan.q_group_cu_k.numel() - 1,
            layer=layer,
            ver=ver,
            fa4_casts_fp8_kv=fa4_casts_fp8_kv,
            kv_workspace=kv_workspace,
        )
        o_state, lse_state = _fa_output_and_lse(
            flash_attn_varlen_func(
                q=q_s,
                k=k_s,
                v=v_s,
                cu_seqlens_q=plan.q_group_cu_q,
                cu_seqlens_k=plan.q_group_cu_k,
                max_seqlen_q=plan.q_group_max_q,
                max_seqlen_k=plan.q_group_max_k,
                causal=False,
                return_softmax_lse=True,
                **descale,
                **common,
            )
        )
        o_self, lse_self = _fa_output_and_lse(
            flash_attn_varlen_func(
                q=q_in,
                k=k_in,
                v=v_in,
                cu_seqlens_q=plan.q_self_cu,
                cu_seqlens_k=plan.q_self_cu,
                max_seqlen_q=plan.q_self_max,
                max_seqlen_k=plan.q_self_max,
                causal=False,
                return_softmax_lse=True,
                **common,
            )
        )
        merged, _ = merge_state(
            o_state.to(q_in.dtype),
            lse_state.T.contiguous(),
            o_self.to(q_in.dtype),
            lse_self.T.contiguous(),
        )
        return _finish_fast_path(merged)

    o3 = (
        out.view(-1, layer.tp_q_head_num, v_dim)
        if out is not None
        else torch.empty(
            (total_rows, layer.tp_q_head_num, v_dim),
            dtype=out_dtype,
            device=q3.device,
        )
    )

    # Bucket 1: fresh state / empty-state self-attention.
    if plan.fresh_cu is not None:
        bucket_out = _fa_output(
            flash_attn_varlen_func(
                q=q3[plan.fresh_idx],
                k=k3[plan.fresh_idx],
                v=v3[plan.fresh_idx],
                cu_seqlens_q=plan.fresh_cu,
                cu_seqlens_k=plan.fresh_cu,
                max_seqlen_q=plan.fresh_max,
                max_seqlen_k=plan.fresh_max,
                causal=False,
                **common,
            )
        )
        o3.index_copy_(0, plan.fresh_idx, bucket_out.to(o3.dtype))

    # Bucket 2: non-causal KV-cache rows (hybrid partial-state tail).
    if plan.nc_kv_cu_q is not None:
        q_nc, k_nc, v_nc, descale = _prepare_kv_cache_call(
            q3[plan.nc_kv_q_idx],
            key_cache_3d,
            value_cache_3d,
            plan.nc_kv_slots,
            plan.nc_kv_cu_k.numel() - 1,
            layer=layer,
            ver=ver,
            fa4_casts_fp8_kv=fa4_casts_fp8_kv,
            kv_workspace=kv_workspace,
        )
        bucket_out = _fa_output(
            flash_attn_varlen_func(
                q=q_nc,
                k=k_nc,
                v=v_nc,
                cu_seqlens_q=plan.nc_kv_cu_q,
                cu_seqlens_k=plan.nc_kv_cu_k,
                max_seqlen_q=plan.nc_kv_max_q,
                max_seqlen_k=plan.nc_kv_max_k,
                causal=False,
                **descale,
                **common,
            )
        )
        o3.index_copy_(0, plan.nc_kv_q_idx, bucket_out.to(o3.dtype))

    # Bucket 3: grouped shared-state question blocks + per-question self + LSE merge.
    if plan.q_group_cu_q is not None:
        q_sub = q3[plan.q_idx]
        q_s, k_s, v_s, descale = _prepare_kv_cache_call(
            q_sub,
            key_cache_3d,
            value_cache_3d,
            plan.q_group_kv_slots,
            plan.q_group_cu_k.numel() - 1,
            layer=layer,
            ver=ver,
            fa4_casts_fp8_kv=fa4_casts_fp8_kv,
            kv_workspace=kv_workspace,
        )
        o_state, lse_state = _fa_output_and_lse(
            flash_attn_varlen_func(
                q=q_s,
                k=k_s,
                v=v_s,
                cu_seqlens_q=plan.q_group_cu_q,
                cu_seqlens_k=plan.q_group_cu_k,
                max_seqlen_q=plan.q_group_max_q,
                max_seqlen_k=plan.q_group_max_k,
                causal=False,
                return_softmax_lse=True,
                **descale,
                **common,
            )
        )
        o_self, lse_self = _fa_output_and_lse(
            flash_attn_varlen_func(
                q=q_sub,
                k=k3[plan.q_idx],
                v=v3[plan.q_idx],
                cu_seqlens_q=plan.q_self_cu,
                cu_seqlens_k=plan.q_self_cu,
                max_seqlen_q=plan.q_self_max,
                max_seqlen_k=plan.q_self_max,
                causal=False,
                return_softmax_lse=True,
                **common,
            )
        )
        merged, _ = merge_state(
            o_state.to(o3.dtype),
            lse_state.T.contiguous(),
            o_self.to(o3.dtype),
            lse_self.T.contiguous(),
        )
        o3.index_copy_(0, plan.q_idx, merged.to(o3.dtype))

    # Bucket 4: causal rows and retracted output tails.
    if plan.causal_cu_q is not None:
        q_c, k_c, v_c, descale = _prepare_kv_cache_call(
            q3[plan.causal_q_idx],
            key_cache_3d,
            value_cache_3d,
            plan.causal_kv_slots,
            plan.causal_cu_k.numel() - 1,
            layer=layer,
            ver=ver,
            fa4_casts_fp8_kv=fa4_casts_fp8_kv,
            kv_workspace=kv_workspace,
        )
        bucket_out = _fa_output(
            flash_attn_varlen_func(
                q=q_c,
                k=k_c,
                v=v_c,
                cu_seqlens_q=plan.causal_cu_q,
                cu_seqlens_k=plan.causal_cu_k,
                max_seqlen_q=plan.causal_max_q,
                max_seqlen_k=plan.causal_max_k,
                causal=True,
                **descale,
                **common,
            )
        )
        o3.index_copy_(0, plan.causal_q_idx, bucket_out.to(o3.dtype))

    return out if out is not None else o3.view(-1, layer.tp_q_head_num * v_dim)
