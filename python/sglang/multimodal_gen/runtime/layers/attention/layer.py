# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
import functools
import os
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any, Literal, Type
from weakref import WeakKeyDictionary

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
from sglang.kernels.ops.diffusion import (
    build_inv_indices,
    fused_pack_qkv,
    fused_pack_segmented_qkv,
    fused_scatter_to_padded,
)
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime import server_args as server_args_module
from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
    get_current_replay_token,
)
from sglang.multimodal_gen.runtime.distributed.communication_op import (
    kv_gather_parallel_all_gather,
    sequence_model_parallel_all_gather,
    sequence_model_parallel_all_to_all_4D,
    ulysses_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_kv_gather import (
    ENABLED as _IPC_KV_GATHER_ENABLED,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_kv_gather import (
    ipc_kv_gather as _ipc_kv_gather,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_kv_gather_ctx,
    get_ring_parallel_rank,
    get_ring_parallel_world_size,
    get_sequence_parallel_world_size,
    get_sp_group,
    get_sp_parallel_rank,
    get_sp_world_size,
    get_ulysses_ctx,
    get_ulysses_parallel_rank,
    get_ulysses_parallel_world_size,
)
from sglang.multimodal_gen.runtime.layers.attention.autotune import (
    install as install_attention_backend_autotune,
)
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    flash_attn as _fa_backend,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionImpl,
    wrap_attention_impl_forward,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.skip_softmax import (
    get_request_skip_softmax_params,
)

# a module import: it imports this package back, so its names resolve at call time
from sglang.multimodal_gen.runtime.layers.attention.parallel import ulysses_fp8_exchange
from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
    _expand_kv_heads_for_ulysses,
    _ipc_input_a2a_qkv,
    _merge_attention_partials,
    _pad_heads_for_ulysses,
    _ring_attention_varlen,
    _usp_input_all_to_all,
    _usp_input_all_to_all_qkv,
    _usp_input_all_to_all_varlen,
    _usp_output_all_to_all,
    _usp_output_all_to_all_varlen,
    ring_attn,
    ulysses_attention_in_format,
    ulysses_head_group_pipelined_attention,
    uncached_a2a_staging,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    get_attn_backend,
    get_component_attn_backend_context,
    get_global_forced_attn_backend,
)
from sglang.multimodal_gen.runtime.layers.attention.turbo_layer import (
    async_a2a_communicate,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    ForwardContext,
    get_forward_context,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.utils.precision import get_compute_dtype
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)

_PYTORCH_DEFAULT_CUDA_SDP_BACKENDS = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]

# Set ``SGLANG_VARLEN_FA=0`` to disable the varlen FA fast path in
# USPAttention masked branch and fall back to SDPA.
_VARLEN_FA_ENABLED = os.environ.get("SGLANG_VARLEN_FA", "1") != "0"

# Attention backends whose ``attn_impl`` serves unpadded dense / varlen CUDA
# FP16/BF16 attention directly, avoiding PyTorch SDPA's slow dense-mask
# cutlassF fallback on Blackwell (SM100/SM103/SM120) and Hopper (SM90).
_VARLEN_ATTN_IMPL_BACKENDS = frozenset(
    {
        AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        AttentionBackendEnum.TORCH_CUDNN_SDPA,
        AttentionBackendEnum.FLASHINFER_CUTE_DSL,
    }
)

# Set ``SGLANG_DIFFUSION_DISABLE_SP_PAD_MASK=1`` to drop the SP tail-pad mask
# and run dense attention on the padded layout.
_SP_PAD_MASK_DISABLED = envs.SGLANG_DIFFUSION_DISABLE_SP_PAD_MASK

# Backends the head-group pipeline runs against: each computes a head
# independently, so a head group comes out as those heads do in the full call.
# Supported backends: FlashAttention (Hopper), cuDNN SDPA (Blackwell),
# SubBlock sparse attention, and AITER (ROCm, with SGLANG_DIFFUSION_SDMA_A2A=1).
PIPELINED_ATTENTION_BACKENDS = (
    AttentionBackendEnum.FA,
    AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
    AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN,
    AttentionBackendEnum.FLASHINFER_CUTE_DSL,
    AttentionBackendEnum.AITER,
)


def supports_pipelined_attention(
    backend: AttentionBackendEnum, impl: AttentionImpl, device: torch.device
) -> bool:
    if backend not in PIPELINED_ATTENTION_BACKENDS:
        return False
    if backend is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN:
        # Prepared Sage opt-in quantizes before A2A in _minimax_h3_attention_core_impl.
        if getattr(impl.schedule, "quantize_before_a2a", False):
            return False
        # SpargeAttention's SM90 Sage kernels launch on the default CUDA stream.
        if (
            impl.schedule.compute_mode == "sage_fp8"
            and torch.cuda.get_device_capability(device) == (9, 0)
        ):
            return False
    return True


_Fp8ShardKey = tuple[int, torch.Size, tuple[int, ...], torch.dtype]
_Fp8ExchangeKey = tuple[_Fp8ShardKey, _Fp8ShardKey, _Fp8ShardKey, torch.device, int]


# Key on address and layout, not Tensor objects;
# forward_qk_filled() callers rebuild views, and same-ptr views can differ.
def _fp8_exchange_key(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, world: int
) -> _Fp8ExchangeKey:
    return (
        (q.data_ptr(), q.shape, q.stride(), q.dtype),
        (k.data_ptr(), k.shape, k.stride(), k.dtype),
        (v.data_ptr(), v.shape, v.stride(), v.dtype),
        q.device,
        world,
    )


def _ulysses_pipeline_groups(
    layer: "USPAttention", q: torch.Tensor, k: torch.Tensor
) -> int | None:
    groups = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
    if (
        groups in (0, 1)
        or not q.is_cuda
        or envs.SGLANG_DIFFUSION_FLASHINFER_ULYSSES
        or not supports_pipelined_attention(layer.backend, layer.attn_impl, q.device)
        or torch.compiler.is_compiling()
        or _is_2d_ulysses_kv_gather()
        or k.shape[2] % get_ulysses_parallel_world_size() != 0
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    return groups


_MAX_TRANSIENT_VERIFY_RETRIES = 3
_TRANSIENT_VERIFY_RETRIES: WeakKeyDictionary[Any, tuple[int, dict[Any, int]]] = (
    WeakKeyDictionary()
)


def get_pipeline_routing_decision(
    impl: AttentionImpl,
    *,
    batch: int,
    sq: int,
    skv: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    value_head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> str | None:
    """Return the rank-consistent effective kernel route for Ulysses pipelining.

    Scopes pipeline verification and decline caches to the sequential call's
    active kernel choice (for example exact vs lossless) without consulting
    rank-local fallback state.
    """
    resolver = getattr(impl, "pipeline_routing_decision", None)
    if resolver is None:
        return None
    return resolver(
        batch=batch,
        sq=sq,
        skv=skv,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        value_head_dim=value_head_dim,
        dtype=dtype,
        device=device,
    )


def reconcile_transient_verification_mismatch(
    ipc_state: Any,
    newly_mismatched: set[Any],
    *,
    had_transient_fallback: bool,
) -> bool:
    """Keep a pipeline verifiable when first-sight mismatch stemmed from a transient fallback.

    Called only when ``_first_sight`` just added ``newly_mismatched`` on every
    rank identically (zero cost on steady-state or passing verification calls).
    All ranks agree on whether any rank hit a transient fallback so every rank
    either retries verification together or keeps the mismatch together.
    """
    if not newly_mismatched:
        return False
    group = getattr(ipc_state, "group", None)
    if (
        group is not None
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        device = (
            torch.cuda.current_device()
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        flag = torch.tensor(
            [int(had_transient_fallback)], dtype=torch.int32, device=device
        )
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MAX, group=group
        )
        any_fallback = bool(flag.item())
    else:
        any_fallback = had_transient_fallback
    if not any_fallback:
        return False

    mismatched_id = id(ipc_state.mismatched)
    stored = _TRANSIENT_VERIFY_RETRIES.get(ipc_state)
    if stored is None or stored[0] != mismatched_id:
        counts: dict[Any, int] = {}
        _TRANSIENT_VERIFY_RETRIES[ipc_state] = (mismatched_id, counts)
    else:
        counts = stored[1]

    cleared = False
    for item in newly_mismatched:
        attempt = counts.get(item, 0) + 1
        counts[item] = attempt
        if attempt <= _MAX_TRANSIENT_VERIFY_RETRIES:
            ipc_state.mismatched.discard(item)
            cleared = True
    return cleared


def _resolve_sp_attention_mode(
    *, causal: bool, sparse_backend: bool
) -> tuple[str, bool]:
    """Resolve one layer's SP exchange; returns (mode, is_auto).

    ``kv_gather_degree > 1`` selects the gather exchange for the SP rows. Auto
    fallback to 1D Ulysses is allowed only when ``ulysses_degree == sp_degree``
    (the 1D ``sp=2`` auto-default alias); 2D or explicit K/V-gather fails closed.
    """
    from sglang.multimodal_gen.runtime.server_args import get_global_server_args

    args = get_global_server_args()
    if args.kv_gather_degree <= 1:
        return "ulysses", False
    can_fallback_to_ulysses = (
        args.sp_split_auto and args.ulysses_degree == args.sp_degree
    )
    if causal or sparse_backend:
        if can_fallback_to_ulysses:
            return "ulysses", True
        if causal:
            raise ValueError("K/V-gather SP does not support causal attention.")
        raise NotImplementedError(
            "K/V-gather SP does not support sparse attention backends."
        )
    return "kv_gather", args.sp_split_auto


def _is_2d_ulysses_kv_gather() -> bool:
    kv_ws, _ = get_kv_gather_ctx()
    u_ws, _ = get_ulysses_ctx()
    return kv_ws > 1 and u_ws > 1 and kv_ws < get_sequence_parallel_world_size()


def _can_fallback_kv_gather_to_ulysses(is_auto: bool) -> bool:
    if not is_auto:
        return False
    u_ws, _ = get_ulysses_ctx()
    return u_ws == get_sequence_parallel_world_size()


def _slice_replicated_kv_for_ulysses(
    k_rep: torch.Tensor,
    v_rep: torch.Tensor,
    num_q_heads: int,
    u_size: int,
    u_rank: int,
    kv_h_local: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    k_rep, v_rep = _expand_kv_heads_for_ulysses(
        k_rep, v_rep, num_q_heads, u_size, head_dim=2
    )
    if kv_h_local is None:
        kv_h_local = k_rep.shape[2] // u_size
    kv_h_start = u_rank * kv_h_local
    return (
        k_rep[:, :, kv_h_start : kv_h_start + kv_h_local, :].contiguous(),
        v_rep[:, :, kv_h_start : kv_h_start + kv_h_local, :].contiguous(),
    )


def _repeat_kv_for_sdpa_bhsd(
    q_: torch.Tensor, k_: torch.Tensor, v_: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if q_.shape[1] == k_.shape[1]:
        return k_, v_
    if q_.shape[1] % k_.shape[1] != 0:
        raise ValueError(
            f"Query heads ({q_.shape[1]}) must be divisible by KV heads ({k_.shape[1]})."
        )
    repeat_factor = q_.shape[1] // k_.shape[1]
    return (
        k_.repeat_interleave(repeat_factor, dim=1),
        v_.repeat_interleave(repeat_factor, dim=1),
    )


def _pack_qkv_for_indices(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if q.shape == k.shape == v.shape:
        return fused_pack_qkv(q, k, v, indices)
    return (
        q.reshape(-1, *q.shape[2:]).index_select(0, indices),
        k.reshape(-1, *k.shape[2:]).index_select(0, indices),
        v.reshape(-1, *v.shape[2:]).index_select(0, indices),
    )


def _normalize_kv_gather_mask(
    attn_mask: torch.Tensor | None,
    attn_mask_meta: dict | None,
    *,
    batch_size: int,
    local_q_len: int,
    device: torch.device,
    num_replicated_prefix: int = 0,
    num_replicated_suffix: int = 0,
) -> tuple[torch.Tensor, bool]:
    explicit_mask = attn_mask is not None
    if attn_mask is None:
        local_pad = int(attn_mask_meta.get("local_pad", 0))
        mask = torch.ones((batch_size, local_q_len), dtype=torch.bool, device=device)
        if local_pad:
            if num_replicated_suffix:
                mask[
                    :, -(num_replicated_suffix + local_pad) : -num_replicated_suffix
                ] = False
            else:
                mask[:, -local_pad:] = False
        elif not num_replicated_prefix and not num_replicated_suffix:
            pad_start = attn_mask_meta.get("pad_start", attn_mask_meta.get("gap_start"))
            pad_end = attn_mask_meta.get("pad_end", attn_mask_meta.get("gap_end"))
            if pad_start is not None and pad_end is not None:
                row0 = get_sp_parallel_rank() * local_q_len
                lo = max(int(pad_start) - row0, 0)
                hi = min(int(pad_end) - row0, local_q_len)
                if hi > lo:
                    mask[:, lo:hi] = False
        return mask, False
    if attn_mask.dim() != 2:
        raise NotImplementedError(
            "K/V-gather SP masked attention expects a [B, S_local] mask."
        )
    if attn_mask.dtype not in (torch.bool, torch.uint8, torch.int32, torch.int64):
        raise NotImplementedError(
            "K/V-gather SP supports boolean or integer padding masks."
        )
    return attn_mask.to(dtype=torch.bool), explicit_mask


def _is_npu_tensor(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "npu"


def _kv_gather_unsupported_reason(
    *,
    qkv_pre_all_to_all: bool,
    replicated_mode_count: int,
    attn_mask: torch.Tensor | None,
    num_replicated_kv_prefix: int,
    query_len: int,
) -> str | None:
    """Call shapes the gather path does not take; explicit mode fails closed
    on these, auto falls back to the Ulysses exchange for the call."""
    if qkv_pre_all_to_all:
        return (
            "K/V-gather SP expects sequence-sharded Q/K/V; "
            "caller-side pre-all-to-all is Ulysses-only."
        )
    if replicated_mode_count > 1:
        return "K/V-gather SP supports at most one replicated-token mode per call."
    if attn_mask is not None:
        if num_replicated_kv_prefix:
            return "K/V-gather SP masked attention does not support a KV-only prefix."
        if attn_mask.dim() != 2:
            return "K/V-gather SP masked attention expects a [B, S_local] mask."
        if torch.is_floating_point(attn_mask):
            return "K/V-gather SP supports boolean or integer padding masks."
        # the gather path reads the mask as the local rows of one sequence: its
        # keys after the gather, and the query rows to zero. A cross-attention
        # key mask has another length
        if attn_mask.shape[1] != query_len:
            return "K/V-gather SP masked attention expects one mask row per query row."
    return None


def _count_active_replicated_modes(
    num_replicated_prefix: int,
    num_replicated_suffix: int,
    num_replicated_kv_prefix: int,
) -> int:
    """Count active replicated-token modes without adding symbolic booleans."""
    return sum(
        int(value > 0)
        for value in (
            num_replicated_prefix,
            num_replicated_suffix,
            num_replicated_kv_prefix,
        )
    )


def prepare_sdpa_mask(
    mask: torch.Tensor, *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    mask = mask.to(device=device)
    if torch.is_floating_point(mask):
        mask = mask.to(dtype=dtype)
        if mask.dim() == 2:
            mask = mask[:, None, None, :]
        elif mask.dim() == 3:
            mask = mask[:, None, :, :]
        return mask

    mask = mask.to(dtype=dtype)
    if mask.dim() == 2:
        mask = mask[:, None, None, :]
    elif mask.dim() == 3:
        mask = mask[:, None, :, :]
    return (mask - 1.0) * torch.finfo(dtype).max


def blocked_mask_from_sdpa_mask(mask: torch.Tensor) -> torch.Tensor:
    """Invert an SDPA attention mask into the boolean mask fused backends take.

    Boolean SDPA masks attend where True, additive masks attend at 0 and block
    with a negative bias, and both become True-blocks-the-pair here. Valid only
    for a mask that blocks or allows a pair outright: a soft bias would collapse
    to "blocked" and change the scores.
    """
    if mask.dtype == torch.bool:
        return ~mask
    return mask != 0


def sdpa_bool_mask(blocked: torch.Tensor, *, device: torch.device) -> torch.Tensor:
    """Turn a True-blocks mask into the boolean mask SDPA attends under.

    On torch_npu, SDPA is markedly slower given a float additive mask than a
    boolean one at the same shape, and a binary mask loses nothing in the
    conversion.

    A query row that blocks every key is the one place the two forms can part,
    and which way depends on the kernel. torch_npu returns the uniform average
    over V under either, and CUDA's memory-efficient kernel zero-fills under
    either. CPU PyTorch and CUDA's math kernel return the average for the float
    mask but zero-fill the boolean one. None yields a NaN. Only use this where
    such rows are dropped or ignored downstream.
    """
    mask = (~blocked).to(device=device)
    if mask.dim() == 2:
        return mask[:, None, None, :]
    if mask.dim() == 3:
        return mask[:, None, :, :]
    return mask


def build_varlen_mask_meta(
    key_mask: torch.Tensor,
) -> dict:
    """Build varlen FA metadata from a ``[B, S]`` key mask.

    Returns ``cu_seqlens``, ``indices``, ``inv_indices``, ``max_seqlen``.
    Passing the result via ``joint_attention_kwargs`` opts the caller into
    ``USPAttention``'s varlen FA fast path, which zero-fills masked query
    rows on output; only use when those rows are dropped or ignored
    downstream.
    """
    assert key_mask.dim() == 2, "key_mask must be [B, S]"
    bs, seq = key_mask.shape
    bool_mask = key_mask.to(dtype=torch.bool)
    valid_lens = bool_mask.sum(dim=1, dtype=torch.int32)
    indices = bool_mask.reshape(-1).nonzero(as_tuple=False).flatten()
    cu_seqlens = torch.zeros(bs + 1, dtype=torch.int32, device=key_mask.device)
    cu_seqlens[1:] = torch.cumsum(valid_lens, dim=0)
    inv_indices = build_inv_indices(indices, bs * seq)

    return {
        "cu_seqlens": cu_seqlens,
        "indices": indices,
        "inv_indices": inv_indices,
        "max_seqlen": seq,  # upper bound; FA varlen uses cu_seqlens for actual ranges
    }


def build_varlen_mask_meta_from_lengths(
    lengths: Sequence[int],
    max_seqlen: int,
    device: torch.device,
) -> dict:
    """Build varlen FA metadata for prefix-valid masks without CUDA nonzero.

    This is equivalent to ``build_varlen_mask_meta`` for masks where row ``i`` is
    true on ``[:lengths[i]]`` and false afterwards. Keeping the lengths on the
    host lets callers avoid a GPU ``nonzero``/dynamic-shape path while still
    producing the same packed indices.
    """

    return build_varlen_mask_meta_from_ranges(
        [[(0, int(length))] for length in lengths],
        max_seqlen=max_seqlen,
        device=device,
    )


def build_varlen_mask_meta_from_ranges(
    valid_ranges: Sequence[Sequence[tuple[int, int]]],
    max_seqlen: int,
    device: torch.device,
) -> dict:
    """Build varlen FA metadata from host-side valid token ranges.

    ``valid_ranges[i]`` contains half-open intervals in row-local coordinates.
    The intervals are packed in the provided order, matching the flattened
    ``nonzero`` order for ordinary left-to-right masks.
    """

    range_values = [
        [(int(start), int(end)) for start, end in row_ranges]
        for row_ranges in valid_ranges
    ]
    if any(
        start < 0 or end < start or end > max_seqlen
        for row_ranges in range_values
        for start, end in row_ranges
    ):
        raise ValueError(
            f"All ranges must be within [0, {max_seqlen}], got {range_values}"
        )

    bs = len(range_values)
    length_values = [
        sum(end - start for start, end in row_ranges) for row_ranges in range_values
    ]
    cu_seqlens_host_list = [0]
    for length in length_values:
        cu_seqlens_host_list.append(cu_seqlens_host_list[-1] + length)
    cu_seqlens_host = tuple(cu_seqlens_host_list)
    cu_seqlens = torch.as_tensor(cu_seqlens_host, dtype=torch.int32, device=device)

    index_parts = [
        torch.arange(
            row * max_seqlen + start,
            row * max_seqlen + end,
            dtype=torch.long,
            device=device,
        )
        for row, row_ranges in enumerate(range_values)
        for start, end in row_ranges
        if end > start
    ]
    if index_parts:
        indices = torch.cat(index_parts, dim=0)
    else:
        indices = torch.empty((0,), dtype=torch.long, device=device)
    inv_indices = build_inv_indices(indices, bs * max_seqlen)

    return {
        "cu_seqlens": cu_seqlens,
        "cu_seqlens_host": cu_seqlens_host,
        "indices": indices,
        "inv_indices": inv_indices,
        "max_seqlen": max_seqlen,
    }


class DynamicVarlenMaskMeta:
    """Replay-local builder for varlen attention metadata.

    BCG attention break points capture Python kwargs once. Passing a plain
    ``attn_mask_meta`` dict would replay stale cu_seqlens/indices when the same
    graph bucket is reused for a different prompt length. This helper keeps only
    replay-local metadata and rebuilds it from the current ``attn_mask`` tensor
    on the first attention block of each graph replay.
    """

    def __init__(self) -> None:
        self._cache_key = None
        self._meta = None

    def resolve(self, attn_mask: torch.Tensor | None) -> dict | None:
        if attn_mask is None:
            self._cache_key = None
            self._meta = None
            return None

        replay_token = get_current_replay_token()
        if replay_token is None:
            cache_key = ("capture", id(attn_mask), tuple(attn_mask.shape))
        else:
            cache_key = ("replay", replay_token, tuple(attn_mask.shape))

        if cache_key != self._cache_key:
            self._meta = build_varlen_mask_meta(attn_mask)
            self._cache_key = cache_key
        return self._meta


def prepare_attention_backend_override(
    layer: nn.Module, target: AttentionBackendEnum
) -> None:
    """Build and cache the impl for ``target``; may raise, mutates nothing."""
    if layer._required_attention_backend is not None:
        return
    if target in layer._attn_impl_by_backend:
        return
    backend_cls = get_attn_backend(
        layer.head_size,
        layer.dtype,
        supported_attention_backends=layer._supported_attention_backends,
        selected_attention_backend=target,
    )
    resolved = backend_cls.get_enum()
    if resolved is not target:
        raise ValueError(
            f"Attention backend override '{target}' resolved to '{resolved}' on "
            f"{type(layer).__name__}; refusing the request instead of silently "
            "falling back."
        )
    impl = backend_cls.get_impl_cls()(**layer._attn_impl_ctor_kwargs)
    wrap_attention_impl_forward(impl)
    layer._attn_impl_by_backend[target] = impl


def apply_attention_backend_override(
    layer: nn.Module, target: AttentionBackendEnum | None
) -> None:
    """Flip to a prepared impl (None = construction default); cannot fail."""
    if layer._required_attention_backend is not None:
        return
    # Record the rank-uniform override target before resolving defaults or
    # early-returning so ring agreement scopes stay identical across ranks.
    layer._ring_backend_override = target
    target = target or layer._default_attn_backend
    if target is layer.backend:
        return
    layer.attn_impl = layer._attn_impl_by_backend[target]
    layer.backend = target


def supports_skip_softmax(layer: nn.Module) -> bool:
    return (
        not layer.is_cross_attention
        and layer.head_size in (128, 256)
        and layer.dtype in (torch.float16, torch.bfloat16)
        and (
            layer._required_attention_backend is None
            or layer.backend is AttentionBackendEnum.FA
        )
    )


class UlyssesAttention(nn.Module):
    """Ulysses-style SequenceParallelism attention layer."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        num_kv_heads: int | None = None,
        softmax_scale: float | None = None,
        causal: bool = False,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        required_attention_backend: AttentionBackendEnum | None = None,
        prefix: str = "",
        is_cross_attention: bool = False,
        **extra_impl_args,
    ) -> None:
        super().__init__()
        if get_ring_parallel_world_size() > 1:
            raise NotImplementedError(
                "UlyssesAttention's all-to-all spans the combined sequence "
                "parallel group and is not ring-aware; it would silently "
                "shuffle across ring ranks instead of rotating KV within "
                "them. Ring parallelism is not supported for models still "
                "using UlyssesAttention -- use USPAttention instead."
            )
        if _is_2d_ulysses_kv_gather():
            raise NotImplementedError(
                "UlyssesAttention does not support 2D Ulysses x K/V-gather "
                "sequence parallelism -- use USPAttention instead."
            )
        if softmax_scale is None:
            self.softmax_scale = head_size**-0.5
        else:
            self.softmax_scale = softmax_scale

        if num_kv_heads is None:
            num_kv_heads = num_heads

        dtype = get_compute_dtype()
        attn_backend = get_attn_backend(
            head_size,
            dtype,
            supported_attention_backends=supported_attention_backends,
            selected_attention_backend=required_attention_backend,
            is_cross_attention=is_cross_attention,
        )
        impl_cls = attn_backend.get_impl_cls()

        self._attn_impl_ctor_kwargs = dict(
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            softmax_scale=self.softmax_scale,
            num_kv_heads=num_kv_heads,
            prefix=f"{prefix}.impl",
            is_cross_attention=is_cross_attention,
            **extra_impl_args,
        )
        self.attn_impl = impl_cls(**self._attn_impl_ctor_kwargs)
        wrap_attention_impl_forward(self.attn_impl)
        _maybe_install_backend_autotune(
            self, attn_backend.get_enum(), required_attention_backend
        )
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.backend = attn_backend.get_enum()
        self._default_attn_backend = self.backend
        self._attn_impl_by_backend = {self.backend: self.attn_impl}
        self._supported_attention_backends = supported_attention_backends
        self._required_attention_backend = required_attention_backend
        self.is_cross_attention = is_cross_attention
        self.dtype = dtype
        self.causal = causal
        self.sp_attention_mode, self.sp_attention_mode_is_auto = (
            _resolve_sp_attention_mode(
                causal=causal, sparse_backend=self.backend.is_sparse
            )
        )

    def _forward_with_kv_gather(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx_attn_metadata,
        replicated_q: torch.Tensor | None,
        replicated_k: torch.Tensor | None,
        replicated_v: torch.Tensor | None,
        seq_lens: list[int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if seq_lens is not None:
            raise NotImplementedError(
                "K/V-gather SP does not support varlen UlyssesAttention."
            )
        if any(x is not None for x in (replicated_q, replicated_k, replicated_v)):
            if any(x is None for x in (replicated_q, replicated_k, replicated_v)):
                raise ValueError("Replicated Q, K, and V must be provided together.")

        k = sequence_model_parallel_all_gather(k, dim=1)
        v = sequence_model_parallel_all_gather(v, dim=1)

        local_query_len = q.shape[1]
        if replicated_q is not None:
            q = torch.cat([q, replicated_q], dim=1)
            k = torch.cat([k, replicated_k], dim=1)
            v = torch.cat([v, replicated_v], dim=1)

        output = self.attn_impl.forward(q, k, v, ctx_attn_metadata)
        if replicated_q is None:
            return output, None
        return output[:, :local_query_len], output[:, local_query_len:]

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        replicated_q: torch.Tensor | None = None,
        replicated_k: torch.Tensor | None = None,
        replicated_v: torch.Tensor | None = None,
        seq_lens: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass for distributed attention.

        Args:
            q (torch.Tensor): Query tensor [batch_size, seq_len, num_heads, head_dim]
            k (torch.Tensor): Key tensor [batch_size, seq_len, num_heads, head_dim]
            v (torch.Tensor): Value tensor [batch_size, seq_len, num_heads, head_dim]
            replicated_q (Optional[torch.Tensor]): Replicated query tensor, typically for text tokens
            replicated_k (Optional[torch.Tensor]): Replicated key tensor
            replicated_v (Optional[torch.Tensor]): Replicated value tensor

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: A tuple containing:
                - o (torch.Tensor): Output tensor after attention for the main sequence
                - replicated_o (Optional[torch.Tensor]): Output tensor for replicated tokens, if provided
        """
        # Check input shapes
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected 4D tensors"
        batch_size, seq_len, num_heads, head_dim = q.shape

        forward_context: ForwardContext = get_forward_context()
        ctx_attn_metadata = forward_context.attn_metadata

        if self.sp_attention_mode == "kv_gather" and not (
            _can_fallback_kv_gather_to_ulysses(self.sp_attention_mode_is_auto)
            and seq_lens is not None
        ):
            return self._forward_with_kv_gather(
                q,
                k,
                v,
                ctx_attn_metadata,
                replicated_q,
                replicated_k,
                replicated_v,
                seq_lens,
            )

        local_rank = get_sp_parallel_rank()
        world_size = get_sp_world_size()
        if seq_lens is not None:
            assert (
                replicated_q is None and replicated_k is None and replicated_v is None
            ), "Varlen Ulysses attention does not support replicated QKV"

        # Stack QKV
        qkv = torch.cat([q, k, v], dim=0)  # [3, seq_len, num_heads, head_dim]

        # Redistribute heads across sequence dimension
        if seq_lens is None:
            qkv = sequence_model_parallel_all_to_all_4D(
                qkv, scatter_dim=2, gather_dim=1
            )
        else:
            qkv = _usp_input_all_to_all_varlen(qkv, seq_lens, head_dim=2)
        # Apply backend-specific preprocess_qkv
        qkv = self.attn_impl.preprocess_qkv(qkv, ctx_attn_metadata)

        # Concatenate with replicated QKV if provided
        if replicated_q is not None:
            assert replicated_k is not None and replicated_v is not None
            replicated_qkv = torch.cat(
                [replicated_q, replicated_k, replicated_v], dim=0
            )  # [3, seq_len, num_heads, head_dim]
            heads_per_rank = num_heads // world_size
            replicated_qkv = replicated_qkv[
                :, :, local_rank * heads_per_rank : (local_rank + 1) * heads_per_rank
            ]
            qkv = torch.cat([qkv, replicated_qkv], dim=1)

        q, k, v = qkv.chunk(3, dim=0)

        output = self.attn_impl.forward(q, k, v, ctx_attn_metadata)

        # Redistribute back if using sequence parallelism
        replicated_output = None
        if replicated_q is not None:
            replicated_output = output[:, seq_len * world_size :]
            output = output[:, : seq_len * world_size]
            # TODO: make this asynchronous
            replicated_output = sequence_model_parallel_all_gather(
                replicated_output.contiguous(), dim=2
            )
        # Apply backend-specific postprocess_output
        output = self.attn_impl.postprocess_output(output, ctx_attn_metadata)

        if seq_lens is None:
            output = sequence_model_parallel_all_to_all_4D(
                output, scatter_dim=1, gather_dim=2
            )
        else:
            output = _usp_output_all_to_all_varlen(output, seq_lens, head_dim=2)
        return output, replicated_output

    def _new_bcg_output(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        replicated_q: torch.Tensor | None = None,
        replicated_k: torch.Tensor | None = None,
        replicated_v: torch.Tensor | None = None,
        seq_lens: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        output = _new_attention_output(q, v)
        if replicated_q is None:
            return output, None
        return output, _new_attention_output(replicated_q, replicated_v)


class UlyssesAttention_VSA(UlyssesAttention):
    """Distributed attention layer with VSA support."""

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        replicated_q: torch.Tensor | None = None,
        replicated_k: torch.Tensor | None = None,
        replicated_v: torch.Tensor | None = None,
        gate_compress: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass for distributed attention.

        Args:
            q (torch.Tensor): Query tensor [batch_size, seq_len, num_heads, head_dim]
            k (torch.Tensor): Key tensor [batch_size, seq_len, num_heads, head_dim]
            v (torch.Tensor): Value tensor [batch_size, seq_len, num_heads, head_dim]
            gate_compress (torch.Tensor): Gate compress tensor [batch_size, seq_len, num_heads, head_dim]
            replicated_q (Optional[torch.Tensor]): Replicated query tensor, typically for text tokens
            replicated_k (Optional[torch.Tensor]): Replicated key tensor
            replicated_v (Optional[torch.Tensor]): Replicated value tensor

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: A tuple containing:
                - o (torch.Tensor): Output tensor after attention for the main sequence
                - replicated_o (Optional[torch.Tensor]): Output tensor for replicated tokens, if provided
        """
        if self.sp_attention_mode == "kv_gather":
            raise NotImplementedError(
                "K/V-gather SP does not support video sparse attention."
            )
        # Check text tokens are not supported for VSA now
        assert replicated_q is None and replicated_k is None and replicated_v is None, (
            "Replicated QKV is not supported for VSA now"
        )
        # Check input shapes
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected 4D tensors"

        forward_context: ForwardContext = get_forward_context()
        ctx_attn_metadata = forward_context.attn_metadata

        # Stack QKV
        qkvg = torch.cat(
            [q, k, v, gate_compress], dim=0
        )  # [3, seq_len, num_heads, head_dim]

        # Redistribute heads across sequence dimension
        qkvg = sequence_model_parallel_all_to_all_4D(qkvg, scatter_dim=2, gather_dim=1)

        qkvg = self.attn_impl.preprocess_qkv(qkvg, ctx_attn_metadata)

        q, k, v, gate_compress = qkvg.chunk(4, dim=0)
        output = self.attn_impl.forward(
            q, k, v, gate_compress=gate_compress, attn_metadata=ctx_attn_metadata
        )  # type: ignore[call-arg]

        # Apply backend-specific postprocess_output
        output = self.attn_impl.postprocess_output(output, ctx_attn_metadata)

        output = sequence_model_parallel_all_to_all_4D(
            output, scatter_dim=1, gather_dim=2
        )

        return output

    def _new_bcg_output(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        replicated_q: torch.Tensor | None = None,
        replicated_k: torch.Tensor | None = None,
        replicated_v: torch.Tensor | None = None,
        gate_compress: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _new_attention_output(q, v)


class LocalAttention(nn.Module):
    """Attention layer."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        num_kv_heads: int | None = None,
        softmax_scale: float | None = None,
        causal: bool = False,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        required_attention_backend: AttentionBackendEnum | None = None,
        default_attention_backend: AttentionBackendEnum | None = None,
        is_cross_attention: bool = False,
        compute_dtype: torch.dtype | None = None,
        capture_dense_attention: bool = False,
        **extra_impl_args,
    ) -> None:
        super().__init__()
        self.capture_dense_attention = capture_dense_attention
        if softmax_scale is None:
            self.softmax_scale = head_size**-0.5
        else:
            self.softmax_scale = softmax_scale
        if num_kv_heads is None:
            num_kv_heads = num_heads

        dtype = compute_dtype or get_compute_dtype()
        attn_backend = get_attn_backend(
            head_size,
            dtype,
            supported_attention_backends=supported_attention_backends,
            selected_attention_backend=required_attention_backend,
            default_attention_backend=default_attention_backend,
            is_cross_attention=is_cross_attention,
        )
        impl_cls = attn_backend.get_impl_cls()
        self.allow_cudnn_sdp = bool(extra_impl_args.get("allow_cudnn_sdp", False))
        self._attn_impl_ctor_kwargs = dict(
            num_heads=num_heads,
            head_size=head_size,
            softmax_scale=self.softmax_scale,
            num_kv_heads=num_kv_heads,
            causal=causal,
            is_cross_attention=is_cross_attention,
            **extra_impl_args,
        )
        self.attn_impl = impl_cls(**self._attn_impl_ctor_kwargs)
        wrap_attention_impl_forward(self.attn_impl)
        _maybe_install_backend_autotune(
            self, attn_backend.get_enum(), required_attention_backend
        )
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.backend = attn_backend.get_enum()
        self._default_attn_backend = self.backend
        self._attn_impl_by_backend = {self.backend: self.attn_impl}
        self._supported_attention_backends = supported_attention_backends
        self._required_attention_backend = required_attention_backend
        self.is_cross_attention = is_cross_attention
        self.dtype = dtype

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        *,
        native_masked_gqa: bool = False,
        mask_is_binary: bool = False,
    ) -> torch.Tensor:
        """
        Apply local attention between query, key and value tensors.

        Args:
            q (torch.Tensor): Query tensor of shape [batch_size, seq_len, num_heads, head_dim]
            k (torch.Tensor): Key tensor of shape [batch_size, seq_len, num_heads, head_dim]
            v (torch.Tensor): Value tensor of shape [batch_size, seq_len, num_heads, head_dim]
            mask_is_binary (bool): Declares that ``attn_mask`` blocks or allows
                each pair outright and carries no soft bias, letting a backend
                serve it with a fused masked kernel instead of SDPA. Set it only
                for a mask built that way, and only where query rows that block
                every key are dropped or ignored downstream.

        Returns:
            torch.Tensor: Output tensor after local attention
        """
        # Check input shapes
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected 4D tensors"

        forward_context: ForwardContext = get_forward_context()
        ctx_attn_metadata = forward_context.attn_metadata

        if attn_mask is not None:
            if (
                not self.is_cross_attention
                and get_request_skip_softmax_params() is not None
            ):
                raise NotImplementedError(
                    "Skip Softmax does not support LocalAttention masks."
                )
            blocked = blocked_mask_from_sdpa_mask(attn_mask) if mask_is_binary else None
            if blocked is not None:
                fused_output = self.attn_impl.forward_masked(
                    q,
                    k,
                    v,
                    blocked_mask=blocked,
                    attn_metadata=ctx_attn_metadata,
                )
                if fused_output is not None:
                    return fused_output
            q_ = q.transpose(1, 2)
            k_ = k.transpose(1, 2)
            v_ = v.transpose(1, 2)
            mask = (
                sdpa_bool_mask(blocked, device=q_.device)
                if blocked is not None
                else prepare_sdpa_mask(attn_mask, dtype=q_.dtype, device=q_.device)
            )

            if q_.shape[1] != k_.shape[1] and not native_masked_gqa:
                repeat_factor = q_.shape[1] // k_.shape[1]
                k_ = k_.repeat_interleave(repeat_factor, dim=1)
                v_ = v_.repeat_interleave(repeat_factor, dim=1)

            sdpa_context = (
                sdpa_kernel(_PYTORCH_DEFAULT_CUDA_SDP_BACKENDS, set_priority=True)
                if self.allow_cudnn_sdp and q_.device.type == "cuda"
                else nullcontext()
            )
            attn_kwargs = {
                "attn_mask": mask,
                "dropout_p": 0.0,
                "is_causal": False,
                "scale": self.softmax_scale,
            }
            if native_masked_gqa:
                attn_kwargs["enable_gqa"] = True
            with sdpa_context:
                return torch.nn.functional.scaled_dot_product_attention(
                    q_,
                    k_,
                    v_,
                    **attn_kwargs,
                ).transpose(1, 2)

        output = self.attn_impl.forward(q, k, v, attn_metadata=ctx_attn_metadata)
        return output

    def _new_bcg_output(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        *,
        native_masked_gqa: bool = False,
        mask_is_binary: bool = False,
    ) -> torch.Tensor:
        return _new_attention_output(q, v)


class USPAttention(nn.Module):
    """
    Sequence-parallel attention with Ulysses, K/V gather, and Ring Attention.

    The default path implements USP, which combines Ulysses-style all-to-all
    communication for sequence-head dimension sharding with Ring Attention
    inside subgroups. The K/V-gather path keeps queries sequence-sharded and
    gathers keys and values within the SP group.
    """

    _usp_a2a_stream = None
    # One-shot (key, supported) from forward_qk_filled() so forward() skips re-probing.
    _fp8_exchange_decision: tuple[_Fp8ExchangeKey, bool] | None = None
    _ring_backend_override: AttentionBackendEnum | None = None

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        num_kv_heads: int | None = None,
        softmax_scale: float | None = None,
        causal: bool = False,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        required_attention_backend: AttentionBackendEnum | None = None,
        default_attention_backend: AttentionBackendEnum | None = None,
        prefix: str = "",
        dropout_rate: float = 0.0,
        skip_sequence_parallel: bool = False,
        enable_packed_qkv_input_a2a: bool = False,
        is_cross_attention: bool = False,
        capture_dense_attention: bool | Literal["cudnn"] = False,
        global_num_heads: int | None = None,
        **extra_impl_args,
    ) -> None:
        """
        Args:
            global_num_heads:
              query heads of the layer before TP sharding. Lets the torch
              SDPA backend keep heads sharded by TP or Ulysses on the same
              flash kernel as the unsharded layer for "exact" quality
              requests. Defaults to ``num_heads``, which covers Ulysses
              sharding only.
            skip_sequence_parallel:
              when KV is replicated across all SP ranks (e.g. cross-attention to
              text/image encoder outputs), the full USP pipeline is redundant:
              each rank's local Q shard can attend directly to the locally-held
              full KV without any collective communication.
            default_attention_backend:
              preferred fallback when the global backend is incompatible with
              this layer. Explicit component overrides otherwise remain strict.
            is_cross_attention:
              sparse backend preferences may select a compatible dense backend
              for cross-attention while remaining strict for self-attention.
        """
        super().__init__()
        self.capture_dense_attention = capture_dense_attention
        if softmax_scale is None:
            self.softmax_scale = head_size**-0.5
        else:
            self.softmax_scale = softmax_scale

        if num_kv_heads is None:
            num_kv_heads = num_heads

        dtype = get_compute_dtype()
        attn_backend = get_attn_backend(
            head_size,
            dtype,
            supported_attention_backends=supported_attention_backends,
            selected_attention_backend=required_attention_backend,
            default_attention_backend=default_attention_backend,
            is_cross_attention=is_cross_attention,
        )
        if not skip_sequence_parallel and get_ring_parallel_world_size() > 1:
            if not attn_backend.supports_ring_rotation():
                raise RuntimeError(
                    f"Ring Attention requires a backend whose kernel exposes the "
                    f"softmax LSE for the per-hop merge; "
                    f"{attn_backend.get_enum().name} does not declare support "
                    f"(see AttentionBackend.supports_ring_rotation)."
                )
        impl_cls: Type[AttentionImpl] = attn_backend.get_impl_cls()
        self.allow_cudnn_sdp = bool(extra_impl_args.get("allow_cudnn_sdp", False))
        self._attn_impl_ctor_kwargs = dict(
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            softmax_scale=self.softmax_scale,
            num_kv_heads=num_kv_heads,
            prefix=f"{prefix}.impl",
            is_cross_attention=is_cross_attention,
            global_num_heads=global_num_heads or num_heads,
            **extra_impl_args,
        )
        self.attn_impl = impl_cls(**self._attn_impl_ctor_kwargs)
        wrap_attention_impl_forward(self.attn_impl)
        _maybe_install_backend_autotune(
            self, attn_backend.get_enum(), required_attention_backend
        )
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.backend = attn_backend.get_enum()
        self._default_attn_backend = self.backend
        self._attn_impl_by_backend = {self.backend: self.attn_impl}
        self._supported_attention_backends = supported_attention_backends
        self._required_attention_backend = required_attention_backend
        self.is_cross_attention = is_cross_attention
        self.dtype = dtype
        self.causal = causal
        self.dropout_p = dropout_rate

        self.skip_sequence_parallel = skip_sequence_parallel
        self.enable_packed_qkv_input_a2a = bool(enable_packed_qkv_input_a2a)
        self._pipeline_declined: set = set()
        self._ring_backend_override = None
        self._ring_fused_cache: dict[tuple, bool] = {}
        self.sp_attention_mode, self.sp_attention_mode_is_auto = (
            _resolve_sp_attention_mode(
                causal=causal, sparse_backend=self.backend.is_sparse
            )
        )

    def _ring_agreement_cache(self) -> dict[tuple, bool]:
        cache = self.__dict__.get("_ring_fused_cache")
        if cache is None:
            cache = {}
            self._ring_fused_cache = cache
        return cache

    def _get_usp_a2a_stream(self):
        if USPAttention._usp_a2a_stream is None:
            USPAttention._usp_a2a_stream = torch.get_device_module().Stream()
        return USPAttention._usp_a2a_stream

    def _forward_npu_masked_fa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask_meta: dict,
        ctx_attn_metadata,
        *,
        q_prefix: torch.Tensor | None = None,
        k_prefix: torch.Tensor | None = None,
        v_prefix: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Pack unmasked tokens on Ascend NPU and dispatch to Ascend FA."""
        segmented_prefix = q_prefix is not None
        bs = q.shape[0]
        seq = q.shape[1] + (q_prefix.shape[1] if segmented_prefix else 0)
        indices = attn_mask_meta["indices"]
        inv_indices = attn_mask_meta["inv_indices"]
        assert inv_indices.shape[0] == bs * seq, (
            "attn_mask_meta shape does not match attn_mask"
        )
        if indices.shape[0] == 0:
            return None
        if bs > 1 and "max_seqlen" not in attn_mask_meta:
            return None

        if segmented_prefix:
            q_full = torch.cat([q_prefix, q], dim=1)
            k_full = torch.cat([k_prefix, k], dim=1)
            v_full = torch.cat([v_prefix, v], dim=1)
        else:
            q_full, k_full, v_full = q, k, v

        if indices.shape[0] == bs * seq:
            return self.attn_impl.forward(q_full, k_full, v_full, ctx_attn_metadata)

        idx = indices.to(dtype=torch.long)
        q_unpad = q_full.reshape(-1, *q_full.shape[-2:]).index_select(0, idx)
        k_unpad = k_full.reshape(-1, *k_full.shape[-2:]).index_select(0, idx)
        v_unpad = v_full.reshape(-1, *v_full.shape[-2:]).index_select(0, idx)
        if bs == 1:
            dense_seq = indices.shape[0]
            out_dense = self.attn_impl.forward(
                q_unpad.reshape(1, dense_seq, *q_unpad.shape[-2:]),
                k_unpad.reshape(1, dense_seq, *k_unpad.shape[-2:]),
                v_unpad.reshape(1, dense_seq, *v_unpad.shape[-2:]),
                ctx_attn_metadata,
            )
            out_unpad = out_dense.flatten(0, 1)
        else:
            out_unpad = self.attn_impl.forward_varlen(
                q_unpad,
                k_unpad,
                v_unpad,
                cu_seqlens=attn_mask_meta["cu_seqlens"],
                max_seqlen=attn_mask_meta["max_seqlen"],
                attn_metadata=ctx_attn_metadata,
            )
        out_padded = out_unpad.new_zeros((bs * seq, *out_unpad.shape[-2:]))
        out_padded.index_copy_(0, idx, out_unpad)
        return out_padded.view(bs, seq, *out_unpad.shape[-2:])

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        num_replicated_prefix: int = 0,
        num_replicated_suffix: int = 0,
        num_replicated_kv_prefix: int = 0,
        skip_sequence_parallel_override: bool = False,
        attn_mask_meta: dict | None = None,
        qkv_pre_all_to_all: bool = False,
        seq_lens: list[int] | None = None,
        q_prefix: torch.Tensor | None = None,
        k_prefix: torch.Tensor | None = None,
        v_prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass for USPAttention.

            q, k, v: [B, S_local, H, D]
            num_replicated_prefix: number of leading tokens in q/k/v that are
                replicated (identical) across all SP ranks, e.g. text tokens
                in FLUX joint attention.  These tokens are excluded from the
                Ulysses all-to-all so they appear exactly once in the gathered
                sequence, preserving correct attention weights.
            num_replicated_suffix: number of trailing tokens in q/k/v that are
                replicated across all SP ranks, e.g. caption tokens appended
                after image tokens in Z-Image joint attention.
            num_replicated_kv_prefix: number of leading tokens in k/v only
                (not q) that are replicated across all SP ranks. Used for
                cross-attention where the keys/values include a fully-replicated
                conditioning prefix (e.g. cached text K/V) followed by a
                sequence-sharded suffix (image tokens). Q has no replicated
                portion and is fully sequence-sharded.
            attn_mask_meta: optional metadata for the varlen FA fast path.
                Callers may pass ``build_varlen_mask_meta(attn_mask)`` or a
                known contiguous padding gap. Masked query rows are zero-filled
                on output (differs from SDPA semantics).

        Note: Replicated tensors are not supported in this implementation.
        When skip_sequence_parallel=True (set at construction time), all SP
        communication is bypassed — use this for cross-attention where KV
        content is replicated across ranks (distinct from replicated_k/v args).
        """
        # Pop at entry so early returns cannot leak a stale handoff to later calls.
        fp8_decision = self._fp8_exchange_decision
        if fp8_decision is not None:
            self._fp8_exchange_decision = None
        forward_context: ForwardContext = get_forward_context()
        ctx_attn_metadata = forward_context.attn_metadata
        if (
            attn_mask is not None
            and get_request_skip_softmax_params() is not None
            and not self.is_cross_attention
        ):
            raise NotImplementedError(
                "Skip Softmax does not support USPAttention masks."
            )
        effective_skip_sp = (
            self.skip_sequence_parallel or skip_sequence_parallel_override
        )
        pad_heads = 0
        if (
            not effective_skip_sp
            and not qkv_pre_all_to_all
            and get_sequence_parallel_world_size() > 1
            and q.shape[2] == k.shape[2] == v.shape[2]
        ):
            u_ws, _ = get_ulysses_ctx()
            if u_ws > 1 and q.shape[2] % u_ws != 0:
                use_1d_kv_gather = (
                    self.sp_attention_mode == "kv_gather"
                    and seq_lens is None
                    and not _is_2d_ulysses_kv_gather()
                    and _kv_gather_unsupported_reason(
                        qkv_pre_all_to_all=qkv_pre_all_to_all,
                        replicated_mode_count=_count_active_replicated_modes(
                            num_replicated_prefix,
                            num_replicated_suffix,
                            num_replicated_kv_prefix,
                        ),
                        attn_mask=attn_mask,
                        num_replicated_kv_prefix=num_replicated_kv_prefix,
                        query_len=q.shape[1],
                    )
                    is None
                )
                if not use_1d_kv_gather:
                    pad_heads = -q.shape[2] % u_ws
                    q, k, v = _pad_heads_for_ulysses((q, k, v), pad_heads)

        out = self._forward_impl(
            q,
            k,
            v,
            ctx_attn_metadata=ctx_attn_metadata,
            effective_skip_sp=effective_skip_sp,
            attn_mask=attn_mask,
            num_replicated_prefix=num_replicated_prefix,
            num_replicated_suffix=num_replicated_suffix,
            num_replicated_kv_prefix=num_replicated_kv_prefix,
            attn_mask_meta=attn_mask_meta,
            qkv_pre_all_to_all=qkv_pre_all_to_all,
            seq_lens=seq_lens,
            q_prefix=q_prefix,
            k_prefix=k_prefix,
            v_prefix=v_prefix,
            fp8_decision=fp8_decision,
        )
        if pad_heads:
            out = out[:, :, :-pad_heads, :].contiguous()
        return out

    def _forward_impl(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        ctx_attn_metadata,
        effective_skip_sp: bool,
        attn_mask: torch.Tensor | None,
        num_replicated_prefix: int,
        num_replicated_suffix: int,
        num_replicated_kv_prefix: int,
        attn_mask_meta: dict | None,
        qkv_pre_all_to_all: bool,
        seq_lens: list[int] | None,
        q_prefix: torch.Tensor | None,
        k_prefix: torch.Tensor | None,
        v_prefix: torch.Tensor | None,
        fp8_decision: tuple[_Fp8ExchangeKey, bool] | None = None,
    ) -> torch.Tensor:
        if seq_lens is not None:
            assert (
                attn_mask is None
                and attn_mask_meta is None
                and not num_replicated_prefix
                and not num_replicated_suffix
                and not num_replicated_kv_prefix
            ), "Varlen USPAttention does not support masks or replicated tokens"
            if effective_skip_sp or get_sequence_parallel_world_size() == 1:
                if q.shape[0] != 1:
                    raise NotImplementedError(
                        "Local varlen USPAttention expects one packed batch row"
                    )
                total = sum(seq_lens)
                if total != q.shape[1]:
                    raise ValueError(
                        f"sum(seq_lens)={total} must match packed length {q.shape[1]}"
                    )
                bounds = [0]
                for length in seq_lens:
                    bounds.append(bounds[-1] + int(length))
                cu_seqlens = _fa_backend.cu_seqlens_on_device(tuple(bounds), q.device)
                out = self.attn_impl.forward_varlen(
                    q[0],
                    k[0],
                    v[0],
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max(seq_lens),
                    cu_seqlens_host=tuple(bounds),
                )
                return out.unsqueeze(0)
            if get_ring_parallel_world_size() > 1:
                # The varlen all-to-all spans the combined SP group and is not
                # ring-aware; it would shuffle rows across ring ranks instead
                # of rotating KV, corrupting the output silently.
                raise NotImplementedError(
                    "Varlen USPAttention does not support ring parallelism yet."
                )
            if self.sp_attention_mode == "kv_gather" and not (
                _can_fallback_kv_gather_to_ulysses(self.sp_attention_mode_is_auto)
            ):
                raise NotImplementedError(
                    "Varlen USPAttention does not support K/V-gather parallelism yet."
                )

            def sequential():
                if q.shape == k.shape == v.shape:
                    qkv = torch.cat([q, k, v], dim=0)
                    qkv = _usp_input_all_to_all_varlen(qkv, seq_lens, head_dim=2)
                    qkv = self.attn_impl.preprocess_qkv(qkv, ctx_attn_metadata)
                    q_, k_, v_ = qkv.chunk(3, dim=0)
                else:
                    k_exp, v_exp = _expand_kv_heads_for_ulysses(
                        k, v, q.shape[2], get_ulysses_parallel_world_size(), head_dim=2
                    )
                    q_ = _usp_input_all_to_all_varlen(q, seq_lens, head_dim=2)
                    k_ = _usp_input_all_to_all_varlen(k_exp, seq_lens, head_dim=2)
                    v_ = _usp_input_all_to_all_varlen(v_exp, seq_lens, head_dim=2)
                out_ = self.attn_impl.forward(q_, k_, v_, ctx_attn_metadata)
                out_ = self.attn_impl.postprocess_output(out_, ctx_attn_metadata)
                return _usp_output_all_to_all_varlen(out_, seq_lens, head_dim=2)

            if (
                not self.enable_packed_qkv_input_a2a
                and type(self.attn_impl).preprocess_qkv is AttentionImpl.preprocess_qkv
                and type(self.attn_impl).postprocess_output
                is AttentionImpl.postprocess_output
            ):
                out = self._pipelined_ulysses(
                    q,
                    k,
                    v,
                    lambda q_g, k_g, v_g: self.attn_impl.forward(
                        q_g, k_g, v_g, ctx_attn_metadata
                    ),
                    sequential,
                    layout="varlen-dense",
                    uses_dense_impl=True,
                    attend_into=lambda q_g, k_g, v_g, dst: self.attn_impl.forward_into(
                        q_g, k_g, v_g, dst, ctx_attn_metadata
                    ),
                    seq_lens=seq_lens,
                )
                if out is not None:
                    return out
            return sequential()

        # Under BCG each attention break point snapshots its own kwargs, so
        # per-segment mask buffers differ while this meta object is shared by
        # every segment; the replicated-prefix path memoizes its gathered
        # joint mask on it (see _forward_with_replicated_prefix).
        joint_mask_memo_host = (
            attn_mask_meta
            if isinstance(attn_mask_meta, DynamicVarlenMaskMeta)
            else attn_mask
        )

        if (
            _SP_PAD_MASK_DISABLED
            and attn_mask is None
            and not effective_skip_sp
            and get_sequence_parallel_world_size() > 1
        ):
            attn_mask_meta = None

        if isinstance(attn_mask_meta, DynamicVarlenMaskMeta):
            attn_mask_meta = attn_mask_meta.resolve(attn_mask)

        segmented_prefix = q_prefix is not None
        if segmented_prefix != (k_prefix is not None) or segmented_prefix != (
            v_prefix is not None
        ):
            raise ValueError("q_prefix, k_prefix, and v_prefix must be set together")
        if segmented_prefix and not (
            effective_skip_sp or get_sequence_parallel_world_size() == 1
        ):
            raise NotImplementedError(
                "Segmented QKV input currently supports only the local attention path."
            )

        # Tail-pad meta alone (sp_shard.tail_attn_meta; mask derivable from the
        # pad span) also opts into the masked SP branch. gap_* = legacy alias.
        meta_pad_start = meta_pad_end = None
        if attn_mask_meta is not None:
            meta_pad_start = attn_mask_meta.get(
                "pad_start", attn_mask_meta.get("gap_start")
            )
            meta_pad_end = attn_mask_meta.get("pad_end", attn_mask_meta.get("gap_end"))
        meta_only_pad = (
            attn_mask is None
            and meta_pad_start is not None
            and not effective_skip_sp
            and get_sequence_parallel_world_size() > 1
        )
        replicated_mode_count = _count_active_replicated_modes(
            num_replicated_prefix,
            num_replicated_suffix,
            num_replicated_kv_prefix,
        )
        if (
            self.sp_attention_mode == "kv_gather"
            and not effective_skip_sp
            and get_sequence_parallel_world_size() > 1
        ):
            unsupported = _kv_gather_unsupported_reason(
                qkv_pre_all_to_all=qkv_pre_all_to_all,
                replicated_mode_count=replicated_mode_count,
                attn_mask=attn_mask,
                num_replicated_kv_prefix=num_replicated_kv_prefix,
                query_len=q.shape[1],
            )
            if unsupported is None:
                if _is_2d_ulysses_kv_gather():
                    return self._forward_with_2d_ulysses_kv_gather(
                        q,
                        k,
                        v,
                        ctx_attn_metadata,
                        attn_mask,
                        attn_mask_meta,
                        num_replicated_prefix,
                        num_replicated_suffix,
                        num_replicated_kv_prefix,
                    )
                return self._forward_with_kv_gather(
                    q,
                    k,
                    v,
                    ctx_attn_metadata,
                    attn_mask,
                    attn_mask_meta,
                    num_replicated_prefix,
                    num_replicated_suffix,
                    num_replicated_kv_prefix,
                )
            if not _can_fallback_kv_gather_to_ulysses(self.sp_attention_mode_is_auto):
                raise NotImplementedError(unsupported)

        if attn_mask is not None or meta_only_pad:
            if (
                (
                    num_replicated_prefix
                    or num_replicated_suffix
                    or num_replicated_kv_prefix
                )
                and not effective_skip_sp
                and get_sequence_parallel_world_size() > 1
            ):
                # A replicated prefix with a [B, S] key mask is served by the
                # replicated-prefix flow: after its all-to-all the attention is
                # rank-local over the full sequence, so the mask (identical on
                # every rank for the prefix, gathered for the suffix) applies
                # exactly as on a single rank.
                masked_prefix_supported = (
                    num_replicated_prefix > 0
                    and not num_replicated_suffix
                    and not num_replicated_kv_prefix
                    and attn_mask is not None
                    and attn_mask.dim() == 2
                    and not qkv_pre_all_to_all
                    and get_ring_parallel_world_size() == 1
                )
                if not masked_prefix_supported:
                    # Sharding every row through the all-to-all would duplicate
                    # a replicated segment across ranks and silently corrupt
                    # the output, so refuse loudly. On a single rank the mask
                    # already describes the full sequence and the replicated
                    # counts are meaningless, so the call is legal.
                    raise NotImplementedError(
                        "USPAttention's masked path does not support replicated "
                        "prefix/suffix tokens under sequence parallelism; drop "
                        "attn_mask/attn_mask_meta or the replicated segment."
                    )
                return self._forward_with_replicated_prefix(
                    q,
                    k,
                    v,
                    ctx_attn_metadata,
                    num_replicated_prefix,
                    attn_mask=attn_mask,
                    drop_masked_query_rows=attn_mask_meta is not None,
                    joint_mask_memo_host=joint_mask_memo_host,
                )

            sp_world_size = get_sequence_parallel_world_size()
            if effective_skip_sp or sp_world_size == 1:
                # Varlen unpad fast path: SDPA with a non-None mask falls back
                # to cutlassF. Meta-gated to opt in callers that drop masked
                # query rows downstream (zero-filled on output, differs from
                # SDPA semantics). Without meta, fall through to SDPA.
                varlen_meta_eligible = (
                    _VARLEN_FA_ENABLED
                    and attn_mask is not None
                    and attn_mask_meta is not None
                    and "indices" in attn_mask_meta
                    and "cu_seqlens" in attn_mask_meta
                    and "inv_indices" in attn_mask_meta
                    and attn_mask.dim() == 2
                    and attn_mask.dtype
                    in (torch.bool, torch.uint8, torch.int32, torch.int64)
                    and attn_mask.device == q.device
                    and q.dtype in (torch.float16, torch.bfloat16)
                    and (
                        (q.shape[0], q.shape[1] + q_prefix.shape[1])
                        if segmented_prefix
                        else q.shape[:2]
                    )
                    == attn_mask.shape
                    and q.shape == k.shape == v.shape
                    and (
                        not segmented_prefix
                        or q_prefix.shape == k_prefix.shape == v_prefix.shape
                    )
                )
                if (
                    varlen_meta_eligible
                    and q.device.type == "cuda"
                    and self._supports_cuda_varlen_unpad()
                ):
                    bs = q.shape[0]
                    seq = q.shape[1] + (q_prefix.shape[1] if segmented_prefix else 0)
                    indices = attn_mask_meta["indices"]
                    cu_seqlens = attn_mask_meta["cu_seqlens"]
                    max_seqlen = attn_mask_meta["max_seqlen"]
                    inv_indices = attn_mask_meta["inv_indices"]
                    # Guard against a caller passing meta from a different
                    # mask shape (silent corruption otherwise).
                    assert inv_indices.shape[0] == bs * seq, (
                        "attn_mask_meta shape does not match attn_mask"
                    )
                    # All-False mask: varlen rejects zero-length input.
                    # Fall through to SDPA which handles it via broadcast.
                    # (Joint attention with an image side is always non-empty
                    # in practice, so this only guards malformed inputs.)
                    if indices.shape[0] > 0:
                        all_valid = indices.shape[0] == bs * seq
                        if segmented_prefix:
                            q_unpad, k_unpad, v_unpad = fused_pack_segmented_qkv(
                                q_prefix,
                                k_prefix,
                                v_prefix,
                                q,
                                k,
                                v,
                                indices,
                            )
                        else:
                            if all_valid:
                                q_unpad, k_unpad, v_unpad = q, k, v
                            else:
                                q_unpad, k_unpad, v_unpad = _pack_qkv_for_indices(
                                    q, k, v, indices
                                )
                        if bs == 1 or all_valid:
                            # Dense unpadded call: selects FA3/FA4's static
                            # persistent scheduler on FA, and cuDNN / FlashInfer
                            # CuTe-DSL FMHA on Blackwell backends. A single
                            # packed sequence is dense even when its BCG bucket
                            # contains padding.
                            dense_seq = indices.shape[0] if bs == 1 else seq
                            out_dense = self._attend_unpadded(
                                q_unpad,
                                k_unpad,
                                v_unpad,
                                bs=bs,
                                dense_seq=dense_seq,
                                cu_seqlens=cu_seqlens,
                                max_seqlen=max_seqlen,
                                mask_meta=attn_mask_meta,
                                ctx_attn_metadata=ctx_attn_metadata,
                            )
                            if all_valid:
                                return out_dense
                            return fused_scatter_to_padded(
                                out_dense.flatten(0, 1), inv_indices, bs, seq
                            )
                        out_unpad = self._attend_unpadded(
                            q_unpad,
                            k_unpad,
                            v_unpad,
                            bs=bs,
                            dense_seq=None,
                            cu_seqlens=cu_seqlens,
                            max_seqlen=max_seqlen,
                            mask_meta=attn_mask_meta,
                            ctx_attn_metadata=ctx_attn_metadata,
                        )
                        return fused_scatter_to_padded(out_unpad, inv_indices, bs, seq)
                elif (
                    varlen_meta_eligible
                    and self.backend == AttentionBackendEnum.FA
                    and _is_npu_tensor(q)
                    and not self.causal
                ):
                    out = self._forward_npu_masked_fa(
                        q,
                        k,
                        v,
                        attn_mask_meta,
                        ctx_attn_metadata,
                        q_prefix=q_prefix,
                        k_prefix=k_prefix,
                        v_prefix=v_prefix,
                    )
                    if out is not None:
                        return out

                if segmented_prefix:
                    q = torch.cat([q_prefix, q], dim=1)
                    k = torch.cat([k_prefix, k], dim=1)
                    v = torch.cat([v_prefix, v], dim=1)

                # an all-valid key mask masks nothing; the dense SDPA mask below
                # would pin a slow kernel (cutlassF on sm100)
                if (
                    attn_mask_meta is not None
                    and "indices" in attn_mask_meta
                    and attn_mask.dim() == 2
                    and not torch.is_floating_point(attn_mask)
                    and attn_mask_meta["indices"].shape[0] == attn_mask.numel()
                ):
                    return self.attn_impl.forward(q, k, v, ctx_attn_metadata)

                q_ = q.transpose(1, 2)
                k_ = k.transpose(1, 2)
                v_ = v.transpose(1, 2)
                mask = prepare_sdpa_mask(attn_mask, dtype=q_.dtype, device=q_.device)
                sdpa_context = (
                    sdpa_kernel(_PYTORCH_DEFAULT_CUDA_SDP_BACKENDS, set_priority=True)
                    if self.allow_cudnn_sdp and q_.device.type == "cuda"
                    else nullcontext()
                )
                with sdpa_context:
                    return torch.nn.functional.scaled_dot_product_attention(
                        q_,
                        k_,
                        v_,
                        attn_mask=mask,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=self.softmax_scale,
                    ).transpose(1, 2)

            if get_ring_parallel_world_size() > 1:
                if (
                    meta_only_pad
                    and self.backend == AttentionBackendEnum.FA
                    and not self.causal
                ):
                    return self._forward_ring_tail_pad(q, k, v, attn_mask_meta)
                raise NotImplementedError(
                    "USPAttention masked path supports ring parallelism only "
                    "for non-causal tail-pad metadata on the FA backend."
                )
            if attn_mask is not None and attn_mask.dim() != 2:
                raise NotImplementedError(
                    "USPAttention masked SP path currently expects a [B, S_local] key mask."
                )

            sp_size = get_ulysses_parallel_world_size()
            exchange = sp_size > 1 and not qkv_pre_all_to_all
            # the gathered sequence the attention below runs over
            gathered_seq = q.shape[1] * (sp_size if exchange else 1)
            tail_fa = (
                (
                    self._supports_cuda_varlen_unpad()
                    or (
                        meta_only_pad
                        and self.backend == AttentionBackendEnum.TORCH_SDPA
                    )
                )
                and meta_pad_start is not None
                and meta_pad_end is not None
                and meta_pad_end > meta_pad_start
                and q.device.type == "cuda"
                and q.dtype in (torch.float16, torch.bfloat16)
            )
            gathered_mask = gathered_mask_meta = None
            if not tail_fa:
                # If NCCL timeout/deadlock occurs here, check whether
                # attn_mask is inconsistent across SP ranks (None on some,
                # Tensor on others), which causes all_gather participant
                # mismatch. Upstream mask builders must ensure all ranks
                # produce the same mask type.
                if attn_mask is None:
                    # Meta-only tail-pad caller on a non-FA fallback: the
                    # gathered mask is fully determined by the pad span, no
                    # collective needed.
                    gathered_mask = torch.ones(
                        q.shape[0], gathered_seq, dtype=torch.bool, device=q.device
                    )
                    gathered_mask[:, meta_pad_start:meta_pad_end] = False
                else:
                    gathered_mask = sequence_model_parallel_all_gather(
                        attn_mask.contiguous(), dim=1
                    )
                gathered_rows = (q.shape[0], gathered_seq)
                if (
                    self._supports_cuda_varlen_unpad()
                    and gathered_mask.dtype
                    in (torch.bool, torch.uint8, torch.int32, torch.int64)
                    and q.device.type == "cuda"
                    and gathered_mask.device == q.device
                    and q.dtype in (torch.float16, torch.bfloat16)
                    and gathered_rows == gathered_mask.shape
                    and k.shape[:2] == v.shape[:2] == q.shape[:2]
                ):
                    gathered_mask_meta = build_varlen_mask_meta(gathered_mask)
                    assert gathered_mask_meta["inv_indices"].shape[0] == (
                        gathered_rows[0] * gathered_rows[1]
                    ), "gathered attn_mask shape does not match q/k/v"
                    if gathered_mask_meta["indices"].shape[0] == 0:
                        gathered_mask_meta = None

            def masked_attention(q, k, v):
                """Attention over the gathered sequence; heads are independent."""
                bs, seq = q.shape[0], q.shape[1]
                if tail_fa:
                    assert 0 <= meta_pad_start < meta_pad_end <= seq
                    cu_tail = attn_mask_meta.get("cu_seqlens_tail")
                    if cu_tail is not None and meta_pad_end == seq:
                        if self.backend == AttentionBackendEnum.FA:
                            # Zero-copy tail path: run varlen FA straight over
                            # the padded layout, each row split into
                            # [valid | pad] segments (no repacking).
                            assert cu_tail.numel() == 2 * bs + 1, (
                                "cu_seqlens_tail does not match the batch size"
                            )
                            out = flash_attn_varlen_func(
                                q=q.reshape(bs * seq, *q.shape[2:]),
                                k=k.reshape(bs * seq, *k.shape[2:]),
                                v=v.reshape(bs * seq, *v.shape[2:]),
                                cu_seqlens_q=cu_tail,
                                cu_seqlens_k=cu_tail,
                                max_seqlen_q=attn_mask_meta["max_seqlen_tail"],
                                max_seqlen_k=attn_mask_meta["max_seqlen_tail"],
                                softmax_scale=self.softmax_scale,
                                causal=False,
                                ver=_fa_backend.fa_ver,
                            ).reshape(bs, seq, *q.shape[2:])
                            # Match the packed paths: masked query rows read as zeros.
                            out[:, meta_pad_start:].zero_()
                            return out
                        # Dense backend impl: attend only the live prefix
                        # [:meta_pad_start] (zero-copy for bs == 1) and zero-fill
                        # the trailing pad rows.
                        q_live = q[:, :meta_pad_start]
                        k_live = k[:, :meta_pad_start]
                        v_live = v[:, :meta_pad_start]
                        if bs > 1:
                            q_live = q_live.contiguous()
                            k_live = k_live.contiguous()
                            v_live = v_live.contiguous()
                        out = q.new_empty((bs, seq, q.shape[2], v.shape[3]))
                        out[:, meta_pad_start:].zero_()
                        out_live = out[:, :meta_pad_start]
                        if not (
                            bs == 1
                            and self.attn_impl.forward_into(
                                q_live, k_live, v_live, out_live, ctx_attn_metadata
                            )
                        ):
                            out_live.copy_(
                                self.attn_impl.forward(
                                    q_live, k_live, v_live, ctx_attn_metadata
                                )
                            )
                        return out
                    valid_seq = seq - (meta_pad_end - meta_pad_start)
                    q_dense = torch.cat(
                        [q[:, :meta_pad_start], q[:, meta_pad_end:]], dim=1
                    )
                    k_dense = torch.cat(
                        [k[:, :meta_pad_start], k[:, meta_pad_end:]], dim=1
                    )
                    v_dense = torch.cat(
                        [v[:, :meta_pad_start], v[:, meta_pad_end:]], dim=1
                    )
                    if self.backend == AttentionBackendEnum.FA:
                        cu_seqlens = torch.arange(
                            0,
                            (bs + 1) * valid_seq,
                            valid_seq,
                            dtype=torch.int32,
                            device=q.device,
                        )
                        out_dense = flash_attn_varlen_func(
                            q=q_dense.reshape(bs * valid_seq, *q.shape[2:]),
                            k=k_dense.reshape(bs * valid_seq, *k.shape[2:]),
                            v=v_dense.reshape(bs * valid_seq, *v.shape[2:]),
                            cu_seqlens_q=cu_seqlens,
                            cu_seqlens_k=cu_seqlens,
                            max_seqlen_q=valid_seq,
                            max_seqlen_k=valid_seq,
                            softmax_scale=self.softmax_scale,
                            causal=False,
                            ver=_fa_backend.fa_ver,
                        ).reshape(bs, valid_seq, *q.shape[2:])
                    else:
                        out_dense = self.attn_impl.forward(
                            q_dense, k_dense, v_dense, ctx_attn_metadata
                        )
                    gap_out = out_dense.new_zeros(
                        bs,
                        meta_pad_end - meta_pad_start,
                        out_dense.shape[2],
                        out_dense.shape[3],
                    )
                    return torch.cat(
                        [
                            out_dense[:, :meta_pad_start],
                            gap_out,
                            out_dense[:, meta_pad_start:],
                        ],
                        dim=1,
                    )

                if gathered_mask_meta is not None:
                    indices = gathered_mask_meta["indices"]
                    all_valid = indices.shape[0] == bs * seq
                    if all_valid:
                        q_unpad, k_unpad, v_unpad = q, k, v
                    else:
                        q_unpad, k_unpad, v_unpad = _pack_qkv_for_indices(
                            q, k, v, indices
                        )
                    dense_seq = (
                        (indices.shape[0] if bs == 1 else seq)
                        if (bs == 1 or all_valid)
                        else None
                    )
                    out_attn = self._attend_unpadded(
                        q_unpad,
                        k_unpad,
                        v_unpad,
                        bs=bs,
                        dense_seq=dense_seq,
                        cu_seqlens=gathered_mask_meta["cu_seqlens"],
                        max_seqlen=gathered_mask_meta["max_seqlen"],
                        mask_meta=gathered_mask_meta,
                        ctx_attn_metadata=ctx_attn_metadata,
                    )
                    if all_valid:
                        return out_attn
                    out_flat = (
                        out_attn.flatten(0, 1) if dense_seq is not None else out_attn
                    )
                    return fused_scatter_to_padded(
                        out_flat, gathered_mask_meta["inv_indices"], bs, seq
                    )

                q_ = q.transpose(1, 2)
                k_ = k.transpose(1, 2)
                v_ = v.transpose(1, 2)
                k_, v_ = _repeat_kv_for_sdpa_bhsd(q_, k_, v_)
                mask = prepare_sdpa_mask(
                    gathered_mask, dtype=q_.dtype, device=q_.device
                )
                sdpa_context = (
                    sdpa_kernel(_PYTORCH_DEFAULT_CUDA_SDP_BACKENDS, set_priority=True)
                    if self.allow_cudnn_sdp and q_.device.type == "cuda"
                    else nullcontext()
                )
                with sdpa_context:
                    return torch.nn.functional.scaled_dot_product_attention(
                        q_,
                        k_,
                        v_,
                        attn_mask=mask,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=self.softmax_scale,
                    ).transpose(1, 2)

            def sequential():
                q_all, k_all, v_all = q, k, v
                if exchange:
                    qkv_fast = _ipc_input_a2a_qkv(q, k, v)
                    if qkv_fast is not None:
                        q_all, k_all, v_all = qkv_fast
                    else:
                        q_all, k_all, v_all = _usp_input_all_to_all_qkv(q, k, v)
                out = masked_attention(q_all, k_all, v_all)
                if sp_size > 1:
                    out = _usp_output_all_to_all(out, head_dim=2)
                return out

            if exchange:
                out = self._pipelined_ulysses(
                    q,
                    k,
                    v,
                    masked_attention,
                    sequential,
                    layout="masked-tail" if tail_fa else "masked",
                )
                if out is not None:
                    return out
            return sequential()

        if effective_skip_sp or get_sequence_parallel_world_size() == 1:
            # No sequence parallelism, just run local attention.
            out = self.attn_impl.forward(q, k, v, ctx_attn_metadata)
            return out

        sp_size = get_ulysses_parallel_world_size()
        if replicated_mode_count > 1:
            raise ValueError(
                "USPAttention supports at most one replicated-token mode per call."
            )
        # Replicated-token handling is keyed on the full SP group: with u=1,
        # r>1 the plain ring path would rotate the replicated tokens as if
        # they were sharded rows, double-counting them.
        sp_ws = get_sequence_parallel_world_size()
        if sp_ws > 1 and num_replicated_prefix > 0:
            return self._forward_with_replicated_prefix(
                q, k, v, ctx_attn_metadata, num_replicated_prefix
            )
        if sp_ws > 1 and num_replicated_suffix > 0:
            return self._forward_with_replicated_suffix(
                q, k, v, ctx_attn_metadata, num_replicated_suffix
            )
        if sp_ws > 1 and num_replicated_kv_prefix > 0:
            return self._forward_with_replicated_kv_prefix(
                q, k, v, ctx_attn_metadata, num_replicated_kv_prefix
            )

        if (
            sp_size > 1
            and not qkv_pre_all_to_all
            and get_ring_parallel_world_size() == 1
        ):
            out = self._forward_in_qkv_format(q, k, v, fp8_decision)
            if out is not None:
                return out

        if (
            sp_size > 1
            and not qkv_pre_all_to_all
            and get_ring_parallel_world_size() == 1
            and not self.enable_packed_qkv_input_a2a
        ):

            def attend(q_group, k_group, v_group):
                return self.attn_impl.forward(
                    q_group, k_group, v_group, ctx_attn_metadata
                )

            def sequential():
                qs, ks, vs = _usp_input_all_to_all_qkv(q, k, v)
                out = self.attn_impl.forward(qs, ks, vs, ctx_attn_metadata)
                return _usp_output_all_to_all(out, head_dim=2)

            out = self._pipelined_ulysses(
                q,
                k,
                v,
                attend,
                sequential,
                layout="dense",
                uses_dense_impl=True,
                attend_into=lambda q_group, k_group, v_group, out: (
                    self.attn_impl.forward_into(
                        q_group, k_group, v_group, out, ctx_attn_metadata
                    )
                ),
            )
            if out is not None:
                return out
            out = self._rocm_head_group_pipelined(q, k, v, attend)
            if out is not None:
                return out

        # Ulysses-style All-to-All for sequence/head sharding
        if sp_size > 1 and not qkv_pre_all_to_all:
            # -> [B, S, H_local, D]
            # The overlapped exchange (side stream + async work handles) cannot
            # be traced; compiled graphs take the plain all-to-all.
            if (
                self.enable_packed_qkv_input_a2a
                and q.device.type == "cuda"
                and not torch.compiler.is_compiling()
            ):
                k, v = _expand_kv_heads_for_ulysses(
                    k, v, q.shape[2], sp_size, head_dim=2
                )
                q, k, v = async_a2a_communicate(
                    [q, k, v],
                    sp_size,
                    get_sp_group().ulysses_group,
                    self._get_usp_a2a_stream(),
                    local_seq_2_local_head=True,
                )
                q = q.contiguous()
                k = k.contiguous()
                v = v.contiguous()
            else:
                q, k, v = _usp_input_all_to_all_qkv(q, k, v)

        # Ring Attention within subgroups or local attention
        if get_ring_parallel_world_size() > 1:
            out = ring_attn(
                q,
                k,
                v,
                attn_impl=self.attn_impl,
                is_causal=self.causal,
                dropout_p=self.dropout_p,
                agreement_cache=self._ring_agreement_cache(),
                agreement_key=self._ring_backend_override,
            )
        else:
            # -> [B, S, H_local, D]
            out = self.attn_impl.forward(q, k, v, ctx_attn_metadata)

        # Ulysses-style All-to-All to restore original sharding
        if sp_size > 1:
            # -> [B, S_local, H, D]
            out = _usp_output_all_to_all(out, head_dim=2)

        return out

    def _forward_in_qkv_format(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        fp8_decision: tuple[_Fp8ExchangeKey, bool] | None,
    ) -> torch.Tensor | None:
        """Dense Ulysses attention exchanged in the backend's own Q/K/V format.

        The same bytes as the BF16 exchange (UlyssesQKVFormat's contract) with
        fewer of them on the wire. A request that opted into FP8 exchanges
        (``ulysses_comm_quantization="fp8"``) gets them for a 16-bit backend.
        None when neither applies.
        """
        if (
            torch.compiler.is_compiling()
            or get_request_skip_softmax_params() is not None
            or k.shape[2] % get_ulysses_parallel_world_size() != 0
        ):
            return None
        qkv_format = None
        # duck-typed impls that are not AttentionImpl subclasses offer no format
        offer = getattr(self.attn_impl, "ulysses_qkv_format", None)
        if envs.SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT and offer is not None:
            qkv_format = offer(q, k, v, get_sp_group().ulysses_group)
        if qkv_format is None:
            if not ulysses_fp8_exchange.request_wants_fp8_exchange():
                return None
            world = get_ulysses_parallel_world_size()
            if fp8_decision is not None and fp8_decision[0] == _fp8_exchange_key(
                q, k, v, world
            ):
                fp8_supported = fp8_decision[1]
            else:
                fp8_supported = ulysses_fp8_exchange.Fp8ExchangeFormat.supports(
                    q, k, v, world
                )
            if not fp8_supported:
                return None
            metadata = get_forward_context().attn_metadata
            qkv_format = ulysses_fp8_exchange.Fp8ExchangeFormat(
                lambda q, k, v: self.attn_impl.forward(q, k, v, metadata),
                world,
                q.shape[-1],
            )
        return ulysses_attention_in_format(qkv_format, q, k, v)

    def _new_bcg_output(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        num_replicated_prefix: int = 0,
        num_replicated_suffix: int = 0,
        num_replicated_kv_prefix: int = 0,
        skip_sequence_parallel_override: bool = False,
        attn_mask_meta: dict | None = None,
        qkv_pre_all_to_all: bool = False,
        seq_lens: list[int] | None = None,
        q_prefix: torch.Tensor | None = None,
        k_prefix: torch.Tensor | None = None,
        v_prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, rows, heads = q.shape[:3]
        skip_sp = self.skip_sequence_parallel or skip_sequence_parallel_override
        if qkv_pre_all_to_all and not skip_sp:
            ulysses = get_ulysses_parallel_world_size()
            # q arrives head-sharded; the output all-to-all shards it by rows.
            rows, heads = rows // ulysses, heads * ulysses
        if q_prefix is not None and attn_mask is not None:
            # The masked local path attends over the segmented prefix rows too.
            rows += q_prefix.shape[1]
        return q.new_empty((batch, rows, heads, v.shape[-1]))

    def _pipelined_ulysses(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attend,
        sequential,
        *,
        layout: str,
        replicated=(None, None, None),
        replicated_first: bool = True,
        attend_into=None,
        fill_all=None,
        checked_groups: int | None = None,
        uses_dense_impl: bool = False,
        seq_lens: list[int] | None = None,
    ) -> torch.Tensor | None:
        """Ulysses attention with the exchange pipelined over head groups.

        The building block every Ulysses path of this layer goes through: q/k/v
        are the call's ``[B, S_local, H, D]`` sequence shards and ``replicated``
        the rows every rank holds (see ``ulysses_pipelined_attention``).
        ``attend(q, k, v)`` is the path's attention over the gathered sequence,
        given one head group at a time, and ``sequential()`` the path's own
        exchange-attend-exchange: the first call of each shape runs both and
        keeps the pipeline only if every rank sees the same bytes. Returns
        None, so the caller runs ``sequential()`` itself, when this call
        cannot pipeline.
        """
        # checked_groups must come from _ulysses_pipeline_groups(), not a raw count.
        groups = (
            checked_groups
            if checked_groups is not None
            else _ulysses_pipeline_groups(self, q, k)
        )
        if groups is None:
            return None
        route: str | None = None
        h_local = 0
        h_kv_local = 0
        if uses_dense_impl and hasattr(self.attn_impl, "pipeline_routing_decision"):
            world = get_ulysses_parallel_world_size()
            if world > 0 and q.shape[2] % world == 0 and k.shape[2] % world == 0:
                h_local = q.shape[2] // world
                h_kv_local = k.shape[2] // world
                rep_q = 0 if replicated[0] is None else replicated[0].shape[1]
                rep_k = 0 if replicated[1] is None else replicated[1].shape[1]
                total_seq = (
                    sum(seq_lens) if seq_lens is not None else world * q.shape[1]
                )
                route = get_pipeline_routing_decision(
                    self.attn_impl,
                    batch=q.shape[0],
                    sq=total_seq + rep_q,
                    skv=(total_seq if seq_lens is not None else world * k.shape[1])
                    + rep_k,
                    num_heads=h_local,
                    num_kv_heads=h_kv_local,
                    head_dim=q.shape[3],
                    value_head_dim=v.shape[3],
                    dtype=q.dtype,
                    device=q.device,
                )
        # shapes the transport already turned down stay down (too short to
        # split, buffers that do not fit, a backend that failed the first-sight
        # check); skip straight to the sequential path for them
        key = (
            layout,
            groups,
            self.backend,
            q.shape,
            k.shape,
            v.shape,
            q.stride(),
            k.stride(),
            v.stride(),
            tuple(None if t is None else (t.shape, t.stride()) for t in replicated),
            replicated_first,
            None if seq_lens is None else tuple(int(s) for s in seq_lens),
        )
        if route is not None:
            key = (*key, route)
        if key in self._pipeline_declined:
            return None
        if (
            get_ring_parallel_world_size() > 1
            or get_request_skip_softmax_params() is not None
        ):
            return None
        from sglang.multimodal_gen.runtime.distributed.device_communicators import (
            ipc_a2a_multi,
        )

        if route == "flashinfer_cute_dsl":
            from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
                pipeline_head_group_routing,
                track_transient_fallback,
            )

            base_attend = attend

            def attend(q_group, k_group, v_group):
                with pipeline_head_group_routing(h_local, h_kv_local):
                    return base_attend(q_group, k_group, v_group)

            if attend_into is not None:
                base_attend_into = attend_into

                def attend_into(q_group, k_group, v_group, out):
                    with pipeline_head_group_routing(h_local, h_kv_local):
                        return base_attend_into(q_group, k_group, v_group, out)

        def reference():
            # once per shape: leave no staging behind that later calls never use
            with uncached_a2a_staging():
                return sequential()

        signature: tuple[Any, ...] = (
            type(self.attn_impl).__name__,
            self.causal,
            self.softmax_scale,
            layout,
        )
        if route is not None:
            signature = (*signature, route)

        track_fallback = sequential is not None and route == "flashinfer_cute_dsl"
        ipc_state = ipc_a2a_multi.IPC_A2A_MULTI if track_fallback else None
        prev_mismatched = (
            frozenset(ipc_state.mismatched) if ipc_state is not None else None
        )
        fallback_ctx = track_transient_fallback() if track_fallback else nullcontext()
        with fallback_ctx as fallback_flag:
            out = ipc_a2a_multi.ulysses_pipelined_attention(
                q,
                k,
                v,
                attend,
                groups,
                sequential=None if sequential is None else reference,
                signature=signature,
                replicated=replicated,
                replicated_first=replicated_first,
                attend_into=attend_into,
                fill_all=fill_all,
                seq_lens=seq_lens,
            )
        if ipc_state is not None and prev_mismatched is not None:
            newly_mismatched = ipc_state.mismatched - prev_mismatched
            if newly_mismatched:
                reconcile_transient_verification_mismatch(
                    ipc_state,
                    newly_mismatched,
                    had_transient_fallback=bool(fallback_flag and fallback_flag[0]),
                )
        if out is None:
            self._pipeline_declined.add(key)
        return out

    def forward_into(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
    ) -> bool:
        """Unmasked local attention written straight into ``out`` (any token stride).

        Returns False, having written nothing, when the call is not the plain
        single-rank dense case -- the caller then runs ``forward`` and copies.
        Takes no mask or replicated-token arguments: every path that needs them
        rewrites the sequence, so there is nothing to write through.
        """
        if (
            not (self.skip_sequence_parallel or get_sequence_parallel_world_size() == 1)
            or self.capture_dense_attention is True
            or get_request_skip_softmax_params() is not None
        ):
            return False
        return self.attn_impl.forward_into(
            q, k, v, out, get_forward_context().attn_metadata
        )

    def forward_qk_filled(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, fill_all
    ) -> torch.Tensor | None:
        """Dense Ulysses attention whose q/k exchange blocks ``fill_all`` writes.

        ``q``/``k`` are the caller's raw projections: ``fill_all`` (see
        ``ulysses_pipelined_attention``) writes what ``forward`` would read into
        every exchange block, this rank's own slot rows included, so no own-row
        copy runs. Returns None, having written nothing, when the call would not
        take the pipelined dense path; the caller then runs ``forward`` itself.
        """
        # Drop any unconsumed handoff if a prior yield never reached forward().
        if self._fp8_exchange_decision is not None:
            self._fp8_exchange_decision = None
        sp_ws = get_sequence_parallel_world_size()
        if (
            self.skip_sequence_parallel
            or sp_ws == 1
            or get_ulysses_parallel_world_size() != sp_ws
            or self.enable_packed_qkv_input_a2a
            or get_request_skip_softmax_params() is not None
        ):
            return None
        groups: int | None = None
        fp8_world: int | None = None
        # The filled pipeline is 16-bit only, and FP8 applies only to Ulysses;
        # exit before probing FP8 when pipelining cannot run, and probe before
        # yielding so unsupported GPUs or shapes keep this pipeline.
        if (
            self.sp_attention_mode == "ulysses"
            and ulysses_fp8_exchange.request_wants_fp8_exchange()
        ):
            groups = _ulysses_pipeline_groups(self, q, k)
            if groups is None:
                return None
            fp8_world = sp_ws
            if ulysses_fp8_exchange.Fp8ExchangeFormat.supports(q, k, v, fp8_world):
                self._fp8_exchange_decision = (
                    _fp8_exchange_key(q, k, v, fp8_world),
                    True,
                )
                return None
        ctx_attn_metadata = get_forward_context().attn_metadata
        out = self._pipelined_ulysses(
            q,
            k,
            v,
            lambda q_group, k_group, v_group: self.attn_impl.forward(
                q_group, k_group, v_group, ctx_attn_metadata
            ),
            # no first-sight reference: the pipelined backends attend a head group
            # exactly as inside the full call (PIPELINED_ATTENTION_BACKENDS)
            None,
            layout="dense-filled",
            uses_dense_impl=True,
            attend_into=lambda q_group, k_group, v_group, out: (
                self.attn_impl.forward_into(
                    q_group, k_group, v_group, out, ctx_attn_metadata
                )
            ),
            fill_all=fill_all,
            checked_groups=groups,
        )
        # Record False only on fallthrough; a successful pipeline skips forward().
        if out is None and fp8_world is not None:
            self._fp8_exchange_decision = (
                _fp8_exchange_key(q, k, v, fp8_world),
                False,
            )
        return out

    def _rocm_head_group_pipelined(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attend
    ) -> torch.Tensor | None:
        """ROCm: overlap the Ulysses exchanges with attention over head groups.

        Opt-in with SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=<n> (n > 1; the
        default auto value keeps the plain exchange on ROCm). The packed q/k/v
        exchange of every head group is queued up front on the collective
        stream, and group g's output exchange runs while group g + 1 attends.
        Heads attend independently, so the result equals the sequential path's.
        Returns None, so the caller runs the plain exchange, when it does not
        apply (batch > 1, heads not divisible, compile or graph capture).
        """
        groups = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
        if (
            groups <= 1
            or not current_platform.is_rocm()
            or not q.is_cuda
            or q.shape[0] != 1
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        world_size = get_ulysses_parallel_world_size()
        if (
            q.shape != k.shape
            or q.shape != v.shape
            or q.shape[2] % (world_size * groups) != 0
        ):
            return None
        out = ulysses_head_group_pipelined_attention(
            q[0],
            k[0],
            v[0],
            lambda qg, kg, vg: attend(qg[None], kg[None], vg[None])[0].contiguous(),
            groups,
        )
        return out.unsqueeze(0)

    def _forward_ring_tail_pad(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask_meta: dict,
    ) -> torch.Tensor:
        """Ring attention for a tail-padded shard.

        After the Ulysses all-to-all each ring rank holds one contiguous block
        of the gathered sequence, and the tail-pad invariant keeps all padding
        at the global tail — exactly the ring kernel's real-length clamp, so
        no masks or repacking are needed. Pad rows receive garbage output,
        which the tail-pad consumers already trim.
        """
        q, k, v = _usp_input_all_to_all_qkv(q, k, v)
        out = _ring_attention_varlen(
            q.squeeze(0),
            k.squeeze(0),
            v.squeeze(0),
            attn_impl=self.attn_impl,
            real_seq_len=int(attn_mask_meta["pad_start"]),
            ring_ws=get_ring_parallel_world_size(),
        ).reshape_as(q)
        # Match the Ulysses tail path: masked query rows read as zeros. This
        # rank's chunk covers global rows [rank*chunk, (rank+1)*chunk).
        pad_from = (
            int(attn_mask_meta["pad_start"]) - get_ring_parallel_rank() * out.shape[1]
        )
        if pad_from < out.shape[1]:
            out[:, max(pad_from, 0) :].zero_()
        return _usp_output_all_to_all(out, head_dim=2)

    @staticmethod
    def _gather_sharded_sequence(
        tensor: torch.Tensor,
        num_replicated_prefix: int = 0,
        num_replicated_suffix: int = 0,
        *,
        all_gather_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if num_replicated_prefix and num_replicated_suffix:
            raise ValueError(
                "Replicated prefix and suffix cannot be used at the same time."
            )
        gather_fn = (
            sequence_model_parallel_all_gather
            if all_gather_fn is None
            else all_gather_fn
        )

        # A dim-1 slice keeps the original row stride, and Flux2 K/V are views
        # from qkv.chunk, so neither form is contiguous. all_gather_into_tensor
        # rejects a non-contiguous input, so materialize before the collective.
        if num_replicated_prefix:
            replicated = tensor[:, :num_replicated_prefix]
            sharded = tensor[:, num_replicated_prefix:].contiguous()
            gathered = gather_fn(sharded, dim=1)
            return torch.cat([replicated, gathered], dim=1)

        if num_replicated_suffix:
            replicated = tensor[:, -num_replicated_suffix:]
            sharded = tensor[:, :-num_replicated_suffix].contiguous()
            gathered = gather_fn(sharded, dim=1)
            return torch.cat([gathered, replicated], dim=1)

        return gather_fn(tensor.contiguous(), dim=1)

    def _attend_kv_gather_masked(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        query_mask: torch.Tensor,
        key_mask: torch.Tensor,
        explicit_mask: bool,
        attn_mask_meta: dict | None,
        cached: dict,
    ) -> torch.Tensor:
        if (
            _VARLEN_FA_ENABLED
            and (
                self.backend == AttentionBackendEnum.FA
                or (
                    self.backend == AttentionBackendEnum.DYNAMIC_CUDNN_SDPA
                    and getattr(self.attn_impl, "supports_asymmetric_varlen", False)
                    and not getattr(self, "causal", False)
                    and torch.version.hip is None
                )
            )
            and q.device.type == "cuda"
            and q.dtype in (torch.float16, torch.bfloat16)
        ):
            if (
                explicit_mask
                and attn_mask_meta is not None
                and all(
                    key in attn_mask_meta
                    for key in (
                        "indices",
                        "cu_seqlens",
                        "max_seqlen",
                        "inv_indices",
                    )
                )
                and attn_mask_meta["inv_indices"].shape[0] == q.shape[0] * q.shape[1]
            ):
                query_meta = attn_mask_meta
            else:
                query_meta = cached.get("query_meta")
                if query_meta is None:
                    query_meta = build_varlen_mask_meta(query_mask)
                    cached["query_meta"] = query_meta
            key_meta = cached.get("key_meta")
            if key_meta is None:
                key_meta = build_varlen_mask_meta(key_mask)
                cached["key_meta"] = key_meta

            if query_meta["indices"].shape[0] == 0:
                return q.new_zeros((*q.shape[:-1], v.shape[-1]))
            if key_meta["indices"].shape[0] > 0:
                batch_size, query_len = q.shape[:2]
                q_unpad = q.reshape(-1, *q.shape[2:]).index_select(
                    0, query_meta["indices"]
                )
                k_unpad = k.reshape(-1, *k.shape[2:]).index_select(
                    0, key_meta["indices"]
                )
                v_unpad = v.reshape(-1, *v.shape[2:]).index_select(
                    0, key_meta["indices"]
                )
                if self.backend == AttentionBackendEnum.FA:
                    out_unpad = flash_attn_varlen_func(
                        q=q_unpad,
                        k=k_unpad,
                        v=v_unpad,
                        cu_seqlens_q=query_meta["cu_seqlens"],
                        cu_seqlens_k=key_meta["cu_seqlens"],
                        max_seqlen_q=query_meta["max_seqlen"],
                        max_seqlen_k=key_meta["max_seqlen"],
                        softmax_scale=self.softmax_scale,
                        causal=False,
                        ver=_fa_backend.fa_ver,
                    )
                else:
                    out_unpad = self.attn_impl.forward_varlen(
                        q_unpad,
                        k_unpad,
                        v_unpad,
                        cu_seqlens=query_meta["cu_seqlens"],
                        max_seqlen=query_meta["max_seqlen"],
                        cu_seqlens_host=query_meta.get("cu_seqlens_host"),
                        cu_seqlens_k=key_meta["cu_seqlens"],
                        max_seqlen_k=key_meta["max_seqlen"],
                        cu_seqlens_k_host=key_meta.get("cu_seqlens_host"),
                    )
                return fused_scatter_to_padded(
                    out_unpad,
                    query_meta["inv_indices"],
                    batch_size,
                    query_len,
                )

        q_ = q.transpose(1, 2)
        k_ = k.transpose(1, 2)
        v_ = v.transpose(1, 2)
        k_, v_ = _repeat_kv_for_sdpa_bhsd(q_, k_, v_)

        sdpa_context = (
            sdpa_kernel(_PYTORCH_DEFAULT_CUDA_SDP_BACKENDS, set_priority=True)
            if self.allow_cudnn_sdp and q_.device.type == "cuda"
            else nullcontext()
        )
        with sdpa_context:
            out = torch.nn.functional.scaled_dot_product_attention(
                q_,
                k_,
                v_,
                attn_mask=key_mask[:, None, None, :],
                dropout_p=0.0,
                is_causal=False,
                scale=self.softmax_scale,
            ).transpose(1, 2)
        return out * query_mask[:, :, None, None]

    def _maybe_attend_kv_gather_tail_pad(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attn_mask_meta: dict,
        outer_rank: int,
        ctx_attn_metadata,
    ) -> torch.Tensor | None:
        pad_start = attn_mask_meta.get("pad_start", attn_mask_meta.get("gap_start"))
        pad_end = attn_mask_meta.get("pad_end", attn_mask_meta.get("gap_end"))
        if pad_start is None or pad_end is None or int(pad_end) != k.shape[1]:
            return None
        pad_start_i = int(pad_start)
        q_len = q.shape[1]
        pad_from = pad_start_i - outer_rank * q_len
        if pad_start_i <= 0 or pad_from <= 0:
            return q.new_zeros((*q.shape[:-1], v.shape[-1]))
        k_live = k[:, :pad_start_i]
        v_live = v[:, :pad_start_i]
        if q.shape[0] > 1:
            k_live = k_live.contiguous()
            v_live = v_live.contiguous()
        if pad_from >= q_len:
            return self.attn_impl.forward(q, k_live, v_live, ctx_attn_metadata)
        q_live = q[:, :pad_from]
        if q.shape[0] > 1:
            q_live = q_live.contiguous()
        out_live = self.attn_impl.forward(q_live, k_live, v_live, ctx_attn_metadata)
        out = out_live.new_zeros((*q.shape[:2], out_live.shape[2], out_live.shape[3]))
        out[:, :pad_from].copy_(out_live)
        return out

    def _forward_with_kv_gather(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx_attn_metadata,
        attn_mask: torch.Tensor | None,
        attn_mask_meta: dict | None,
        num_replicated_prefix: int,
        num_replicated_suffix: int,
        num_replicated_kv_prefix: int,
    ) -> torch.Tensor:
        if attn_mask is not None and num_replicated_kv_prefix:
            raise NotImplementedError(
                "K/V-gather SP masked attention does not support a KV-only prefix."
            )

        kv_prefix = num_replicated_prefix or num_replicated_kv_prefix
        gathered = None
        if _IPC_KV_GATHER_ENABLED and not kv_prefix and not num_replicated_suffix:
            # Opt-in: one IPC exchange for K and V instead of two NCCL gathers.
            gathered = _ipc_kv_gather(k, v, get_sp_world_size())
        if gathered is not None:
            k, v = gathered
        else:
            k = self._gather_sharded_sequence(
                k,
                num_replicated_prefix=kv_prefix,
                num_replicated_suffix=num_replicated_suffix,
            )
            v = self._gather_sharded_sequence(
                v,
                num_replicated_prefix=kv_prefix,
                num_replicated_suffix=num_replicated_suffix,
            )

        if attn_mask is None and attn_mask_meta is None:
            return self.attn_impl.forward(q, k, v, ctx_attn_metadata)

        if (
            attn_mask is None
            and attn_mask_meta is not None
            and not kv_prefix
            and not num_replicated_suffix
        ):
            out = self._maybe_attend_kv_gather_tail_pad(
                q,
                k,
                v,
                attn_mask_meta=attn_mask_meta,
                outer_rank=get_sp_parallel_rank(),
                ctx_attn_metadata=ctx_attn_metadata,
            )
            if out is not None:
                return out

        attn_mask, explicit_mask = _normalize_kv_gather_mask(
            attn_mask,
            attn_mask_meta,
            batch_size=q.shape[0],
            local_q_len=q.shape[1],
            device=q.device,
            num_replicated_prefix=num_replicated_prefix,
            num_replicated_suffix=num_replicated_suffix,
        )

        cache_key = (
            tuple(attn_mask.shape),
            num_replicated_prefix,
            num_replicated_suffix,
            explicit_mask,
        )
        mask_cache = None
        if attn_mask_meta is not None:
            mask_cache = attn_mask_meta.get("_kv_gather_cache")
        cached = mask_cache.get(cache_key) if mask_cache is not None else None
        if cached is None:
            key_mask = self._gather_sharded_sequence(
                attn_mask,
                num_replicated_prefix=num_replicated_prefix,
                num_replicated_suffix=num_replicated_suffix,
            )
            cached = {"key_mask": key_mask}
            if attn_mask_meta is not None:
                if mask_cache is None:
                    mask_cache = {}
                    attn_mask_meta["_kv_gather_cache"] = mask_cache
                mask_cache[cache_key] = cached
        else:
            key_mask = cached["key_mask"]

        return self._attend_kv_gather_masked(
            q,
            k,
            v,
            query_mask=attn_mask,
            key_mask=key_mask,
            explicit_mask=explicit_mask,
            attn_mask_meta=attn_mask_meta,
            cached=cached,
        )

    def _forward_with_2d_ulysses_kv_gather(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx_attn_metadata,
        attn_mask: torch.Tensor | None,
        attn_mask_meta: dict | None,
        num_replicated_prefix: int,
        num_replicated_suffix: int,
        num_replicated_kv_prefix: int,
    ) -> torch.Tensor:
        """2D SP: inner Ulysses all-to-all (size U) x outer K/V all-gather (size K)."""
        u_ws, u_rank = get_ulysses_ctx()
        kv_ws, kv_rank = get_kv_gather_ctx()

        q_rep = k_rep = v_rep = None
        if num_replicated_prefix > 0:
            q_rep, q_shard = q[:, :num_replicated_prefix], q[:, num_replicated_prefix:]
            k_rep, k_shard = k[:, :num_replicated_prefix], k[:, num_replicated_prefix:]
            v_rep, v_shard = v[:, :num_replicated_prefix], v[:, num_replicated_prefix:]
        elif num_replicated_suffix > 0:
            q_shard, q_rep = (
                q[:, :-num_replicated_suffix],
                q[:, -num_replicated_suffix:],
            )
            k_shard, k_rep = (
                k[:, :-num_replicated_suffix],
                k[:, -num_replicated_suffix:],
            )
            v_shard, v_rep = (
                v[:, :-num_replicated_suffix],
                v[:, -num_replicated_suffix:],
            )
        elif num_replicated_kv_prefix > 0:
            q_shard = q
            k_rep, k_shard = (
                k[:, :num_replicated_kv_prefix],
                k[:, num_replicated_kv_prefix:],
            )
            v_rep, v_shard = (
                v[:, :num_replicated_kv_prefix],
                v[:, num_replicated_kv_prefix:],
            )
        else:
            q_shard, k_shard, v_shard = q, k, v

        # Inner Ulysses A2A: [B, S/(U*K), H, D] -> [B, S/K, H/U, D].
        q_u, k_u, v_u = _usp_input_all_to_all_qkv(q_shard, k_shard, v_shard)
        # Outer K/V all-gather over kv_gather_group: [B, S/K, H_kv/U, D] -> [B, S, H_kv/U, D].
        k_full = kv_gather_parallel_all_gather(k_u, dim=1)
        v_full = kv_gather_parallel_all_gather(v_u, dim=1)

        if k_rep is not None:
            k_rep_local, v_rep_local = _slice_replicated_kv_for_ulysses(
                k_rep, v_rep, q.shape[2], u_ws, u_rank, kv_h_local=k_u.shape[2]
            )
            if q_rep is not None:
                h_local = q_u.shape[2]
                h_start = u_rank * h_local
                q_rep_local = q_rep[:, :, h_start : h_start + h_local, :].contiguous()
            else:
                q_rep_local = None

            if num_replicated_suffix > 0:
                q_cat = torch.cat([q_u, q_rep_local], dim=1)
                k_cat = torch.cat([k_full, k_rep_local], dim=1)
                v_cat = torch.cat([v_full, v_rep_local], dim=1)
            else:
                q_cat = (
                    torch.cat([q_rep_local, q_u], dim=1)
                    if q_rep_local is not None
                    else q_u
                )
                k_cat = torch.cat([k_rep_local, k_full], dim=1)
                v_cat = torch.cat([v_rep_local, v_full], dim=1)
        else:
            q_cat, k_cat, v_cat = q_u, k_full, v_full

        out_cat = self._attend_2d_kv_gather(
            q_cat,
            k_cat,
            v_cat,
            ctx_attn_metadata=ctx_attn_metadata,
            attn_mask=attn_mask,
            attn_mask_meta=attn_mask_meta,
            num_replicated_prefix=num_replicated_prefix,
            num_replicated_suffix=num_replicated_suffix,
            local_q_len=q.shape[1],
            u_ws=u_ws,
            kv_ws=kv_ws,
            kv_rank=kv_rank,
        )

        if num_replicated_prefix > 0:
            out_rep = ulysses_parallel_all_gather(
                out_cat[:, :num_replicated_prefix], dim=2
            )
            out_shard = _usp_output_all_to_all(
                out_cat[:, num_replicated_prefix:], head_dim=2
            )
            return torch.cat([out_rep, out_shard], dim=1)
        if num_replicated_suffix > 0:
            out_shard = _usp_output_all_to_all(
                out_cat[:, :-num_replicated_suffix], head_dim=2
            )
            out_rep = ulysses_parallel_all_gather(
                out_cat[:, -num_replicated_suffix:], dim=2
            )
            return torch.cat([out_shard, out_rep], dim=1)
        return _usp_output_all_to_all(out_cat, head_dim=2)

    def _attend_2d_kv_gather(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        *,
        ctx_attn_metadata,
        attn_mask: torch.Tensor | None,
        attn_mask_meta: dict | None,
        num_replicated_prefix: int,
        num_replicated_suffix: int,
        local_q_len: int,
        u_ws: int,
        kv_ws: int,
        kv_rank: int,
    ) -> torch.Tensor:
        if attn_mask is None and attn_mask_meta is None:
            return self.attn_impl.forward(q_cat, k_cat, v_cat, ctx_attn_metadata)

        # Fast zero-mask tail-pad path: slice valid keys directly and zero
        # trailing query rows on outer ranks past pad_start.
        if (
            attn_mask is None
            and attn_mask_meta is not None
            and not num_replicated_prefix
            and not num_replicated_suffix
        ):
            out = self._maybe_attend_kv_gather_tail_pad(
                q_cat,
                k_cat,
                v_cat,
                attn_mask_meta=attn_mask_meta,
                outer_rank=kv_rank,
                ctx_attn_metadata=ctx_attn_metadata,
            )
            if out is not None:
                return out

        attn_mask, explicit_mask = _normalize_kv_gather_mask(
            attn_mask,
            attn_mask_meta,
            batch_size=q_cat.shape[0],
            local_q_len=local_q_len,
            device=q_cat.device,
            num_replicated_prefix=num_replicated_prefix,
            num_replicated_suffix=num_replicated_suffix,
        )

        cache_key = (
            "2d",
            u_ws,
            kv_ws,
            tuple(attn_mask.shape),
            num_replicated_prefix,
            num_replicated_suffix,
            explicit_mask,
        )
        mask_cache = None
        if attn_mask_meta is not None:
            mask_cache = attn_mask_meta.get("_kv_gather_cache")
        cached = mask_cache.get(cache_key) if mask_cache is not None else None
        if cached is None:
            q_mask = self._gather_sharded_sequence(
                attn_mask,
                num_replicated_prefix=num_replicated_prefix,
                num_replicated_suffix=num_replicated_suffix,
                all_gather_fn=ulysses_parallel_all_gather,
            )
            key_mask = self._gather_sharded_sequence(
                q_mask,
                num_replicated_prefix=num_replicated_prefix,
                num_replicated_suffix=num_replicated_suffix,
                all_gather_fn=kv_gather_parallel_all_gather,
            )
            cached = {"query_mask": q_mask, "key_mask": key_mask}
            if attn_mask_meta is not None:
                if mask_cache is None:
                    mask_cache = {}
                    attn_mask_meta["_kv_gather_cache"] = mask_cache
                mask_cache[cache_key] = cached
        else:
            q_mask = cached["query_mask"]
            key_mask = cached["key_mask"]

        return self._attend_kv_gather_masked(
            q_cat,
            k_cat,
            v_cat,
            query_mask=q_mask,
            key_mask=key_mask,
            explicit_mask=False,
            attn_mask_meta=None,
            cached=cached,
        )

    def _forward_with_replicated_prefix(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx_attn_metadata,
        num_rep: int,
        attn_mask: torch.Tensor | None = None,
        drop_masked_query_rows: bool = False,
        joint_mask_memo_host=None,
    ) -> torch.Tensor:
        """Ulysses attention where the first *num_rep* tokens are replicated
        across SP ranks (e.g. text tokens) and should NOT be duplicated by the
        all-to-all.

        Strategy:
        1. Split q/k/v into replicated prefix and SP-sharded suffix.
        2. All-to-all only the sharded suffix (gathers sequence, shards heads).
        3. Locally slice the replicated prefix to the same head shard.
        4. Concatenate [prefix_h_local, gathered_suffix] and run attention.
        5. Split output, all-to-all back the suffix, all-gather prefix heads.

        ``attn_mask`` is a [B, num_rep + S_local] key mask in the caller's
        local layout: its prefix columns are replicated (identical on every
        rank) and its suffix columns are gathered to match step 2's sequence
        gather, so step 4 can apply it exactly as a single rank would.
        """
        sp_size = get_ulysses_parallel_world_size()
        u_rank = get_ulysses_parallel_rank()

        q_rep, q_shard = q[:, :num_rep], q[:, num_rep:]
        k_rep, k_shard = k[:, :num_rep], k[:, num_rep:]
        v_rep, v_shard = v[:, :num_rep], v[:, num_rep:]

        joint_mask = joint_mask_meta = None
        if attn_mask is not None:
            cache_key = (
                num_rep,
                sp_size,
                tuple(attn_mask.shape),
                get_current_replay_token(),
            )
            host = (
                joint_mask_memo_host if joint_mask_memo_host is not None else attn_mask
            )
            cached = getattr(host, "_sglang_usp_joint_mask_cache", None)
            if cached is not None and cached[0] == cache_key:
                _, joint_mask, joint_mask_meta = cached
            else:
                mask_suffix = sequence_model_parallel_all_gather(
                    attn_mask[:, num_rep:].contiguous(), dim=1
                )
                joint_mask = torch.cat([attn_mask[:, :num_rep], mask_suffix], dim=1)
                if drop_masked_query_rows:
                    joint_mask_meta = build_varlen_mask_meta(joint_mask)
                host._sglang_usp_joint_mask_cache = (
                    cache_key,
                    joint_mask,
                    joint_mask_meta,
                )

        def attend(q_group, k_group, v_group):
            if joint_mask is not None:
                return self._masked_local_attention(
                    q_group,
                    k_group,
                    v_group,
                    joint_mask,
                    attn_mask_meta=joint_mask_meta,
                    attn_metadata=ctx_attn_metadata,
                )
            return self.attn_impl.forward(q_group, k_group, v_group, ctx_attn_metadata)

        def sequential():
            q_gathered, k_gathered, v_gathered = _usp_input_all_to_all_qkv(
                q_shard, k_shard, v_shard
            )
            h_local = q_gathered.shape[2]
            h_start = u_rank * h_local
            q_local = q_rep[:, :, h_start : h_start + h_local, :].contiguous()
            k_local, v_local = _slice_replicated_kv_for_ulysses(
                k_rep,
                v_rep,
                q.shape[2],
                sp_size,
                u_rank,
                kv_h_local=k_gathered.shape[2],
            )

            out = self._replicated_kv_attention(
                torch.cat([q_local, q_gathered], dim=1),
                k_gathered,
                v_gathered,
                k_local,
                v_local,
                ctx_attn_metadata,
                attn_mask=joint_mask,
                attn_mask_meta=joint_mask_meta,
            )

            out_rep = out[:, :num_rep]
            out_shard = _usp_output_all_to_all(out[:, num_rep:], head_dim=2)

            if sp_size > 1:
                gathered = [torch.empty_like(out_rep) for _ in range(sp_size)]
                torch.distributed.all_gather(
                    gathered,
                    out_rep.contiguous(),
                    group=get_sp_group().ulysses_group,
                )
                out_rep = torch.cat(gathered, dim=2)

            return torch.cat([out_rep, out_shard], dim=1)

        out = self._pipelined_ulysses(
            q_shard,
            k_shard,
            v_shard,
            attend,
            sequential,
            layout="replicated-prefix" + ("-masked" if joint_mask is not None else ""),
            replicated=(q_rep, k_rep, v_rep),
            uses_dense_impl=joint_mask is None,
        )
        return out if out is not None else sequential()

    def _replicated_kv_attention(
        self,
        q: torch.Tensor,
        k_shard: torch.Tensor,
        v_shard: torch.Tensor,
        k_rep: torch.Tensor,
        v_rep: torch.Tensor,
        ctx_attn_metadata,
        rep_first: bool = True,
        attn_mask: torch.Tensor | None = None,
        attn_mask_meta: dict | None = None,
    ) -> torch.Tensor:
        """Attention of q against replicated + ring-sharded KV.

        Without ring parallelism the two KV parts concatenate into one local
        kernel call, replicated part first unless `rep_first=False` (the
        suffix path keeps KV in tail order for bitwise stability). Under ring
        parallelism the sharded KV rotates around the ring while the
        replicated KV contributes one extra local partial, LSE-merged with
        the ring result (exact up to float reordering).

        ``attn_mask`` is a [B, S] key mask over the concatenated KV order and
        is only supported on the non-ring path (the caller gates ring out).
        """
        if get_ring_parallel_world_size() > 1:
            assert attn_mask is None, "masked replicated KV does not support ring"
            out_ring, lse_ring = ring_attn(
                q,
                k_shard,
                v_shard,
                self.attn_impl,
                return_softmax_lse=True,
                agreement_cache=self._ring_agreement_cache(),
                agreement_key=self._ring_backend_override,
            )
            out_rep, lse_rep, *_ = self.attn_impl.forward(
                q, k_rep, v_rep, attn_metadata=None, return_softmax_lse=True
            )
            merged = _merge_attention_partials(out_ring, lse_ring, out_rep, lse_rep)
            return merged.to(q.dtype)
        kv_parts = (
            ([k_rep, k_shard], [v_rep, v_shard])
            if rep_first
            else (
                [k_shard, k_rep],
                [v_shard, v_rep],
            )
        )
        k = torch.cat(kv_parts[0], dim=1)
        v = torch.cat(kv_parts[1], dim=1)
        if attn_mask is not None:
            assert rep_first, "the joint key mask is built in [rep, shard] order"
            return self._masked_local_attention(
                q,
                k,
                v,
                attn_mask,
                attn_mask_meta=attn_mask_meta,
                attn_metadata=ctx_attn_metadata,
            )
        return self.attn_impl.forward(q, k, v, ctx_attn_metadata)

    def _supports_cuda_varlen_unpad(self) -> bool:
        """Whether this layer can serve masked CUDA FP16/BF16 attention via
        unpad -> backend dense/varlen -> scatter instead of SDPA cutlassF."""
        if not _VARLEN_FA_ENABLED:
            return False
        if self.backend == AttentionBackendEnum.FA:
            return True
        return (
            not getattr(self, "causal", False)
            and torch.version.hip is None
            and self.backend in _VARLEN_ATTN_IMPL_BACKENDS
        )

    def _attend_unpadded(
        self,
        q_unpad: torch.Tensor,
        k_unpad: torch.Tensor,
        v_unpad: torch.Tensor,
        *,
        bs: int,
        dense_seq: int | None,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        mask_meta: dict | None,
        ctx_attn_metadata: Any,
    ) -> torch.Tensor:
        """Run dense (when ``dense_seq`` is set) or ragged varlen attention."""
        if self.backend == AttentionBackendEnum.FA:
            if dense_seq is not None:
                return flash_attn_varlen_func(
                    q=q_unpad.reshape(bs, dense_seq, *q_unpad.shape[-2:]),
                    k=k_unpad.reshape(bs, dense_seq, *k_unpad.shape[-2:]),
                    v=v_unpad.reshape(bs, dense_seq, *v_unpad.shape[-2:]),
                    cu_seqlens_q=None,
                    cu_seqlens_k=None,
                    max_seqlen_q=dense_seq,
                    max_seqlen_k=dense_seq,
                    softmax_scale=self.softmax_scale,
                    causal=False,
                    ver=_fa_backend.fa_ver,
                )
            return flash_attn_varlen_func(
                q=q_unpad,
                k=k_unpad,
                v=v_unpad,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                softmax_scale=self.softmax_scale,
                causal=False,
                ver=_fa_backend.fa_ver,
            )
        if dense_seq is not None:
            return self.attn_impl.forward(
                q_unpad.reshape(bs, dense_seq, *q_unpad.shape[-2:]),
                k_unpad.reshape(bs, dense_seq, *k_unpad.shape[-2:]),
                v_unpad.reshape(bs, dense_seq, *v_unpad.shape[-2:]),
                ctx_attn_metadata,
            )
        cu_seqlens_host = (
            mask_meta.get("cu_seqlens_host") if mask_meta is not None else None
        )
        if cu_seqlens_host is None:
            cu_seqlens_host = tuple(int(item) for item in cu_seqlens.tolist())
            if mask_meta is not None:
                mask_meta["cu_seqlens_host"] = cu_seqlens_host
        return self.attn_impl.forward_varlen(
            q_unpad,
            k_unpad,
            v_unpad,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
        )

    def _masked_local_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor,
        attn_mask_meta: dict | None = None,
        attn_metadata=None,
    ) -> torch.Tensor:
        """Rank-local attention with a [B, S] key mask over full-sequence
        q/k/v (heads may already be sharded). Mirrors the single-rank masked
        path: varlen unpad with precomputed meta when the caller opted into
        dropped-query-row semantics (masked rows zero-filled on output), SDPA
        with an additive mask otherwise.
        """
        varlen_meta_eligible = (
            _VARLEN_FA_ENABLED
            and attn_mask_meta is not None
            and "indices" in attn_mask_meta
            and "cu_seqlens" in attn_mask_meta
            and "inv_indices" in attn_mask_meta
            and attn_mask.dtype in (torch.bool, torch.uint8, torch.int32, torch.int64)
            and attn_mask.device == q.device
            and q.dtype in (torch.float16, torch.bfloat16)
            and q.shape[:2] == attn_mask.shape == k.shape[:2] == v.shape[:2]
        )
        if (
            varlen_meta_eligible
            and q.device.type == "cuda"
            and self._supports_cuda_varlen_unpad()
        ):
            bs, seq = q.shape[0], q.shape[1]
            meta = attn_mask_meta
            indices = meta["indices"]
            if indices.shape[0] > 0:
                all_valid = indices.shape[0] == bs * seq
                if all_valid:
                    q_unpad, k_unpad, v_unpad = q, k, v
                else:
                    q_unpad, k_unpad, v_unpad = _pack_qkv_for_indices(q, k, v, indices)
                dense_seq = (
                    (indices.shape[0] if bs == 1 else seq)
                    if (bs == 1 or all_valid)
                    else None
                )
                out_attn = self._attend_unpadded(
                    q_unpad,
                    k_unpad,
                    v_unpad,
                    bs=bs,
                    dense_seq=dense_seq,
                    cu_seqlens=meta["cu_seqlens"],
                    max_seqlen=meta["max_seqlen"],
                    mask_meta=meta,
                    ctx_attn_metadata=attn_metadata,
                )
                if all_valid:
                    return out_attn
                out_flat = out_attn.flatten(0, 1) if dense_seq is not None else out_attn
                return fused_scatter_to_padded(out_flat, meta["inv_indices"], bs, seq)
        elif (
            varlen_meta_eligible
            and self.backend == AttentionBackendEnum.FA
            and _is_npu_tensor(q)
            and not self.causal
        ):
            out = self._forward_npu_masked_fa(q, k, v, attn_mask_meta, attn_metadata)
            if out is not None:
                return out

        q_ = q.transpose(1, 2)
        k_ = k.transpose(1, 2)
        v_ = v.transpose(1, 2)
        k_, v_ = _repeat_kv_for_sdpa_bhsd(q_, k_, v_)
        mask = prepare_sdpa_mask(attn_mask, dtype=q_.dtype, device=q_.device)
        sdpa_context = (
            sdpa_kernel(_PYTORCH_DEFAULT_CUDA_SDP_BACKENDS, set_priority=True)
            if self.allow_cudnn_sdp and q_.device.type == "cuda"
            else nullcontext()
        )
        with sdpa_context:
            return torch.nn.functional.scaled_dot_product_attention(
                q_,
                k_,
                v_,
                attn_mask=mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self.softmax_scale,
            ).transpose(1, 2)

    def forward_ulysses_kv_prefix(
        self,
        q: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
        project_k: Callable[[], torch.Tensor],
        project_v: Callable[[], torch.Tensor],
        ctx_attn_metadata,
    ) -> torch.Tensor:
        """Overlap target projections and Ulysses exchanges for one cached sample."""
        group = get_sp_group().ulysses_group
        size = get_ulysses_parallel_world_size()
        _, seq, heads, dim = q.shape
        local_heads = heads // size
        pending = []

        def exchange(x, offset=0):
            send = x.view(seq, size, local_heads, dim).transpose(0, 1).contiguous()
            # For batch one, source rank order is already global sequence order.
            # Receive the target rows directly after the replicated prefix.
            out = x.new_empty((1, offset + size * seq, local_heads, dim))
            work = torch.distributed.all_to_all_single(
                out[:, offset:].view_as(send), send, group=group, async_op=True
            )
            # Keep each packed input live until the consumer stream has joined.
            pending.append((work, send))
            return out

        prefix = k_prefix.shape[1]
        q = exchange(q)
        k = exchange(project_k(), prefix)
        v = exchange(project_v(), prefix)

        # Only write the disjoint prefix rows while the exchanges are in flight.
        start = get_ulysses_parallel_rank() * local_heads
        k[:, :prefix].copy_(k_prefix.narrow(2, start, local_heads))
        v[:, :prefix].copy_(v_prefix.narrow(2, start, local_heads))
        for work, _ in pending:
            work.wait()
        out = self.attn_impl.forward(q, k, v, ctx_attn_metadata)
        return _usp_output_all_to_all(out, head_dim=2)

    def forward_with_replicated_kv_prefix(
        self,
        q: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
        k_suffix: torch.Tensor,
        v_suffix: torch.Tensor,
    ) -> torch.Tensor:
        """attention with replicated K/V prefix supplied separately"""
        forward_context: ForwardContext = get_forward_context()
        ctx_attn_metadata = forward_context.attn_metadata

        if self.skip_sequence_parallel or get_sequence_parallel_world_size() == 1:
            k = torch.cat([k_prefix, k_suffix], dim=1)
            v = torch.cat([v_prefix, v_suffix], dim=1)
            return self.attn_impl.forward(q, k, v, ctx_attn_metadata)

        if self.sp_attention_mode == "kv_gather" and not _is_2d_ulysses_kv_gather():
            k_suffix = sequence_model_parallel_all_gather(k_suffix, dim=1)
            v_suffix = sequence_model_parallel_all_gather(v_suffix, dim=1)
            k = torch.cat([k_prefix, k_suffix], dim=1)
            v = torch.cat([v_prefix, v_suffix], dim=1)
            return self.attn_impl.forward(q, k, v, ctx_attn_metadata)

        if (
            self.sp_attention_mode != "kv_gather"
            and get_ulysses_parallel_world_size() == 1
            and get_ring_parallel_world_size() == 1
        ):
            k = torch.cat([k_prefix, k_suffix], dim=1)
            v = torch.cat([v_prefix, v_suffix], dim=1)
            return self(q, k, v)

        u_ws, u_rank = get_ulysses_ctx()
        pad_heads = 0
        if (
            u_ws > 1
            and q.shape[2] % u_ws != 0
            and q.shape[2] == k_prefix.shape[2] == k_suffix.shape[2]
        ):
            pad_heads = -q.shape[2] % u_ws
            q, k_prefix, v_prefix, k_suffix, v_suffix = _pad_heads_for_ulysses(
                (q, k_prefix, v_prefix, k_suffix, v_suffix), pad_heads
            )

        if self.sp_attention_mode == "kv_gather":
            q_u, k_u, v_u = _usp_input_all_to_all_qkv(q, k_suffix, v_suffix)
            k_full_suffix = kv_gather_parallel_all_gather(k_u, dim=1)
            v_full_suffix = kv_gather_parallel_all_gather(v_u, dim=1)
            k_rep_local, v_rep_local = _slice_replicated_kv_for_ulysses(
                k_prefix, v_prefix, q.shape[2], u_ws, u_rank, kv_h_local=k_u.shape[2]
            )
            k_cat = torch.cat([k_rep_local, k_full_suffix], dim=1)
            v_cat = torch.cat([v_rep_local, v_full_suffix], dim=1)
            out_u = self.attn_impl.forward(q_u, k_cat, v_cat, ctx_attn_metadata)
            out = _usp_output_all_to_all(out_u, head_dim=2)
        else:
            out = self._forward_with_replicated_kv_prefix_split(
                q, k_prefix, v_prefix, k_suffix, v_suffix, ctx_attn_metadata
            )
        if pad_heads:
            out = out[:, :, :-pad_heads, :].contiguous()
        return out

    def _forward_with_replicated_kv_prefix(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx_attn_metadata,
        num_rep: int,
    ) -> torch.Tensor:
        """Ulysses cross-attention where only K/V have a replicated prefix.

        Q is sequence-sharded across SP ranks with no replicated portion. K/V
        carry a fully-replicated prefix (``[:num_rep]``, same on every rank,
        e.g. cached text K/V) followed by a sequence-sharded suffix (e.g.
        image tokens) that aligns with Q's sharding.

        Strategy:
        1. All-to-all Q and the sharded K/V suffix (seq → head shard).
        2. Locally slice the replicated K/V prefix to the same head shard.
        3. Concatenate prefix + suffix on the sequence dim and attend.
        4. All-to-all the output back (head shard → seq shard).
        """
        k_rep, k_shard = k[:, :num_rep], k[:, num_rep:]
        v_rep, v_shard = v[:, :num_rep], v[:, num_rep:]

        return self._forward_with_replicated_kv_prefix_split(
            q, k_rep, v_rep, k_shard, v_shard, ctx_attn_metadata
        )

    def _forward_with_replicated_kv_prefix_split(
        self,
        q: torch.Tensor,
        k_rep: torch.Tensor,
        v_rep: torch.Tensor,
        k_shard: torch.Tensor,
        v_shard: torch.Tensor,
        ctx_attn_metadata,
    ) -> torch.Tensor:
        """split form avoids materializing full K/V before Ulysses all-to-all"""
        u_rank = get_ulysses_parallel_rank()

        def attend(q_group, k_group, v_group):
            return self.attn_impl.forward(q_group, k_group, v_group, ctx_attn_metadata)

        def sequential():
            u_ws = get_ulysses_parallel_world_size()
            if (
                q.device.type == "cuda"
                and u_ws > 1
                and not torch.compiler.is_compiling()
            ):
                k_sh_exp, v_sh_exp = _expand_kv_heads_for_ulysses(
                    k_shard, v_shard, q.shape[2], u_ws, head_dim=2
                )
                q_gathered, k_gathered, v_gathered = async_a2a_communicate(
                    [q, k_sh_exp, v_sh_exp],
                    u_ws,
                    get_sp_group().ulysses_group,
                    self._get_usp_a2a_stream(),
                    local_seq_2_local_head=True,
                )
                q_gathered = q_gathered.contiguous()
                k_gathered = k_gathered.contiguous()
                v_gathered = v_gathered.contiguous()
            else:
                k_sh_exp, v_sh_exp = _expand_kv_heads_for_ulysses(
                    k_shard, v_shard, q.shape[2], u_ws, head_dim=2
                )
                q_gathered = _usp_input_all_to_all(q, head_dim=2)
                k_gathered = _usp_input_all_to_all(k_sh_exp, head_dim=2)
                v_gathered = _usp_input_all_to_all(v_sh_exp, head_dim=2)

            k_local, v_local = _slice_replicated_kv_for_ulysses(
                k_rep, v_rep, q.shape[2], u_ws, u_rank, kv_h_local=k_gathered.shape[2]
            )

            out = self._replicated_kv_attention(
                q_gathered,
                k_gathered,
                v_gathered,
                k_local,
                v_local,
                ctx_attn_metadata,
            )
            return _usp_output_all_to_all(out, head_dim=2)

        out = self._pipelined_ulysses(
            q,
            k_shard,
            v_shard,
            attend,
            sequential,
            layout="replicated-kv-prefix",
            replicated=(None, k_rep, v_rep),
            uses_dense_impl=True,
        )
        return out if out is not None else sequential()

    def _forward_with_replicated_suffix(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx_attn_metadata,
        num_rep: int,
    ) -> torch.Tensor:
        """Ulysses attention where the last num_rep tokens are replicated
        across SP ranks and should not be duplicated by the all-to-all.

        The suffix stays at the sequence tail so every query scans K/V in the
        same order as a single rank (bitwise-stable across SP degrees);
        rotating it to the front reorders the reduction, and few-step models
        amplify that into visible drift.
        """
        if num_rep <= 0:
            raise ValueError("num_rep must be positive for replicated suffix.")
        u_rank = get_ulysses_parallel_rank()

        q_shard, q_rep = q[:, :-num_rep], q[:, -num_rep:]
        k_shard, k_rep = k[:, :-num_rep], k[:, -num_rep:]
        v_shard, v_rep = v[:, :-num_rep], v[:, -num_rep:]

        def attend(q_group, k_group, v_group):
            return self.attn_impl.forward(q_group, k_group, v_group, ctx_attn_metadata)

        def sequential():
            q_gathered, k_gathered, v_gathered = _usp_input_all_to_all_qkv(
                q_shard, k_shard, v_shard
            )

            h_local = q_gathered.shape[2]
            h_start = u_rank * h_local
            q_local = q_rep[:, :, h_start : h_start + h_local, :].contiguous()
            k_local, v_local = _slice_replicated_kv_for_ulysses(
                k_rep,
                v_rep,
                q.shape[2],
                get_ulysses_parallel_world_size(),
                u_rank,
                kv_h_local=k_gathered.shape[2],
            )

            out = self._replicated_kv_attention(
                torch.cat([q_gathered, q_local], dim=1),
                k_gathered,
                v_gathered,
                k_local,
                v_local,
                ctx_attn_metadata,
                rep_first=False,
            )

            out_shard = _usp_output_all_to_all(out[:, :-num_rep], head_dim=2)
            out_rep = out[:, -num_rep:]

            sp_size = get_ulysses_parallel_world_size()
            if sp_size > 1:
                gathered = [torch.empty_like(out_rep) for _ in range(sp_size)]
                torch.distributed.all_gather(
                    gathered,
                    out_rep.contiguous(),
                    group=get_sp_group().ulysses_group,
                )
                out_rep = torch.cat(gathered, dim=2)

            return torch.cat([out_shard, out_rep], dim=1)

        out = self._pipelined_ulysses(
            q_shard,
            k_shard,
            v_shard,
            attend,
            sequential,
            layout="replicated-suffix",
            replicated=(q_rep, k_rep, v_rep),
            replicated_first=False,
            uses_dense_impl=True,
        )
        return out if out is not None else sequential()


def _new_attention_output(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return q.new_empty((*q.shape[:-1], v.shape[-1]))


def _safe_sequence_parallel_world_size() -> int:
    try:
        return get_sequence_parallel_world_size()
    except AssertionError:
        return 1


def _captures_cudnn_attention(
    layer,
    q,
    k,
    v,
    attn_mask=None,
    num_replicated_prefix=0,
    *other_args,
    num_replicated_suffix=0,
    skip_sequence_parallel_override=False,
    **options,
):
    # FLUX.2 passes its text prefix and Z-Image its caption suffix even on
    # one rank. Neither replication nor the SP override affects local SDPA.
    if (
        attn_mask is not None
        or other_args
        or any(value is not None for value in options.values())
        or q.dtype != torch.bfloat16
        or get_request_skip_softmax_params() is not None
    ):
        return False
    context = get_forward_context()
    if context.quality != "lossless" or context.attn_metadata is not None:
        return False
    if layer.backend == AttentionBackendEnum.TORCH_CUDNN_SDPA:
        return True
    # Dynamic cuDNN can choose FA4 for sub-tile shapes during graph warmup,
    # and must only capture when cuDNN SDPA is actually the active route.
    return (
        layer.backend == AttentionBackendEnum.DYNAMIC_CUDNN_SDPA
        and layer.attn_impl._use_cudnn_sdpa(q, k, v)
        and not (
            hasattr(layer.attn_impl, "_use_flashinfer_cute_dsl")
            and layer.attn_impl._use_flashinfer_cute_dsl(q, k, v)
        )
    )


def _has_extra_attention_inputs(args: tuple, kwargs: dict) -> bool:
    if any(arg is not None for arg in args[3:]):
        return True
    return any(
        kwargs.get(key) is not None
        for key in (
            "attn_mask",
            "attn_mask_meta",
            "seq_lens",
            "replicated_q",
            "replicated_k",
            "replicated_v",
            "q_prefix",
            "k_prefix",
            "v_prefix",
        )
    ) or any(
        bool(kwargs.get(key))
        for key in (
            "num_replicated_prefix",
            "num_replicated_suffix",
            "num_replicated_kv_prefix",
            "qkv_pre_all_to_all",
        )
    )


def _can_capture_dense_attention(attn_layer, args: tuple, kwargs: dict) -> bool:
    """Whether an attention call can execute directly inside the captured graph."""
    # Opt-in for model paths with fixed-shape dense attention. SP,
    # varlen and other backends retain the normal eager break points.
    mode = getattr(attn_layer, "capture_dense_attention", False)
    if (
        mode == "local"
        and kwargs.get("seq_lens") is None
        and kwargs.get("attn_mask_meta") is None
    ):
        # "local": a LocalAttention call with fixed shapes has no
        # collectives, so it stays inside the captured segment on any
        # backend and sequence-parallel size.
        return True
    if (
        mode
        and _safe_sequence_parallel_world_size() == 1
        and kwargs.get("seq_lens") is None
        and kwargs.get("attn_mask_meta") is None
        and attn_layer.backend
        in (
            AttentionBackendEnum.TORCH_SDPA,
            AttentionBackendEnum.TORCH_CUDNN_SDPA,
            AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        )
        and (mode is True or _captures_cudnn_attention(attn_layer, *args, **kwargs))
    ):
        return True

    # On Hopper SM90 CUDA, dense FlashAttention v3 executes a single
    # deterministic kernel with no host syncs or dynamic allocations, so
    # explicit capture_dense_attention=True opt-ins (e.g. LTX-2, Sana) can
    # stay inside the captured CUDA graph segment instead of breaking on
    # every attention layer.
    if (
        mode is True
        and current_platform.is_cuda()
        and current_arch().is_sm(9, 0)
        and _safe_sequence_parallel_world_size() == 1
        and attn_layer.backend == AttentionBackendEnum.FA
        and not isinstance(attn_layer, UlyssesAttention_VSA)
    ):
        from sglang.multimodal_gen.runtime.layers.attention.backends import (
            flash_attn as _fa_mod,
        )

        attn_impl = attn_layer.attn_impl
        return (
            isinstance(attn_impl, _fa_mod.FlashAttentionImpl)
            and _fa_mod.fa_ver == 3
            and not attn_impl._request_skip_softmax_threshold()[0]
            and not _has_extra_attention_inputs(args, kwargs)
        )

    # On Ascend NPU, torch_npu's SDPA spawns an internal sub-stream that does
    # not join back to the capture stream (CANN error 107025), so TORCH_SDPA
    # keeps the eager graph break while native AscendFAImpl captures in-graph.
    if (
        current_platform.is_npu()
        and attn_layer.backend == AttentionBackendEnum.FA
        and not isinstance(attn_layer, UlyssesAttention_VSA)
    ):
        supports_capture = getattr(
            getattr(attn_layer, "attn_impl", None), "supports_graph_capture", None
        )
        if not (callable(supports_capture) and supports_capture()):
            return False

        effective_skip_sp = bool(
            getattr(attn_layer, "skip_sequence_parallel", False)
            or kwargs.get("skip_sequence_parallel_override", False)
        )
        if (
            _safe_sequence_parallel_world_size() == 1 or effective_skip_sp
        ) and not _has_extra_attention_inputs(args, kwargs):
            return True
    return False


def _make_breakable_attention_forward(forward_method):
    """Wrap a DiT attention module's ``forward`` so it becomes a breakable
    CUDA graph (BCG) break point.

    At every BCG replay the whole attention forward runs eagerly between
    captured graph segments -- the sequence-parallel all-to-all collectives,
    varlen packing, and dynamic/sparse attention kernels that live here
    cannot (or should not) be captured into a static CUDA graph. The outputs
    are allocated by the module's ``_new_bcg_output`` before the break, and
    the break writes them. When BCG is disabled this is a transparent
    pass-through to the original method.
    """

    bcg_forward = eager_on_graph(
        forward_method,
        output_factory=lambda self, *args, **kwargs: self._new_bcg_output(
            *args, **kwargs
        ),
    )

    @functools.wraps(forward_method)
    def forward(self, *args, **kwargs):
        if is_in_breakable_cuda_graph():
            if not _can_capture_dense_attention(self, args, kwargs):
                return bcg_forward(self, *args, **kwargs)
        return forward_method(self, *args, **kwargs)

    return forward


# Install the break points on every DiT attention entry point. All diffusion
# models route attention through one of these modules (e.g. FLUX -> USPAttention),
# so wrapping here gives universal, model-agnostic BCG break points without
# touching individual model files.
for _attn_cls in (
    UlyssesAttention,
    UlyssesAttention_VSA,
    LocalAttention,
    USPAttention,
):
    _attn_cls.forward = _make_breakable_attention_forward(_attn_cls.forward)
del _attn_cls


def _maybe_install_backend_autotune(
    layer, backend, required_attention_backend: AttentionBackendEnum | None
) -> None:
    """Opt-in: let the layer pick its backend by measurement on its first big call."""
    try:
        server_args = server_args_module.get_global_server_args()
        if not server_args.enable_attention_backend_autotune:
            return
    except Exception:  # no ServerArgs yet (unit tests, tooling)
        return
    component_context = get_component_attn_backend_context()
    if (
        required_attention_backend is not None
        or get_global_forced_attn_backend() is not None
        or (
            component_context is not None
            and component_context.require_backend_selection
        )
        or server_args.is_arg_explicitly_set("attention_backend")
    ):
        return
    layer.backend = backend
    layer._default_attn_backend = backend
    install_attention_backend_autotune(layer)
