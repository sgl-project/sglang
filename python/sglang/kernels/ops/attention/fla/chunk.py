# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

from typing import Optional

import torch
from einops import rearrange

from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.index import (
    prepare_chunk_indices,
)
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.fla.utils import (
    SUPPRESS_LEVEL,
    autocast_custom_fwd,
    has_packed_slots,
    input_guard,
    is_intel,
)

if is_intel:
    from sglang.srt.hardware_backend.xpu.kernels.fla.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_h,
    )
    from sglang.srt.hardware_backend.xpu.kernels.fla.chunk_fwd import (
        chunk_gated_delta_rule_fwd_intra,
    )

CHUNK_SIZE = 64


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_indices: torch.LongTensor | None = None,
    inplace_update: bool = True,
    chunk_offsets: torch.LongTensor | None = None,
    o_chunk_indices: torch.LongTensor | None = None,
    out: Optional[torch.Tensor] = None,
    output_indices: Optional[torch.Tensor] = None,
    track_state: Optional[torch.Tensor] = None,
    track_chunk_idx: Optional[torch.Tensor] = None,
    release_intermediates: bool = False,
    initial_state_scale: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    track_state_indices: Optional[torch.Tensor] = None,
):
    g = chunk_local_cumsum(
        g, chunk_size=CHUNK_SIZE, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )

    # fused kkt + solve_tril + recompute_w_u
    w, u, A = chunk_gated_delta_rule_fwd_intra(
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    if release_intermediates:
        del A
        A = None

    int8_args = (
        {
            "initial_state_scale": initial_state_scale,
            "has_initial_state": has_initial_state,
            "track_state_indices": track_state_indices,
        }
        if initial_state_scale is not None
        else {}
    )
    h, v_new = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        inplace_update=inplace_update,
        chunk_offsets=chunk_offsets,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
        **({"inplace_v_new": True} if (release_intermediates and not is_intel) else {}),
        **int8_args,
    )
    if release_intermediates:
        del w, u
        w = None
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=o_chunk_indices,
        out=out,
        output_indices=output_indices,
    )
    if release_intermediates:
        del v_new
        v_new = None
    if SUPPRESS_LEVEL < 3:
        return g, o, A, None, h, None
    elif SUPPRESS_LEVEL >= 3:
        return g, o, A, w, h, v_new


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):
    @staticmethod
    # The kernels step initial_state's slots by its stride(0), so a strided
    # pool is read and updated in place; chunk_gated_delta_rule packs each slot.
    @input_guard(keep_strides=("initial_state", "initial_state_scale"))
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        initial_state_indices: torch.Tensor,
        cu_seqlens: Optional[torch.LongTensor] = None,
        use_qk_l2norm_in_kernel: bool = False,
        inplace_update: bool = True,
        chunk_indices: Optional[torch.LongTensor] = None,
        chunk_offsets: Optional[torch.LongTensor] = None,
        out: Optional[torch.Tensor] = None,
        output_indices: Optional[torch.Tensor] = None,
        track_state: Optional[torch.Tensor] = None,
        track_chunk_idx: Optional[torch.Tensor] = None,
        initial_state_scale: Optional[torch.Tensor] = None,
        has_initial_state: Optional[torch.Tensor] = None,
        track_state_indices: Optional[torch.Tensor] = None,
    ):
        q_orig = q
        k_orig = k

        if use_qk_l2norm_in_kernel:
            q = l2norm_fwd(q)
            k = l2norm_fwd(k)

        # Caller-built tables (CUDA-graph capture) also serve chunk_fwd_o; without
        # them chunk_fwd_o derives its own for its token-count dependent chunk size.
        o_chunk_indices = chunk_indices
        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
        g, o, A, w, h, v_new = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            inplace_update=inplace_update,
            chunk_offsets=chunk_offsets,
            o_chunk_indices=o_chunk_indices,
            out=out,
            output_indices=output_indices,
            track_state=track_state,
            track_chunk_idx=track_chunk_idx,
            release_intermediates=True,
            initial_state_scale=initial_state_scale,
            has_initial_state=has_initial_state,
            track_state_indices=track_state_indices,
        )
        return o.to(q.dtype), h


@torch.compiler.disable
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    initial_state_indices: torch.Tensor = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    head_first: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    inplace_update: bool = True,
    chunk_indices: Optional[torch.LongTensor] = None,
    chunk_offsets: Optional[torch.LongTensor] = None,
    out: Optional[torch.Tensor] = None,
    output_indices: Optional[torch.Tensor] = None,
    track_state: Optional[torch.Tensor] = None,
    track_chunk_idx: Optional[torch.Tensor] = None,
    initial_state_scale: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    track_state_indices: Optional[torch.Tensor] = None,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]` if `head_first=False` else `[B, H, T, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]` if `head_first=False` else `[B, H, T, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]` if `head_first=False` else `[B, H, T, V]`.
        g (torch.Tensor):
            (forget) gating tensor (in log space!) of shape `[B, T, H]` if `head_first=False` else `[B, H, T]`.
        beta (torch.Tensor):
            betas of shape `[B, T, H]` if `head_first=False` else `[B, H, T]`.
        scale (Optional[int]):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, V, K]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, V, K]`. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        head_first (Optional[bool]):
            Whether the inputs are in the head-first format, which is not supported for variable-length inputs.
            Default: `False`.
        inplace_update (Optional[bool]):
            Whether to write final states back to `initial_state`. Default: `True`.
        initial_state_scale (Optional[torch.Tensor]):
            FP32 scales `[slots, H, V]` for an INT8 state pool. The kernel
            dequantizes into FP32 and quantizes the final accumulator directly.
        has_initial_state (Optional[torch.Tensor]):
            Per-sequence boolean mask. False starts from zero without reading a slot.
        track_chunk_idx, track_state_indices (Optional[torch.Tensor]):
            Per-sequence chunk-start index and INT8 destination slot. Use -1
            for an inactive destination. Tracking slots must be unique and
            disjoint from the batch's active slots.
        out, output_indices (Optional[torch.Tensor]):
            Inference-only contiguous output buffer and one destination per input token.
            The caller supplies unique, in-range destinations and initializes unmapped
            positions. Mapped output is only supported for flattened variable lengths.
        track_state (Optional[torch.Tensor]):
            fp32 buffer of shape `[N, H, V, K]` that receives, for each sequence, the state at the
            chunk boundary given by `track_chunk_idx` (a prefix-cache checkpoint). Default: `None`.
        track_chunk_idx (Optional[torch.Tensor]):
            Per-sequence chunk index of that boundary; passed together with `track_state`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]` if `head_first=False` else `[B, H, T, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, V, K]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, K, V = 4, 2048, 4, 512, 512
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda'))
        >>> h0 = torch.randn(B, H, K, V, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta, g = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, ht_var = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    assert q.dtype == k.dtype == v.dtype
    if (out is None) != (output_indices is None):
        raise ValueError("out and output_indices must be supplied together")
    if out is not None:
        assert output_indices is not None
        if (
            cu_seqlens is None
            or q.shape[0] != 1
            or out.ndim != 4
            or out.shape[0] != 1
            or out.shape[2:] != v.shape[2:]
            or out.dtype != v.dtype
            or out.device != v.device
            or not out.is_contiguous()
            or output_indices.shape != (q.shape[1],)
            or output_indices.dtype not in (torch.int32, torch.int64)
            or output_indices.device != out.device
            or not output_indices.is_contiguous()
            or any(tensor.requires_grad for tensor in (q, k, v, g, beta, out))
            or (initial_state is not None and initial_state.requires_grad)
        ):
            raise ValueError(
                "mapped output requires contiguous inference-only varlen output and device indices"
            )
    assert q.dtype != torch.float32, (
        "ChunkGatedDeltaRuleFunction does not support float32. Please use bfloat16."
    )
    assert len(beta.shape) == 3, (
        "beta must be of shape [B, T, H] if head_first=False, or [B, H, T] otherwise."
    )

    if head_first:
        raise DeprecationWarning(
            "head_first is deprecated and will be removed in a future version. "
            "Please use head_first=False for now instead."
        )
        q, k, v, beta, g = map(
            lambda x: rearrange(x, "b h t ... -> b t h ..."), (q, k, v, beta, g)
        )
    # if not head_first and q.shape[1] < q.shape[2]:
    #     warnings.warn(
    #         f"Input tensor shape suggests potential format mismatch: seq_len ({q.shape[1]}) < num_heads ({q.shape[2]}). "
    #         "This may indicate the inputs were passed in head-first format [B, H, T, ...] "
    #         "when head_first=False was specified. "
    #         "Please verify your input tensor format matches the expected shape [B, T, H, ...]."
    #     )
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing."
            )
        if (
            initial_state_indices is not None
            and initial_state_indices.shape[0] != len(cu_seqlens) - 1
        ):
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state_indices.shape[0]}."
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    initial_state_int8 = initial_state is not None and initial_state.dtype == torch.int8
    if initial_state_int8 != (initial_state_scale is not None):
        raise ValueError("INT8 initial state and FP32 scales must be supplied together")
    if initial_state_int8:
        if not initial_state.is_cuda or torch.version.hip is not None:
            raise ValueError("fused INT8 GDN prefill requires NVIDIA CUDA")
        if initial_state.device != q.device:
            raise ValueError("INT8 state and query must be on the same CUDA device")
        if not has_packed_slots(initial_state):
            raise ValueError(
                "each INT8 state slot must have a contiguous [H, V, K] layout"
            )
        state_rows = len(cu_seqlens) - 1 if cu_seqlens is not None else q.shape[0]
        if initial_state_indices is None:
            raise ValueError("INT8 prefill requires one state slot index per sequence")
        for name, tensor, dtypes in (
            (
                "initial_state_indices",
                initial_state_indices,
                (torch.int32, torch.int64),
            ),
            ("has_initial_state", has_initial_state, (torch.bool,)),
            ("track_chunk_idx", track_chunk_idx, (torch.int32, torch.int64)),
            ("track_state_indices", track_state_indices, (torch.int32, torch.int64)),
        ):
            if tensor is not None and (
                tensor.shape != (state_rows,)
                or tensor.device != q.device
                or tensor.dtype not in dtypes
            ):
                raise ValueError(
                    f"{name} must have one value per sequence on the query device"
                )
    elif any(t is not None for t in (has_initial_state, track_state_indices)):
        raise ValueError(
            "prefill state masks and INT8 tracking require an INT8 checkpoint"
        )
    elif initial_state is not None and not has_packed_slots(initial_state):
        initial_state = initial_state.contiguous()
    o, h = ChunkGatedDeltaRuleFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        initial_state_indices,
        cu_seqlens,
        use_qk_l2norm_in_kernel,
        inplace_update,
        chunk_indices,
        chunk_offsets,
        out,
        output_indices,
        track_state,
        track_chunk_idx,
        initial_state_scale,
        has_initial_state,
        track_state_indices,
    )
    if head_first:
        o = rearrange(o, "b t h ... -> b h t ...")
    return o, None, h
