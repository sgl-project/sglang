"""Fused push all-reduce (``csrc/distributed/fused_all_reduce/push/``, one file per epilogue).

Thin ops over the push kernels, named in compute order (prologue, ``all_reduce``, epilogue; the plain load and plain
store are left out). Each takes the communicator and its launch configuration explicitly (``cluster_size``, and
``two_shot`` where both algorithms exist); choosing them is the caller's job. One row per cluster of
``cluster_size`` CTAs, one 16-byte vector per thread, so ``hidden_size / 8 / cluster_size`` must be whole warps, at
most 1024 threads.

- MiniMax M3: :func:`all_reduce_residual_norm`, :func:`moe_finalize_all_reduce_residual_norm` (1-shot or 2-shot)
- GLM-5: the MiniMax M3 ops with ``mxfp8_quant``, and :func:`all_reduce_residual_norm_prepushed`
- Qwen4 decode: :func:`moe_finalize_shared_gate_all_reduce`
- DeepSeek V4: :func:`all_reduce_mhc_post_combine_norm`, :func:`moe_finalize_all_reduce_mhc_post`,
  :func:`moe_finalize_all_reduce_mhc_post_combine_norm`, :func:`moe_finalize_all_reduce_mhc_post_combine_norm_quant`
- Kimi K3: :func:`all_reduce_norm_prefix`, :func:`moe_finalize_all_reduce_norm`
- Beam 1.0: :func:`all_reduce_sandwich_norm`, :func:`topk_sum_all_reduce_sandwich_norm` (multicast when the plane has
  a multicast VA)

The reduce is an fp32 sum of the ranks' bf16 partials in rank order, rounded to bf16; every epilogue starts from that
bf16 row. An empty batch returns empty outputs without a launch where the op allows it (every rank of an idle batch
skips the call together); the gated, quantized and Kimi K3 ops need rows.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
    parallel_compile,
)
from sglang.kernels.ops.quantization.mxfp8_quantize_swizzled import empty_mxfp8_swizzled

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.kernels.ops.communication.all_reduce import Communicator


@cache_once
def _module(
    pattern: str, fn: str, world_size: int, hidden_size: int, cluster_size: int, *args
) -> Module:
    """``fn<world_size, hidden_size, cluster_size, pdl, *args>`` of ``fused_all_reduce/push/<pattern>.cuh`` exported
    as ``run``."""
    if not current_arch().is_sm_at_least(9):
        raise RuntimeError(
            "fused all-reduce cluster kernels require CUDA SM90 or newer"
        )
    cpp_args = make_cpp_args(
        world_size, hidden_size, cluster_size, is_arch_support_pdl(), *args
    )
    return load_jit(
        f"fused_all_reduce_push_{fn}",
        *cpp_args,
        cuda_files=[f"distributed/fused_all_reduce/push/{pattern}.cuh"],
        cuda_wrappers=[("run", f"host::distributed::push::{fn}<{cpp_args}>")],
    )


@cache_once
def _dispatch_ar_norm_fp8_modules(
    world_size: int,
    hidden_size: int,
    cluster_size: int,
):
    """Compile both 1-shot and (for W > 2) 2-shot variants together so crossing the
    token threshold inside CUDA graph capture never triggers lazy JIT compilation."""
    variants = [False, True] if world_size > 2 else [False]
    mods = parallel_compile(
        functools.partial(
            _module,
            "residual_rms_norm_fp8_group_quant",
            "all_reduce_residual_norm_fp8_group_quant_ue8m0",
            world_size,
            hidden_size,
            cluster_size,
            two_shot,
        )
        for two_shot in variants
    )
    return mods[0], mods[-1]


def all_reduce_residual_norm_fp8_group_quant_ue8m0(
    comm: Communicator,
    partial: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    cluster_size: int,
    two_shot: bool,
    residual_out: Optional[torch.Tensor] = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Blackwell fused ``allreduce(partial) + residual -> RMSNorm -> 1x128 UE8M0 FP8 group quant``
    emitting DeepGEMM's native TMA-aligned column-major packed ``int32`` scales.

    :returns: ``((output_q, output_s), residual_out)``; ``residual_out`` defaults to ``residual``
        (updated in place).
    """
    from sglang.kernels.ops.quantization.fp8_kernel import (
        create_per_token_group_quant_fp8_output_scale,
    )

    num_tokens, hidden_size = partial.shape
    if hidden_size < 256 or hidden_size % 256 != 0:
        raise ValueError(
            f"hidden_size must be a positive multiple of 256, got {hidden_size}"
        )
    if two_shot and comm.world_size <= 2:
        raise ValueError("2-shot push requires world_size > 2")
    output_q = torch.empty(
        (num_tokens, hidden_size), dtype=torch.float8_e4m3fn, device=partial.device
    )
    output_s = create_per_token_group_quant_fp8_output_scale(
        x_shape=(num_tokens, hidden_size),
        device=partial.device,
        group_size=128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    residual_out = residual if residual_out is None else residual_out
    if num_tokens == 0:
        return (output_q, output_s), residual_out
    mod_1s, mod_2s = _dispatch_ar_norm_fp8_modules(
        comm.world_size,
        hidden_size,
        cluster_size,
    )
    mod = mod_2s if two_shot else mod_1s
    mod.run(
        comm,
        output_q,
        output_s,
        partial,
        residual,
        residual_out,
        norm_weight,
        float(eps),
    )
    return (output_q, output_s), residual_out


# MiniMax M3, GLM-5


def mxfp8_g32_outputs(
    num_tokens: int, hidden_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    return empty_mxfp8_swizzled(num_tokens, hidden_size, device)


def all_reduce_residual_norm(
    comm: Communicator,
    partial: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    cluster_size: int,
    two_shot: bool,
    residual_out: Optional[torch.Tensor] = None,
    mxfp8_quant: bool = False,
) -> tuple:
    """``residual_out = bf16(allreduce(partial) + residual)``, ``out = rmsnorm(residual_out)``.

    :returns: ``(out, residual_out)``; ``residual_out`` defaults to ``residual`` (updated in place). With
              ``mxfp8_quant``, ``(out, residual_out, (quantized, scales))`` (:func:`mxfp8_g32_outputs`).
    """
    num_tokens, hidden_size = partial.shape
    out = torch.empty_like(partial)
    residual_out = residual if residual_out is None else residual_out
    quant = (
        mxfp8_g32_outputs(num_tokens, hidden_size, out.device) if mxfp8_quant else None
    )
    result = (out, residual_out) + ((quant,) if quant is not None else ())
    if num_tokens == 0:
        return result
    extra = (True,) if mxfp8_quant else ()
    _module(
        "residual_rms_norm",
        "all_reduce_residual_norm",
        comm.world_size,
        hidden_size,
        cluster_size,
        two_shot,
        *extra,
    ).run(
        comm,
        out,
        partial,
        residual,
        residual_out,
        norm_weight,
        float(eps),
        *(quant or (None, None)),
    )
    return result


def all_reduce_residual_norm_prepushed(
    comm: Communicator,
    pushed: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    cluster_size: int,
    two_shot: bool = False,
    residual_out: Optional[torch.Tensor] = None,
    mxfp8_quant: bool = False,
) -> tuple:
    """1-shot or 2-shot :func:`all_reduce_residual_norm` of a producer-pushed partial
    already in ``comm``'s plane; ``pushed`` is only used for its ``[T, hidden]`` shape."""
    num_tokens, hidden_size = pushed.shape
    out = torch.empty_like(pushed)
    residual_out = residual if residual_out is None else residual_out
    quant = (
        mxfp8_g32_outputs(num_tokens, hidden_size, out.device) if mxfp8_quant else None
    )
    result = (out, residual_out) + ((quant,) if quant is not None else ())
    if num_tokens == 0:
        return result
    extra = (mxfp8_quant, True) if two_shot else ((True,) if mxfp8_quant else ())
    _module(
        "residual_rms_norm",
        "all_reduce_residual_norm_prepushed",
        comm.world_size,
        hidden_size,
        cluster_size,
        *extra,
    ).run(
        comm,
        out,
        residual,
        residual_out,
        norm_weight,
        float(eps),
        *(quant or (None, None)),
    )
    return result


def moe_finalize_all_reduce_residual_norm(
    comm: Communicator,
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: Optional[torch.Tensor],
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    cluster_size: int,
    two_shot: bool,
    residual_out: Optional[torch.Tensor] = None,
    mxfp8_quant: bool = False,
    prefetch_metadata: bool = False,
) -> tuple:
    """The deferred MoE finalize, plus ``shared_output`` when given, as this rank's partial, then the residual +
    RMSNorm epilogue of :func:`all_reduce_residual_norm`; top-k from ``expert_weights [T, K]``. Same returns.
    """
    num_tokens, hidden_size = residual.shape
    out = torch.empty_like(residual)
    residual_out = residual if residual_out is None else residual_out
    quant = (
        mxfp8_g32_outputs(num_tokens, hidden_size, out.device) if mxfp8_quant else None
    )
    result = (out, residual_out) + ((quant,) if quant is not None else ())
    if expert_weights.shape[0] == 0:
        return result
    extra = (True,) if mxfp8_quant else ()
    _module(
        "residual_rms_norm",
        "moe_finalize_all_reduce_residual_norm",
        comm.world_size,
        hidden_size,
        cluster_size,
        two_shot,
        expert_weights.shape[1],
        expert_weights.dtype,
        *extra,
    ).run(
        comm,
        out,
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        shared_output,
        residual,
        residual_out,
        norm_weight,
        float(eps),
        *(quant or (None, None)),
        prefetch_metadata,
    )
    return result


def moe_finalize_all_reduce(
    comm: Communicator,
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: Optional[torch.Tensor],
    *,
    cluster_size: int,
    out: Optional[torch.Tensor] = None,
    prefetch_metadata: bool = False,
) -> torch.Tensor:
    """1-shot ``out = allreduce(bf16(routed) + shared_output)``."""
    num_tokens, hidden_size = expert_weights.shape[0], gemm2_out.shape[1]
    out = (
        torch.empty(
            num_tokens, hidden_size, dtype=gemm2_out.dtype, device=gemm2_out.device
        )
        if out is None
        else out
    )
    if num_tokens == 0:
        return out
    _module(
        "store",
        "moe_finalize_all_reduce",
        comm.world_size,
        hidden_size,
        cluster_size,
        expert_weights.shape[1],
        expert_weights.dtype,
    ).run(
        comm,
        out,
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        shared_output,
        prefetch_metadata,
    )
    return out


# Qwen4 decode


def moe_finalize_shared_gate_all_reduce(
    comm: Communicator,
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: torch.Tensor,
    shared_gate: torch.Tensor,
    *,
    cluster_size: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out = allreduce(bf16(bf16(shared_gate * shared_output) + bf16(routed)))``, ``shared_gate`` fp32 per
    token."""
    out = torch.empty_like(shared_output) if out is None else out
    _module(
        "store",
        "moe_finalize_shared_gate_all_reduce",
        comm.world_size,
        shared_output.shape[1],
        cluster_size,
        expert_weights.shape[1],
        expert_weights.dtype,
    ).run(
        comm,
        out,
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        shared_output,
        shared_gate,
    )
    return out


# DeepSeek V4 (HC = 4)


def all_reduce_mhc_post_combine_norm(
    comm: Communicator,
    partial: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    cluster_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(reduced, mhc_out, normalized)``."""
    num_tokens, hidden_size = partial.shape
    out = torch.empty_like(partial)
    mhc_out = torch.empty(
        num_tokens, 4, hidden_size, dtype=torch.bfloat16, device=partial.device
    )
    normalized = torch.empty_like(partial)
    if num_tokens == 0:
        return out, mhc_out, normalized
    _module(
        "mhc_post",
        "all_reduce_mhc_post_combine_norm",
        comm.world_size,
        hidden_size,
        cluster_size,
    ).run(
        comm,
        out,
        partial,
        mhc_out,
        residual,
        post,
        comb,
        pre,
        norm_weight,
        float(eps),
        normalized,
    )
    return out, mhc_out, normalized


def _mhc(
    comm: Communicator,
    norm: bool,
    quant: bool,
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: Optional[torch.Tensor],
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: Optional[torch.Tensor],
    norm_weight: Optional[torch.Tensor],
    eps: float,
    cluster_size: int,
    scales: Optional[torch.Tensor] = None,
) -> Any:  # should be tuple with 2 or 3 elements
    """``scales`` (quant only): the scale tile to write, every byte of it (padding rows zeroed); allocated if None."""
    num_tokens, hidden_size = expert_weights.shape[0], residual.shape[-1]
    device = gemm2_out.device
    out = torch.empty(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    mhc_out = out.new_empty(num_tokens, 4, hidden_size)
    normalized = torch.empty_like(out) if norm else None
    quantized = (
        torch.empty(num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device=device)
        if quant
        else None
    )
    if quant and scales is None:
        scales = torch.empty(hidden_size // 32 * 128, dtype=torch.uint8, device=device)
    if num_tokens == 0 and not quant:
        return tuple(t for t in (out, mhc_out, normalized) if t is not None)
    _module(
        "mhc_post",
        "moe_finalize_all_reduce_mhc_post",
        comm.world_size,
        hidden_size,
        cluster_size,
        expert_weights.shape[1],
        expert_weights.dtype,
        norm,
        quant,
    ).run(
        comm,
        out,
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        shared_output,
        mhc_out,
        residual,
        post,
        comb,
        pre,
        norm_weight,
        float(eps),
        normalized,
        quantized,
        scales,
    )
    return tuple(
        t for t in (out, mhc_out, normalized, quantized, scales) if t is not None
    )


def moe_finalize_all_reduce_mhc_post(
    comm: Communicator,
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: Optional[torch.Tensor],
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    *,
    cluster_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(reduced, mhc_out)``."""
    return _mhc(
        comm,
        False,
        False,
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        shared_output,
        residual,
        post,
        comb,
        None,
        None,
        0.0,
        cluster_size,
    )


def moe_finalize_all_reduce_mhc_post_combine_norm(
    comm: Communicator,
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: Optional[torch.Tensor],
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    cluster_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(reduced, mhc_out, normalized)``."""
    return _mhc(
        comm,
        True,
        False,
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        shared_output,
        residual,
        post,
        comb,
        pre,
        norm_weight,
        eps,
        cluster_size,
    )


def moe_finalize_all_reduce_mhc_post_combine_norm_quant(
    comm: Communicator,
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: Optional[torch.Tensor],
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    cluster_size: int,
    scales: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(reduced, mhc_out, normalized, quantized, scales)``; at most 128 tokens (one scale tile). ``scales``:
    the tile to write, every byte of it (padding rows zeroed); allocated if None."""
    return _mhc(
        comm,
        True,
        True,
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        shared_output,
        residual,
        post,
        comb,
        pre,
        norm_weight,
        eps,
        cluster_size,
        scales,
    )


# Kimi K3


def all_reduce_norm_prefix(
    comm: Communicator,
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    num_norm_rows: int,
    cluster_size: int,
) -> torch.Tensor:
    """In place: allreduce, then RMSNorm over the first ``num_norm_rows`` rows of ``x`` viewed as ``[-1, H]``, ``H``
    the norm weight's size (the latent width)."""
    hidden_size = norm_weight.shape[0]
    _module(
        "rms_norm", "all_reduce_norm_prefix", comm.world_size, hidden_size, cluster_size
    ).run(comm, x.view(-1, hidden_size), norm_weight, float(eps), num_norm_rows)
    return x


def moe_finalize_all_reduce_norm(
    comm: Communicator,
    out: torch.Tensor,
    gemm2_out: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    cluster_size: int,
) -> torch.Tensor:
    """``out = rmsnorm(allreduce(finalize))`` on every row of ``out`` viewed as ``[-1, H]``, ``H`` the norm weight's
    size; top-k from ``expert_weights``."""
    hidden_size = norm_weight.shape[0]
    _module(
        "rms_norm",
        "moe_finalize_all_reduce_norm",
        comm.world_size,
        hidden_size,
        cluster_size,
        expert_weights.shape[1],
        expert_weights.dtype,
    ).run(
        comm,
        out.view(-1, hidden_size),
        gemm2_out,
        expanded_idx_to_permuted_idx,
        expert_weights,
        norm_weight,
        float(eps),
    )
    return out


# Beam 1.0


def _sandwich_norm(
    comm: Communicator,
    fn: str,
    partial: torch.Tensor,
    residual: torch.Tensor,
    post_norm_weight: torch.Tensor,
    next_norm_weight: Optional[torch.Tensor],
    eps: float,
    scales: tuple[float, float],
    cluster_size: int,
    *prologue_args,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual) if next_norm_weight is not None else None
    if partial.shape[0] == 0:
        return combined, normalized
    top_k = (partial.shape[1],) if partial.ndim == 3 else ()
    _module(
        "sandwich_norm", fn, comm.world_size, partial.shape[-1], cluster_size, *top_k
    ).run(
        comm,
        partial,
        residual,
        post_norm_weight,
        next_norm_weight,
        combined,
        normalized,
        float(eps),
        float(scales[0]),
        float(scales[1]),
        *prologue_args,
    )
    return combined, normalized


def all_reduce_sandwich_norm(
    comm: Communicator,
    partial: torch.Tensor,
    residual: torch.Tensor,
    post_norm_weight: torch.Tensor,
    next_norm_weight: Optional[torch.Tensor],
    eps: float,
    scales: tuple[float, float],
    *,
    cluster_size: int,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``x = allreduce(partial)`` of ``partial [T, H]``, then ``combined = bf16(bf16(rmsnorm(x) * post_norm_weight *
    x_scale) + bf16(residual * residual_scale))`` with ``(x_scale, residual_scale) = scales``, and with
    ``next_norm_weight`` also ``normalized = rmsnorm(combined) * next_norm_weight``.

    :returns: ``(combined, normalized)``; ``normalized`` is None without ``next_norm_weight``.
    """
    assert partial.ndim == 2, partial.shape
    return _sandwich_norm(
        comm,
        "all_reduce_sandwich_norm",
        partial,
        residual,
        post_norm_weight,
        next_norm_weight,
        eps,
        scales,
        cluster_size,
    )


def topk_sum_all_reduce_sandwich_norm(
    comm: Communicator,
    partial: torch.Tensor,
    residual: torch.Tensor,
    post_norm_weight: torch.Tensor,
    next_norm_weight: Optional[torch.Tensor],
    eps: float,
    scales: tuple[float, float],
    *,
    routed_scale: float,
    cluster_size: int,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """:func:`all_reduce_sandwich_norm` on ``bf16(routed_scale * sum_k partial[:, k])`` of ``partial [T, K, H]`` (the
    routing-weighted expert rows, summed in fp32).

    :returns: ``(combined, normalized)``; ``normalized`` is None without ``next_norm_weight``.
    """
    assert partial.ndim == 3, partial.shape
    return _sandwich_norm(
        comm,
        "topk_sum_all_reduce_sandwich_norm",
        partial,
        residual,
        post_norm_weight,
        next_norm_weight,
        eps,
        scales,
        cluster_size,
        float(routed_scale),
    )


# Mistral 5 wide-residual epilogue


def all_reduce_wide_residual(
    comm: Communicator,
    partial: torch.Tensor,
    streams: torch.Tensor,
    write_scale: torch.Tensor,
    retention: torch.Tensor,
    read_weight1: torch.Tensor,
    norm_weight1: torch.Tensor,
    eps1: float,
    *,
    cluster_size: int,
    two_shot: bool,
    extra_update: Optional[torch.Tensor] = None,
    read_weight2: Optional[torch.Tensor] = None,
    norm_weight2: Optional[torch.Tensor] = None,
    eps2: float = 1e-6,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Update FP32 residual streams in place and return one or two BF16 RMSNorm reads."""
    num_tokens, hidden_size = partial.shape
    num_streams = read_weight1.shape[0]
    read2 = read_weight2 is not None
    out1 = torch.empty_like(partial)
    out2 = torch.empty_like(partial) if read2 else None
    if num_tokens == 0:
        return out1, out2
    kernel = _module(
        "wide_residual",
        "all_reduce_wide_residual",
        comm.world_size,
        hidden_size,
        cluster_size,
        two_shot,
        num_streams,
        extra_update is not None,
        read2,
    )
    # The push plane is shared by successive reductions. Slice all row-major
    # operands together and write directly into the final output buffers.
    capacity = comm.push.slot_bytes // (hidden_size * partial.element_size())
    for start in range(0, num_tokens, capacity):
        rows = slice(start, start + capacity)
        kernel.run(
            comm,
            partial[rows],
            streams[rows],
            extra_update[rows] if extra_update is not None else None,
            write_scale,
            retention,
            read_weight1,
            norm_weight1,
            float(eps1),
            out1[rows],
            read_weight2,
            norm_weight2,
            float(eps2),
            out2[rows] if out2 is not None else None,
        )
    return out1, out2
