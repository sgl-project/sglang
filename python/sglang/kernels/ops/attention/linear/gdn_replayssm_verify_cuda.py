"""GDN ReplaySSM target verify for the compact bf16 ring in a tcgen05 CUDA kernel,
with the contract of ``gdn_replayssm_spec_decode(..., launch_mode="verify")``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_DIM = 128
_RING = 16
MAX_SPEC_LEN = 4


def _is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


@cache_once
def _jit_gdn_replayssm_verify_module() -> Module:
    if not _is_supported_arch():
        raise RuntimeError(
            "gdn_replayssm_verify_cuda requires CUDA SM100 or SM103 (tcgen05)"
        )
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "gdn_replayssm_verify",
        *args,
        cuda_files=["attention/gdn_replayssm_verify.cuh"],
        cuda_wrappers=[("verify", f"GdnReplaySSMVerify<{args}>::run")],
        cuda_arch_policy="specific",
    )


def prewarm_gdn_replayssm_verify_cuda() -> None:
    _jit_gdn_replayssm_verify_module()


def can_use_gdn_replayssm_verify_cuda(
    *,
    io_dtype: torch.dtype,
    state_dtype: torch.dtype,
    ring_dtype: torch.dtype,
    head_k_dim: int,
    head_v_dim: int,
    ring_len: int,
    num_k_heads: int,
    num_v_heads: int,
    has_residuals: bool,
    has_beta_cache: bool,
) -> bool:
    """Whether the SM100/SM103 tcgen05 verify kernel supports this static pool/model config."""
    return (
        _is_supported_arch()
        and io_dtype == torch.bfloat16
        and state_dtype == torch.bfloat16
        and ring_dtype == torch.bfloat16
        and head_k_dim == _DIM
        and head_v_dim == _DIM
        and ring_len == _RING
        and num_k_heads > 0
        and num_v_heads > 0
        and num_v_heads % num_k_heads == 0
        and has_residuals
        and not has_beta_cache
    )


def gdn_replayssm_verify_cuda(
    *,
    q: torch.Tensor,  # [tokens, H, 128] bf16
    k: torch.Tensor,  # [tokens, H, 128] bf16
    v: torch.Tensor,  # [tokens, HV, 128] bf16
    a: torch.Tensor,  # [tokens, HV] bf16
    b: torch.Tensor,  # [tokens, HV] bf16
    A_log: torch.Tensor,  # [HV] fp32 or bf16
    dt_bias: torch.Tensor,  # [HV] fp32 or bf16
    checkpoint_state: torch.Tensor,  # [slots, HV, 128, 128] bf16, read only
    d_cache: torch.Tensor,  # [rings, HV, 16, 128] bf16
    k_cache: torch.Tensor,  # [rings, H, 16, 128] bf16
    g_cache: torch.Tensor,  # [rings, HV, 16] fp32
    d_residual_cache: torch.Tensor,  # low part of d_cache
    k_residual_cache: torch.Tensor,  # low part of k_cache
    out: torch.Tensor,  # [tokens, HV, 128] bf16
    query_start_loc: torch.Tensor,  # [rows + 1] int32 or int64
    ssm_state_indices: torch.Tensor,  # [rows] int32 or int64
    replay_indices: torch.Tensor,  # [rows] int32 or int64
    write_pos: torch.Tensor,  # [rings] int32
    cache_base: torch.Tensor,  # [rings] int32
    is_flush: torch.Tensor,  # [rings] int8
    scale: float,
    null_block_id: int = -1,
    kernel: int = 0,  # 0 auto, 1 one worker set per CTA, 2 three worker sets per CTA
) -> torch.Tensor:
    _jit_gdn_replayssm_verify_module().verify(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        out,
        checkpoint_state,
        d_cache,
        d_residual_cache,
        k_cache,
        k_residual_cache,
        g_cache,
        query_start_loc,
        ssm_state_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        scale,
        null_block_id,
        kernel,
    )
    return out
