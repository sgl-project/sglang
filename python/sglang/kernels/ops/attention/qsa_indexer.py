"""Fused QSA (Qwen4-Exp sparse attention) indexer-prep kernels.

``qsa_index_q_norm_rope_store`` fuses, per token, the eager chain
split -> GemmaRMSNorm(index q) -> MRoPE(index q) -> raw-K store ->
RoPE-position store into one kernel launch.

``qsa_index_k_compress_store`` fuses, per completed compress group, the eager
chain gather -> fp32 mean -> GemmaRMSNorm -> MRoPE(group-start position) ->
compressed-cache store into one kernel launch.

Both kernels reproduce the eager numerics step by step (fp32 norm reduction,
per-op rounding to the compute dtype during RoPE, fp32 group mean rounded to
the compute dtype before the norm). Outputs are bit-comparable to the eager
indexer path: the eager RMSNorm (flashinfer's CuTe DSL kernel) reduces sums of
squares in an order that cannot be reproduced exactly, so a small fraction of
rows (~1 in 30k) may flip by one bf16 ulp on a rounding boundary.

With an fp8 indexer cache the rows are cast to e4m3 at the store (no scale),
so fp8 outputs match the eager path to one e4m3 ulp.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_qsa_indexer_module(
    dtype: torch.dtype, out_dtype: torch.dtype, head_dim: int, is_neox_style: bool
) -> Module:
    """Compile and cache the JIT QSA indexer module for one specialisation."""
    if dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError(f"Unsupported dtype {dtype}. Supported: bfloat16, float16")
    if out_dtype != dtype and out_dtype != torch.float8_e4m3fn:
        raise RuntimeError(
            f"Unsupported output dtype {out_dtype} for input dtype {dtype}. "
            "Supported: the input dtype, or float8_e4m3fn"
        )
    if head_dim not in (64, 128, 256):
        raise RuntimeError(
            f"Unsupported index head_dim {head_dim}. Supported: 64, 128, 256"
        )
    args = make_cpp_args(
        dtype, out_dtype, head_dim, is_neox_style, is_arch_support_pdl()
    )
    return load_jit(
        "qsa_indexer",
        *args,
        cuda_files=["attention/qsa_indexer.cuh"],
        cuda_wrappers=[
            ("q_prep", f"qsa_index_q_prep<{args}>"),
            ("k_compress", f"qsa_index_k_compress<{args}>"),
        ],
    )


def qsa_index_q_norm_rope_store(
    qk: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    weight: torch.Tensor,
    cache_loc: torch.Tensor,
    key_state_buffer: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    num_q_heads: int,
    rotary_dim: int,
    eps: float,
    is_neox_style: bool,
    q_heads_padded: Optional[int] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """
    Per-token fused index-Q prep.

    Parameters
    ----------
    qk              : CUDA bf16/fp16 [tokens, (num_q_heads + 1) * head_dim],
                      contiguous fused index Q/K projection output
    positions       : CUDA int64 [tokens] or [3, tokens] RoPE positions
                      (a strided trailing slice is accepted)
    cos_sin_cache   : CUDA fp32 [capacity, rotary_dim] RoPE cache
    axis_map        : CUDA int32 [rotary_dim // 2] position-axis per pair index
    weight          : [head_dim] gemma norm weight (kernel applies 1 + w)
    cache_loc       : CUDA int64 [tokens] linear slots (unit * ring_size + slot)
    key_state_buffer : CUDA [units, ring_size, 1, head_dim] raw-K ring (written),
                      with arbitrary unit/slot strides; flat [slots, head_dim]
                      and [slots, 1, head_dim] buffers are also accepted
    rope_position_buffer : CUDA int64 [units, ring_size, 3] position ring
                      (written); flat [slots, 3] buffers are also accepted
    num_q_heads     : number of index query heads
    rotary_dim      : rotated prefix of each head row
    eps             : RMSNorm epsilon
    is_neox_style   : NeoX (True) or GPT-J (False) RoPE pairing
    q_heads_padded  : output head count; heads >= num_q_heads are zero-filled
                      (defaults to num_q_heads)
    out_dtype       : dtype of the returned Q (default qk.dtype), fp8 e4m3 when
                      the indexer cache is fp8

    Returns
    -------
    CUDA tensor [tokens, q_heads_padded, head_dim]: normed + rotated index Q.
    """
    num_tokens = qk.shape[0]
    head_dim = weight.shape[0]
    if q_heads_padded is None:
        q_heads_padded = num_q_heads
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
    if out_dtype is None:
        out_dtype = qk.dtype
    if key_state_buffer.ndim == 4 and key_state_buffer.shape[-2] == 1:
        key_state_buffer = key_state_buffer.squeeze(-2)
    if key_state_buffer.ndim == 2:
        key_state_buffer = key_state_buffer.unsqueeze(1)
    if rope_position_buffer.ndim == 2:
        rope_position_buffer = rope_position_buffer.unsqueeze(1)
    q_out = torch.empty(
        (num_tokens, q_heads_padded, head_dim), dtype=out_dtype, device=qk.device
    )
    module = _jit_qsa_indexer_module(qk.dtype, out_dtype, head_dim, is_neox_style)
    module.q_prep(
        qk,
        q_out,
        weight,
        cos_sin_cache,
        axis_map,
        positions,
        positions.shape[0],
        cache_loc,
        key_state_buffer,
        rope_position_buffer,
        num_q_heads,
        rotary_dim,
        eps,
    )
    return q_out


def qsa_index_k_compress_store(
    key_state_buffer: torch.Tensor,
    group_locs: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    weight: torch.Tensor,
    write_locs: torch.Tensor,
    compressed_k_buffer: torch.Tensor,
    compress_ratio: int,
    rotary_dim: int,
    eps: float,
    is_neox_style: bool,
) -> None:
    """
    Per-group compressed-K prep (in-place store into ``compressed_k_buffer``).

    Parameters
    ----------
    key_state_buffer : CUDA bf16/fp16 [units, ring_size, 1, head_dim] raw-K ring,
                       with arbitrary unit/slot strides; flat [slots, head_dim]
                       and [slots, 1, head_dim] buffers are also accepted
    group_locs       : CUDA int32 [groups, compress_ratio] state slots of each
                       completed group, group-start slot in column 0 (its RoPE
                       position rotates the group; other columns any order)
    rope_position_buffer : CUDA int64 [units, ring_size, 3] RoPE ring,
                       or flat [slots, 3] per-slot coordinates
    cos_sin_cache    : CUDA fp32 [capacity, rotary_dim] RoPE cache
    axis_map         : CUDA int32 [rotary_dim // 2] position-axis per pair index
    weight           : [head_dim] gemma norm weight (kernel applies 1 + w)
    write_locs       : CUDA int32 [groups] compressed-cache slots to write
    compressed_k_buffer : CUDA [slots, 1, head_dim] or
                       [pages, page_size, 1, head_dim], with arbitrary page/slot
                       strides (written), ring dtype or fp8 e4m3.
                       Legacy [slots, head_dim] is also accepted.
    compress_ratio   : raw keys per compressed key
    rotary_dim       : rotated prefix of each head row
    eps              : RMSNorm epsilon
    is_neox_style    : NeoX (True) or GPT-J (False) RoPE pairing
    """
    head_dim = weight.shape[0]
    if key_state_buffer.ndim == 4 and key_state_buffer.shape[-2] == 1:
        key_state_buffer = key_state_buffer.squeeze(-2)
    if key_state_buffer.ndim == 2:
        key_state_buffer = key_state_buffer.unsqueeze(1)
    if rope_position_buffer.ndim == 2:
        rope_position_buffer = rope_position_buffer.unsqueeze(1)
    if compressed_k_buffer.ndim in (3, 4):
        if compressed_k_buffer.shape[-2] != 1:
            raise ValueError("QSA compressed K requires one KV head")
        compressed_k_buffer = compressed_k_buffer.squeeze(-2)
    if compressed_k_buffer.ndim == 2:
        compressed_k_buffer = compressed_k_buffer.unsqueeze(1)
    elif compressed_k_buffer.ndim != 3:
        raise ValueError("QSA compressed K must have rank 2, 3 or 4")
    module = _jit_qsa_indexer_module(
        key_state_buffer.dtype, compressed_k_buffer.dtype, head_dim, is_neox_style
    )
    module.k_compress(
        key_state_buffer,
        group_locs,
        rope_position_buffer,
        cos_sin_cache,
        axis_map,
        weight,
        write_locs,
        compressed_k_buffer,
        compress_ratio,
        rotary_dim,
        eps,
    )
