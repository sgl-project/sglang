from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_FUSED_ROPE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@cache_once
def _jit_rotary_embedding_module() -> Module:
    return load_jit(
        "rotary_embedding",
        cuda_files=["elementwise/pos_enc.cuh"],
        cuda_wrappers=[("rotary_embedding", "RotaryEmbeddingKernel::run")],
    )


@cache_once
def _jit_rope_scale_store_module() -> Module:
    return load_jit(
        "bf16_rope_scale_store",
        cuda_files=["elementwise/pos_enc.cuh"],
        cuda_wrappers=[("run", "BF16RopeScaleStoreKernel::run")],
        extra_cuda_cflags=["--ftz=false"],
    )


@register_custom_op(
    op_name="bf16_rope_scale_store",
    mutates_args=["query", "key_cache", "value_cache"],
)
def bf16_rope_scale_store(
    qkv: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    locations: torch.Tensor,
    value_scale: float,
) -> None:
    """NeoX RoPE on packed BF16 QKV, with contiguous Q and scaled V cache writes."""
    _jit_rope_scale_store_module().run(
        qkv, query, key_cache, value_cache, cos_sin, positions, locations, value_scale
    )


@cache_once
def _jit_fused_rope_module(
    is_neox: bool,
    rope_dim: int,
    dtype: torch.dtype,
    q_dtype: torch.dtype,
    q_out_dtype: Optional[torch.dtype] = None,
) -> Module:
    if (
        dtype not in _SUPPORTED_FUSED_ROPE_DTYPES
        or q_dtype not in _SUPPORTED_FUSED_ROPE_DTYPES
    ):
        raise ValueError(
            f"Unsupported fused RoPE dtypes: q={q_dtype}, k={dtype}; "
            f"expected one of {_SUPPORTED_FUSED_ROPE_DTYPES}"
        )
    if q_out_dtype is not None:
        if q_out_dtype not in (torch.float8_e4m3fn, q_dtype, dtype):
            raise ValueError(
                f"Unsupported q_out dtype {q_out_dtype}; "
                f"expected float8_e4m3fn, {q_dtype}, or {dtype}"
            )
        if q_out_dtype == torch.float8_e4m3fn and current_arch().cuda is None:
            raise RuntimeError("fused_rope fp8 q_out requires CUDA")
    # q_dtype supports a same-size mixed-dtype q, e.g. fp16 q with bf16 k;
    # k/v/caches use dtype. q_out_dtype (any size, e.g. fp8) is what run_rope_qout
    # writes the rotated q as.
    args = make_cpp_args(
        is_neox,
        rope_dim,
        is_arch_support_pdl(),
        dtype,
        q_dtype,
        *([q_out_dtype] if q_out_dtype is not None else []),
    )
    return load_jit(
        "fused_rope",
        *args,
        cuda_files=["elementwise/rope.cuh"],
        cuda_wrappers=[
            ("run_rope", f"FusedRopeKernel<{args}>::run"),
            ("run_rope_store", f"FusedRopeKernel<{args}>::run_fused"),
            ("run_rope_qout", f"FusedRopeKernel<{args}>::run_qout"),
        ],
    )


@register_custom_op(
    op_name="rotary_embedding_with_key",
    mutates_args=["query", "key"],
)
def rotary_embedding_with_key(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool = True,
) -> None:
    module = _jit_rotary_embedding_module()
    module.rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox)


@register_custom_op(
    op_name="rotary_embedding_without_key",
    mutates_args=["query"],
)
def rotary_embedding_without_key(
    positions: torch.Tensor,
    query: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool = True,
) -> None:
    module = _jit_rotary_embedding_module()
    module.rotary_embedding(positions, query, None, head_size, cos_sin_cache, is_neox)


def rotary_embedding(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: Optional[torch.Tensor],
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool = True,
):
    if key is None:
        rotary_embedding_without_key(
            positions, query, head_size, cos_sin_cache, is_neox
        )
    else:
        rotary_embedding_with_key(
            positions, query, key, head_size, cos_sin_cache, is_neox
        )
    return query, key


class FusedSetKVBufferArg(msgspec.Struct):
    """KV-cache targets for fused RoPE + KV store."""

    value: torch.Tensor
    k_buffer: torch.Tensor
    v_buffer: torch.Tensor
    cache_loc: torch.Tensor


@register_custom_op(op_name="apply_rope_inplace", mutates_args=["q", "k"])
def _apply_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    is_neox: bool,
    rope_dim: int,
) -> None:
    module = _jit_fused_rope_module(is_neox, rope_dim, k.dtype, q.dtype)
    module.run_rope(q, k, cos_sin_cache, positions)


@register_custom_op(op_name="apply_rope_qout", mutates_args=["k", "q_out"])
def _apply_rope_qout(
    q: torch.Tensor,
    k: torch.Tensor,
    q_out: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    is_neox: bool,
    rope_dim: int,
) -> None:
    module = _jit_fused_rope_module(is_neox, rope_dim, k.dtype, q.dtype, q_out.dtype)
    module.run_rope_qout(q, k, q_out, cos_sin_cache, positions)


def apply_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    is_neox: bool,
    rope_dim: int = 0,
    q_out: Optional[torch.Tensor] = None,
) -> None:
    """
    Fused inplace rotary position embedding for query and key tensors.

    Args:
        q: Query tensor of shape [num_tokens, num_qo_heads, rope_dim].
        k: Key tensor of shape [num_tokens, num_kv_heads, rope_dim].
        cos_sin_cache: Cosine/sine cache of shape [max_position, rope_dim],
            where the first half along dim=-1 is cos and the second half is sin.
            Must be float32.
        positions: Position indices of shape [num_tokens], int32 or int64.
        is_neox: Whether to use GPT-NeoX style (True) or GPT-J interleaved style (False).
        rope_dim: Rotary embedding dimension. Defaults to cos_sin_cache.size(-1).
        q_out: Optional [num_tokens, num_qo_heads, rope_dim] buffer of another
            dtype (fp8 e4m3, for an FP8-KV attention kernel that quantizes q
            anyway): the rotated q is written there, rounded to q's dtype
            first, and q itself is left as it was.
    """
    rope_dim = rope_dim or cos_sin_cache.size(-1)
    if q_out is not None:
        _apply_rope_qout(q, k, q_out, cos_sin_cache, positions, is_neox, rope_dim)
        return
    _apply_rope_inplace(q, k, cos_sin_cache, positions, is_neox, rope_dim)


@register_custom_op(mutates_args=["q", "k", "k_cache", "v_cache"])
def apply_rope_inplace_with_kvcache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    *,
    is_neox: bool,
    rope_dim: int = 0,
) -> None:
    """
    Fused inplace RoPE + KV cache store.

    Applies rotary position embedding to q and k inplace. The rotated k is also
    stored in k_cache. The original v is also stored in v_cache.

    Args:
        q: Query tensor of shape [num_tokens, num_qo_heads, head_dim].
        k: Key tensor of shape [num_tokens, num_kv_heads, head_dim].
        v: Value tensor of shape [num_tokens, num_kv_heads, head_dim].
        k_cache: Key cache of shape [cache_size, num_kv_heads * head_dim].
        v_cache: Value cache of shape [cache_size, num_kv_heads * head_dim].
        cos_sin_cache: Cosine/sine cache of shape [max_position, rope_dim], float32.
        positions: Position indices of shape [num_tokens], int32 or int64.
        out_loc: Cache write locations of shape [num_tokens], same dtype as positions.
        is_neox: Whether to use GPT-NeoX style (True) or GPT-J interleaved (False).
        rope_dim: Rotary embedding dimension. Defaults to cos_sin_cache.size(-1).
    """
    rope_dim = rope_dim or cos_sin_cache.size(-1)
    v = v.view_as(k)
    module = _jit_fused_rope_module(is_neox, rope_dim, k.dtype, q.dtype)
    module.run_rope_store(q, k, v, k_cache, v_cache, cos_sin_cache, positions, out_loc)


# NOTE: this name is intentionally set as the old kernel in `sgl_kernel`
def apply_rope_with_cos_sin_cache_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    is_neox: bool,
    rope_dim: int = 0,
    fused_args: Optional[FusedSetKVBufferArg] = None,
    q_out: Optional[torch.Tensor] = None,
) -> None:
    """
    Apply RoPE to q and k inplace, with optional fused kv cache store.

    If `fused_args` is provided, it will perform fused RoPE and KV cache store.
    Otherwise, it will only apply RoPE inplace.

    Args:
        q: Query tensor of shape [num_tokens, num_qo_heads, head_dim].
        k: Key tensor of shape [num_tokens, num_kv_heads, head_dim].
        cos_sin_cache: Cosine/sine cache of shape [max_position, rope_dim], float32.
        positions: Position indices of shape [num_tokens], int32 or int64.
        is_neox: Whether to use GPT-NeoX style (True) or GPT-J interleaved (False).
        rope_dim: Rotary embedding dimension. Defaults to cos_sin_cache.size(-1).
        fused_args: Optional arguments for fused RoPE + KV cache store. If None,
            only RoPE will be applied inplace without touching kv cache.
        q_out: Optional buffer the rotated q is written to instead of q (see
            apply_rope_inplace); not combined with fused_args.
    """
    if fused_args is not None:
        if q_out is not None:
            raise ValueError("q_out is not supported with the fused KV store")
        apply_rope_inplace_with_kvcache(
            q,
            k,
            fused_args.value,
            fused_args.k_buffer,
            fused_args.v_buffer,
            cos_sin_cache,
            positions,
            fused_args.cache_loc,
            is_neox=is_neox,
            rope_dim=rope_dim,
        )
    else:
        apply_rope_inplace(
            q,
            k,
            cos_sin_cache,
            positions,
            is_neox=is_neox,
            rope_dim=rope_dim,
            q_out=q_out,
        )
