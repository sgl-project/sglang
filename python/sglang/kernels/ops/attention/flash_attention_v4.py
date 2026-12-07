from __future__ import annotations

from functools import cache, lru_cache
from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from sglang.kernels.kernel_api_logging import debug_kernel_api

try:
    from sglang.kernels.ops.attention.flash_attn.cute import (
        flash_attn_varlen_func as _flash_attn_varlen_func,
    )
except Exception as _e:  # pragma: no cover
    _flash_attn_varlen_func = None
    _flash_attn_import_error = _e
else:
    _flash_attn_import_error = None


def is_flash_attention_v4_available() -> bool:
    return _flash_attn_varlen_func is not None


@lru_cache(maxsize=1)
def _get_gqa_512_jit_cache():
    from sglang.kernels.ops.attention.flash_attn.cute.interface import _get_jit_cache

    return _get_jit_cache("fwd_gqa_512")


def flash_attn_gqa_512(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: float = 1.0,
    lse: Optional[torch.Tensor] = None,
    pack_gqa: bool = True,
    causal: bool = False,
) -> torch.Tensor:
    """GQA with 512-dimensional keys and separate values."""
    import cutlass.cute as cute

    from sglang.kernels.ops.attention.flash_attn.cute.cute_dsl_utils import (
        to_cute_tensor,
    )
    from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_mla_sm100 import (
        FlashAttentionMLAForwardSm100,
    )

    if cu_seqlens_q is not None:
        cu_seqlens_q = cu_seqlens_q.to(dtype=torch.int32)
    args = (
        q,
        k,
        v,
        out,
        lse,
        softmax_scale,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_k,
        page_table,
    )
    use_cpasync = page_table is not None and k.shape[1] != 128
    key = (
        pack_gqa,
        causal,
        q.device,
        q.shape[-2] // k.shape[-2],
        k.shape[-2],
        q.shape[-1],
        v.shape[-1],
        use_cpasync,
        tuple(
            (t.ndim, t.dtype, tuple(s if s in (0, 1) else 2 for s in t.stride()))
            if isinstance(t, torch.Tensor)
            else t
            for t in args
        ),
    )
    cache = _get_gqa_512_jit_cache()
    if key not in cache:
        compile_args = [
            to_cute_tensor(
                t,
                assumed_align=4
                if t.dtype in (torch.int32, torch.int64, torch.float32)
                else 16,
            )
            if isinstance(t, torch.Tensor)
            else t
            for t in args
        ]
        kernel = FlashAttentionMLAForwardSm100(
            is_causal=causal,
            use_cpasync_load_KV=use_cpasync,
            is_topk_gather=False,
            pack_gqa=pack_gqa,
            qhead_per_kvhead=q.shape[-2] // k.shape[-2],
            nheads_kv=k.shape[-2],
            is_varlen_q=cu_seqlens_q is not None,
            has_qk=False,
        )
        cache[key] = cute.compile(
            kernel.forward_gqa,
            *compile_args,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    cache[key](*args)
    return out


@cache
def _uses_dedicated_hd256_kernel() -> bool:
    # Mirrors use_dedicated_hd256_kernel in flash_attn/cute/interface.py.
    from sglang.kernels.ops.attention.flash_attn.cute.interface import (
        _get_device_arch,
    )

    return _get_device_arch() // 10 in (10, 11)


def _maybe_contiguous(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _routes_to_gqa_512(
    *,
    q,
    k,
    v,
    qv,
    cu_seqlens_q,
    cu_seqlens_k,
    seqused_k,
    page_table,
    window_size,
    softcap,
    unsupported,
) -> bool:
    # On SM100/SM110 the FA4 MHA kernels stop at head_dim 256 (TMEM columns), so a
    # paged (512, 512) layer (Gemma-4 global attention) runs the MLA kernel's GQA
    # entry with separate K and V, as flash_attn_gqa_512 does for dLLM.
    return (
        qv is None
        and q.shape[-1] == 512
        and k.shape[-1] == 512
        and v.shape[-1] == 512
        and q.dtype == torch.bfloat16
        and page_table is not None
        and seqused_k is not None
        and cu_seqlens_q is not None
        and cu_seqlens_k is None
        and window_size == (None, None)
        and not softcap
        and not any(t is not None for t in unsupported)
        and _uses_dedicated_hd256_kernel()
    )


def _paged_gqa_512_fwd(
    q,
    k,
    v,
    *,
    cu_seqlens_q,
    seqused_k,
    page_table,
    softmax_scale,
    causal,
    return_softmax_lse,
    out,
):
    if out is None:
        out = torch.empty_like(q)
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    # The MLA kernel writes LSE as (total_q, num_heads); FA4 MHA returns (num_heads, total_q).
    lse = (
        torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
        if return_softmax_lse
        else None
    )
    flash_attn_gqa_512(
        q,
        k,
        v,
        out,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=seqused_k,
        page_table=page_table,
        softmax_scale=softmax_scale,
        lse=lse,
        causal=causal,
    )
    return (out, lse.t().contiguous()) if return_softmax_lse else out


_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _routes_to_upstream_hd256(
    *,
    q,
    k,
    v,
    qv,
    seqused_q,
    seqused_k,
    page_table,
    window_size,
    softcap,
    mask_mod,
    descales,
    out,
    unsupported,
) -> bool:
    # The vendored dedicated hd256 kernel rejects per-request lengths (paged KV),
    # sliding windows, softcap and mask_mod; the upstream snapshot under
    # flash_attn/cute/upstream serves those. Calls it already runs stay on it.
    # An FP8 KV cache gives FP8 Q/K/V (one dtype) with optional per-(sequence,
    # kv head) descales; the snapshot takes those as TensorwiseScales and writes
    # a bf16 output. Mixed Q and KV dtypes keep the old path and its error.
    is_fp8 = q.dtype in _FP8_DTYPES
    if (
        qv is not None
        or q.shape[-1] != 256
        or k.shape[-1] != 256
        or v.shape[-1] != 256
        or q.dtype not in (torch.bfloat16, torch.float16, *_FP8_DTYPES)
        or not (k.dtype == v.dtype == q.dtype)
        or (is_fp8 and out is not None and out.dtype != torch.bfloat16)
        or (not is_fp8 and any(t is not None for t in descales))
        or any(t is not None for t in unsupported)
        or not _uses_dedicated_hd256_kernel()
    ):
        return False
    return (
        seqused_q is not None
        or seqused_k is not None
        or page_table is not None
        or window_size != (None, None)
        or bool(softcap)
        or mask_mod is not None
    )


def _upstream_hd256_fwd(
    q,
    k,
    v,
    *,
    cu_seqlens_q,
    cu_seqlens_k,
    seqused_q,
    seqused_k,
    max_seqlen_q,
    max_seqlen_k,
    page_table,
    softmax_scale,
    causal,
    softcap,
    window_size,
    num_splits,
    pack_gqa,
    mask_mod,
    aux_tensors,
    descales,
    return_softmax_lse,
    out,
):
    from sglang.kernels.ops.attention.flash_attn.cute.upstream.interface import (
        TensorwiseScales,
        _flash_attn_fwd,
    )

    out, lse, *_ = _flash_attn_fwd(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_table=page_table,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=softcap or None,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        # SGLang's q/k/v_descale are fp32 (batch, num_kv_heads), the layout of
        # upstream's TensorwiseScales; a missing member means 1.
        scales=(
            TensorwiseScales(*descales)
            if any(t is not None for t in descales)
            else None
        ),
        return_lse=return_softmax_lse,
        out=out,
    )
    return (out, lse) if return_softmax_lse else out


def _pad_mla_q_heads(q, qv, v, pack_gqa):
    if qv is None or pack_gqa is False:
        return q, qv, None

    num_heads = qv.shape[-2]
    num_kv_heads = v.shape[-2]
    qhead_per_kvhead = num_heads // num_kv_heads
    if 128 % qhead_per_kvhead == 0 or qhead_per_kvhead % 128 == 0:
        return q, qv, None

    qhead_per_kvhead_padded = 1 << (qhead_per_kvhead - 1).bit_length()

    def pad(x):
        if x is None:
            return None
        prefix = x.shape[:-2]
        x = x.reshape(*prefix, num_kv_heads, qhead_per_kvhead, x.shape[-1])
        x = F.pad(x, (0, 0, 0, qhead_per_kvhead_padded - qhead_per_kvhead))
        return x.reshape(*prefix, num_kv_heads * qhead_per_kvhead_padded, x.shape[-1])

    # Pad each KV group to a valid ratio so MLA stays on the packed kernel.
    return (
        pad(q),
        pad(qv),
        (
            num_kv_heads,
            qhead_per_kvhead,
            qhead_per_kvhead_padded,
        ),
    )


def _unpad_mla_result(result, head_padding):
    if head_padding is None:
        return result

    num_kv_heads, qhead_per_kvhead, qhead_per_kvhead_padded = head_padding
    out, lse = result
    prefix = out.shape[:-2]
    out = out.reshape(*prefix, num_kv_heads, qhead_per_kvhead_padded, out.shape[-1])[
        ..., :qhead_per_kvhead, :
    ]
    out = out.reshape(
        *prefix, num_kv_heads * qhead_per_kvhead, out.shape[-1]
    ).contiguous()
    if lse is not None:
        prefix = lse.shape[:-1]
        lse = lse.reshape(*prefix, num_kv_heads, qhead_per_kvhead_padded)[
            ..., :qhead_per_kvhead
        ]
        lse = lse.reshape(*prefix, num_kv_heads * qhead_per_kvhead).contiguous()
    return out, lse


@debug_kernel_api
def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    qv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: Optional[float] = None,
    window_size: Tuple[Optional[int], Optional[int]] = (-1, -1),
    learnable_sink: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    score_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    q_descale: Optional[
        torch.Tensor
    ] = None,  # legacy per-tensor FP8 descale scalar (fp8_e4m3/e5m2 KV)
    k_descale: Optional[torch.Tensor] = None,  # legacy per-tensor FP8 descale scalar
    v_descale: Optional[torch.Tensor] = None,  # legacy per-tensor FP8 descale scalar
    sfq: Optional[
        torch.Tensor
    ] = None,  # MXFP8 UE8M0 per-32-elem block scales (block-scaled QK^T)
    sfk: Optional[
        torch.Tensor
    ] = None,  # MXFP8 UE8M0 per-32-elem block scales (block-scaled QK^T)
    sfv: Optional[
        torch.Tensor
    ] = None,  # MXFP8 UE8M0 per-32-elem block scales (in-kernel V dequant)
    rel_bias: Optional[torch.Tensor] = None,
    rel_bias_prep_cache: Optional[dict] = None,
    return_softmax_lse: bool = False,
    mask_mod: Optional[Callable] = None,
    out: Optional[torch.Tensor] = None,
    rel_bias_presheared: bool = False,
    **_: object,
):
    if _flash_attn_varlen_func is None:  # pragma: no cover
        raise ImportError(
            "The vendored FlashAttention-4 CuTe kernels failed to import; check "
            "that nvidia-cutlass-dsl and its CUDA dependencies are installed."
        ) from _flash_attn_import_error

    q, k, v, qv = [_maybe_contiguous(t) for t in (q, k, v, qv)]
    if window_size == (-1, -1):
        window_size = (None, None)
    if _routes_to_gqa_512(
        q=q,
        k=k,
        v=v,
        qv=qv,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_k=seqused_k,
        page_table=page_table,
        window_size=window_size,
        softcap=softcap,
        unsupported=(
            seqused_q,
            learnable_sink,
            sinks,
            score_mod,
            mask_mod,
            aux_tensors,
            q_descale,
            k_descale,
            v_descale,
            sfq,
            sfk,
            sfv,
            rel_bias,
        ),
    ):
        return _paged_gqa_512_fwd(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            page_table=page_table,
            softmax_scale=softmax_scale,
            causal=causal,
            return_softmax_lse=return_softmax_lse,
            out=out,
        )
    if _routes_to_upstream_hd256(
        q=q,
        k=k,
        v=v,
        qv=qv,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        page_table=page_table,
        window_size=window_size,
        softcap=softcap,
        mask_mod=mask_mod,
        descales=(q_descale, k_descale, v_descale),
        out=out,
        unsupported=(
            learnable_sink,
            sinks,
            score_mod,
            sfq,
            sfk,
            sfv,
            rel_bias,
        ),
    ):
        return _upstream_hd256_fwd(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            page_table=page_table,
            softmax_scale=softmax_scale,
            causal=causal,
            softcap=softcap,
            window_size=window_size,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            mask_mod=mask_mod,
            aux_tensors=aux_tensors,
            descales=(q_descale, k_descale, v_descale),
            return_softmax_lse=return_softmax_lse,
            out=out,
        )
    if (
        qv is None
        and q.shape[-1] == 256
        and k.shape[-1] == 256
        and v.shape[-1] == 256
        and _uses_dedicated_hd256_kernel()
    ):
        # The vendored dedicated hd256 kernel assumes dense Q/K/V strides. Other
        # archs read the real strides, so a strided paged KV cache (e.g. a layer of
        # the unified-memory pool) must not be copied whole on every call.
        # TODO: Remove this workaround after the FA4 in current environment includes
        # https://github.com/Dao-AILab/flash-attention/pull/2670 (flash-attn-4 >= 4.0.0b20).
        q, k, v = [t.contiguous() for t in (q, k, v)]
    q, qv, mla_head_padding = _pad_mla_q_heads(q, qv, v, pack_gqa)
    if qv is not None and num_splits < 1:
        # FA4 MLA does not implement split-KV; auto mode must use one split.
        num_splits = 1
    cu_seqlens_q, cu_seqlens_k = [
        _maybe_contiguous(t) for t in (cu_seqlens_q, cu_seqlens_k)
    ]
    seqused_q, seqused_k = [_maybe_contiguous(t) for t in (seqused_q, seqused_k)]
    page_table = _maybe_contiguous(page_table)

    if learnable_sink is None and sinks is not None:
        learnable_sink = sinks

    # sf* = MXFP8 UE8M0 block scale factors (per-32-element), for the
    # block-scaled QK^T / V-dequant path. *_descale = the legacy per-tensor
    # FP8 descale scalars (kv_cache_dtype fp8_e4m3/fp8_e5m2). Only one group is
    # ever populated for a given call. Non-None kwargs only, so bf16/other calls
    # don't hand these to the kernel.
    sf_kwargs = {}
    if sfq is not None:
        sf_kwargs["sfq"] = sfq
    if sfk is not None:
        sf_kwargs["sfk"] = sfk
    if sfv is not None:
        sf_kwargs["sfv"] = sfv

    descale_kwargs = {}
    if q_descale is not None:
        descale_kwargs["q_descale"] = q_descale
    if k_descale is not None:
        descale_kwargs["k_descale"] = k_descale
    if v_descale is not None:
        descale_kwargs["v_descale"] = v_descale

    rel_bias_kwargs = {}
    if rel_bias is not None:
        rel_bias_kwargs["rel_bias"] = rel_bias
        if rel_bias_presheared:
            rel_bias_kwargs["rel_bias_presheared"] = True
    if rel_bias_prep_cache is not None:
        rel_bias_kwargs["rel_bias_prep_cache"] = rel_bias_prep_cache
    # The kernel writes into out, except where it pads MLA heads: its output
    # then has more heads than out, and the result is a new tensor.
    out_kwargs = {"out": out} if out is not None and mla_head_padding is None else {}
    result = _flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        qv=qv,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_table=page_table,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=softcap,
        window_size=window_size,
        learnable_sink=learnable_sink,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        mask_mod=mask_mod,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
        return_lse=return_softmax_lse,
        **sf_kwargs,
        **descale_kwargs,
        **rel_bias_kwargs,
        **out_kwargs,
    )
    result = _unpad_mla_result(result, mla_head_padding)

    if return_softmax_lse:
        return result
    if isinstance(result, tuple):
        return result[0]
    return result


@debug_kernel_api
def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    qv: Optional[torch.Tensor] = None,
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[Union[int, torch.Tensor]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    rotary_seqlens: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    attention_chunk: Optional[int] = None,
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    scheduler_metadata=None,
    num_splits: int = 0,
    pack_gqa: Optional[bool] = None,
    sm_margin: int = 0,
    sinks: Optional[torch.Tensor] = None,
    score_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    sfq: Optional[torch.Tensor] = None,
    sfk: Optional[torch.Tensor] = None,
    sfv: Optional[torch.Tensor] = None,
    rel_bias: Optional[torch.Tensor] = None,
    rel_bias_prep_cache: Optional[dict] = None,
    return_softmax_lse: bool = False,
    mask_mod: Optional[Callable] = None,
    out: Optional[torch.Tensor] = None,
    rel_bias_presheared: bool = False,
    **_: object,
):
    if k is not None or v is not None:
        raise NotImplementedError("FA4 does not support updating KV cache in-place.")
    if rotary_cos is not None or rotary_sin is not None or rotary_seqlens is not None:
        raise NotImplementedError("FA4 path does not support rotary embedding.")
    if cache_batch_idx is not None or cache_leftpad is not None:
        raise NotImplementedError(
            "FA4 path does not support non-consecutive batch indices or left padding."
        )
    if isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (k_cache.shape[0],), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )

    result = flash_attn_varlen_func(
        q=q,
        k=k_cache,
        v=v_cache,
        qv=qv,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=cache_seqlens,
        max_seqlen_q=max_seqlen_q,
        page_table=page_table,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=softcap if softcap != 0.0 else None,
        window_size=window_size,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        learnable_sink=sinks,
        mask_mod=mask_mod,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        sfq=sfq,
        sfk=sfk,
        sfv=sfv,
        rel_bias=rel_bias,
        rel_bias_presheared=rel_bias_presheared,
        rel_bias_prep_cache=rel_bias_prep_cache,
        return_softmax_lse=True,
        out=out,
    )

    if return_softmax_lse:
        return result
    if isinstance(result, tuple):
        return result[0]
    return result


@cache
def make_image_mask_mod(window_left: int = -1):
    """Causal text plus same-image bidirectionality, with a left-window bound.

    aux_tensors are packed query image ranges (inclusive, -1 for text) and
    cu_seqlens_q. Ranges use absolute positions in each request's KV sequence.
    Cache the callback so its identity remains stable across forward passes.
    """
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32

    from sglang.kernels.ops.attention.flash_attn.cute.utils import (
        scalar_to_ssa,
        ssa_to_scalar,
    )

    @cute.jit
    def image_mask(batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        ranges, cu_q = aux_tensors
        # Partial tiles can call the mask on padded query rows. Clamp the load;
        # the kernel separately masks those rows out of the output.
        local_q = cutlass.min(ssa_to_scalar(q_idx), seqlen_info.seqlen_q - 1)
        row = cutlass.max(cu_q[batch_idx[0]] + local_q, Int32(0))
        begin = scalar_to_ssa(ranges[row, 0], Int32)
        end = scalar_to_ssa(ranges[row, 1], Int32)
        absolute_q = q_idx + scalar_to_ssa(
            seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32
        )
        keep = (kv_idx <= absolute_q) | ((kv_idx >= begin) & (kv_idx <= end))
        if cutlass.const_expr(window_left >= 0):
            keep = keep & (kv_idx >= absolute_q - window_left)
        return keep

    image_mask.__vec_size__ = 1
    return image_mask
