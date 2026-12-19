"""Validate GLM-5.3 MXFP4 attention inputs and call the gfx950 HIP kernels."""

from __future__ import annotations

from typing import Any

import torch


def glm53_mxfp4_refresh_decode_index_stream(
    *,
    static_indices: torch.Tensor,
    static_indptr: torch.Tensor,
    topk_indices: torch.Tensor,
    num_queries: int,
    topk: int,
) -> None:
    """Copy ``topk_indices`` into the live prefix of the graph-owned index stream.

    ``static_indptr`` is the pre-filled ``[0, topk, 2*topk, ...]`` stream and is
    left untouched.
    """
    if not static_indices.is_contiguous() or not static_indptr.is_contiguous():
        raise ValueError("GLM-5.3 MXFP4 static decode buffers must be contiguous")
    if static_indices.dtype != torch.int32 or static_indptr.dtype != torch.int32:
        raise TypeError("GLM-5.3 MXFP4 static decode buffers must use torch.int32")
    live = num_queries * topk
    if static_indices.shape[0] < live:
        raise ValueError(
            "GLM-5.3 MXFP4 static decode index buffer is too small for the batch"
        )
    if topk_indices.shape[0] != num_queries or topk_indices.shape[1] != topk:
        raise ValueError(
            "GLM-5.3 MXFP4 decode expects ["
            + str(num_queries)
            + ", "
            + str(topk)
            + "] topk_indices, "
            "got " + str(list(topk_indices.shape))
        )
    if not topk_indices.is_contiguous():
        raise ValueError(
            "GLM-5.3 MXFP4 graph-safe decode requires contiguous topk_indices;"
            " the non-contiguous reshape path would allocate inside capture."
        )
    static_indices[:live].copy_(topk_indices.view(-1))


def glm53_mxfp4_require_plain_mode(forward_mode: Any, *, phase: str) -> None:
    """Decode admits decode/idle; prefill admits extend, target verify and draft
    extend v2. Every other mode raises instead of falling back to FP8."""
    if forward_mode is None:
        raise RuntimeError(f"GLM-5.3 MXFP4 {phase} requires a real forward mode")
    if phase == "decode":
        accepted = forward_mode.is_decode_or_idle()
    elif phase in ("prefill", "extend"):
        accepted = (
            forward_mode.is_extend_without_speculative()
            or forward_mode.is_target_verify()
            or forward_mode.is_draft_extend_v2()
        )
    else:
        accepted = False
    if not accepted:
        raise NotImplementedError(
            "GLM-5.3 MXFP4 "
            + phase
            + " supports only "
            + (
                "plain decode/idle"
                if phase == "decode"
                else "plain extend, target-verify, and draft-extend-v2"
            )
            + "; got mode "
            + repr(forward_mode)
        )


def _owned_out(
    q_nope: torch.Tensor, out: torch.Tensor | None, *, phase: str
) -> torch.Tensor:
    from sglang.kernels.ops.attention.dsa.mxfp4_glm53_validate import validate_out

    validate_out(q_nope, out, phase=phase)
    if out is not None:
        return out
    if q_nope.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "GLM-5.3 MXFP4 "
            + phase
            + " requires a caller-owned pointer-stable out workspace during "
            "CUDA/HIP graph capture. Refusing to allocate output inside the "
            "captured stream."
        )
    return torch.empty_like(q_nope)


def glm53_mxfp4_decode(
    kv_cache: torch.Tensor,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor | None = None,
    capture_safe: bool = False,
) -> torch.Tensor:
    """Decode attention (target decode and NextN draft decode) over the ``mxfp4_ds_mla`` cache.

    ``kv_indices`` is a flat stream of at least ``tokens * topk`` physical slots
    with the uniform ``[0, topk, 2*topk, ...]`` indptr.
    """
    from sglang.kernels.ops.attention.dsa.mxfp4_glm53_hip import (
        glm53_mxfp4_sparse_mla,
        select_glm53_mxfp4_hip_plan,
    )
    from sglang.kernels.ops.attention.dsa.mxfp4_glm53_validate import (
        GLM53_TOPK,
        require_gfx950_rocm,
        split_kv_cache,
        validate_decode_inputs,
    )

    validate_decode_inputs(
        q_nope=q_nope,
        q_rope=q_rope,
        kv_cache=kv_cache,
        kv_indices=kv_indices,
        kv_indptr=kv_indptr,
        attn_sink=attn_sink,
        softmax_scale=softmax_scale,
        capture_safe=capture_safe,
    )
    require_gfx950_rocm(q_nope.device, phase="decode")
    out = _owned_out(q_nope, out, phase="decode")
    n = q_nope.shape[0]
    return glm53_mxfp4_sparse_mla(
        q_nope,
        q_rope,
        *split_kv_cache(kv_cache),
        kv_indices[: n * GLM53_TOPK].view(n, GLM53_TOPK),
        out=out,
        softmax_scale=float(softmax_scale),
        role="decode",
        sink=attn_sink,
        plan=select_glm53_mxfp4_hip_plan(n, GLM53_TOPK, "decode"),
    )


def glm53_mxfp4_prefill(
    kv_cache: torch.Tensor,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extend attention over the ``mxfp4_ds_mla`` cache: prefill, target verify and draft extend.

    ``indices`` is the int32 ``[seq, 1, topk]`` physical slot table. When ``out``
    is caller-owned, CUDA/HIP graph capture is allowed because replay reuses the
    same data pointer; without it the call fails closed during capture.
    Returns ``[1, seq, heads, 512]``.
    """
    from sglang.kernels.ops.attention.dsa.mxfp4_glm53_hip import (
        glm53_mxfp4_sparse_mla,
        select_glm53_mxfp4_hip_plan,
    )
    from sglang.kernels.ops.attention.dsa.mxfp4_glm53_validate import (
        require_gfx950_rocm,
        split_kv_cache,
        validate_prefill_inputs,
    )

    if indices.ndim != 3 or indices.shape[1] != 1:
        raise ValueError("GLM-5.3 MXFP4 prefill expects [seq, 1, topk] indices")
    indices = indices[:, 0]
    validate_prefill_inputs(
        q_nope=q_nope,
        q_rope=q_rope,
        kv_cache=kv_cache,
        indices=indices,
        sm_scale=float(softmax_scale),
    )
    require_gfx950_rocm(q_nope.device, phase="prefill")
    out = _owned_out(q_nope, out, phase="prefill")
    n, topk = indices.shape
    glm53_mxfp4_sparse_mla(
        q_nope,
        q_rope,
        *split_kv_cache(kv_cache),
        indices,
        out=out,
        softmax_scale=float(softmax_scale),
        role="prefill",
        plan=select_glm53_mxfp4_hip_plan(n, topk, "prefill"),
    )
    return out.unsqueeze(0)
