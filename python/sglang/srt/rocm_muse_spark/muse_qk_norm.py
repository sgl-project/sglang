"""Fused per-head RMSNorm for q and k (+ query scale) in one Triton launch.

Replaces, on ROCm decode/prefill:
    q = F.rms_norm(q.view(-1, D), (D,), None, eps).view_as(q).to(bf16) * scale_query_by
    k = F.rms_norm(k.view(-1, D), (D,), None, eps).view_as(k).to(bf16)
(5 kernels: two norms, two casts/copies of the split views, one scalar multiply) with a single
kernel. Rounding matches the eager path bit for bit: normed values are rounded to bf16 first and the
scale is applied to the rounded value (RNE), exactly like ``bf16_tensor * python_float``.

``fused_qk_norm_kv_store`` is the prefill form for the FP8 NHD KV pool (gfx1250 Muse Spark): the same per-token
norm + RoPE code, plus the FP8 K/V store of ``reshape_and_cache_flash``, the per-block |q| maxima that the
extend's per-tensor Q quantization needs (``muse_extend_gfx1250.quantize_q_fp8_from_partials``) and, on request,
the contiguous FP8 K/V copies the FlyDSL extend reads (``muse_extend_fly_gfx1250``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_pairs(x, cos, sin, H: tl.constexpr, D: tl.constexpr):
    bf = tl.bfloat16
    a, b = tl.split(tl.reshape(x.to(bf).to(tl.float32), (H, D // 2, 2)))
    ra = (a * cos).to(bf).to(tl.float32) - (b * sin).to(bf).to(tl.float32)
    rb = (b * cos).to(bf).to(tl.float32) + (a * sin).to(bf).to(tl.float32)
    return tl.reshape(tl.join(ra, rb), (H, D))


@triton.jit
def _qk_norm_kernel(
    Q,
    K,
    QO,
    KO,
    q_stride,
    k_stride,
    eps,
    q_scale,
    POS,
    COS_SIN,
    cos_sin_stride,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    t = tl.program_id(0)
    offs_q = tl.arange(0, HQ * D)
    q = tl.load(Q + t * q_stride + offs_q).to(tl.float32)
    q2 = tl.reshape(q, (HQ, D))
    rstd_q = tl.rsqrt(tl.sum(q2 * q2, axis=1) / D + eps)
    qn = (q2 * rstd_q[:, None]).to(tl.bfloat16).to(tl.float32) * q_scale
    offs_k = tl.arange(0, HK * D)
    k = tl.load(K + t * k_stride + offs_k).to(tl.float32)
    k2 = tl.reshape(k, (HK, D))
    rstd_k = tl.rsqrt(tl.sum(k2 * k2, axis=1) / D + eps)
    kn = k2 * rstd_k[:, None]
    if HAS_ROPE:
        # GPT-J (interleaved) rotary as the separate rotary kernel computes it: on the stored BF16 values, with the
        # fp32 cos | sin cache row held in BF16 and each product rounded to BF16 before the add.
        cs = COS_SIN + tl.load(POS + t) * cos_sin_stride + tl.arange(0, D // 2)
        cos = tl.load(cs).to(tl.bfloat16).to(tl.float32)[None, :]
        sin = tl.load(cs + D // 2).to(tl.bfloat16).to(tl.float32)[None, :]
        qn = _rope_pairs(qn, cos, sin, HQ, D)
        kn = _rope_pairs(kn, cos, sin, HK, D)
    tl.store(QO + t * (HQ * D) + offs_q, tl.reshape(qn, (HQ * D,)).to(tl.bfloat16))
    tl.store(KO + t * (HK * D) + offs_k, tl.reshape(kn, (HK * D,)).to(tl.bfloat16))


def qk_norm_supported(q: torch.Tensor, k: torch.Tensor, head_dim: int) -> bool:
    return (
        q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and q.dim() == 2
        and k.dim() == 2
        and q.stride(1) == 1
        and k.stride(1) == 1
        and q.shape[1] % head_dim == 0
        and k.shape[1] % head_dim == 0
        and (head_dim & (head_dim - 1)) == 0
        and q.shape[0] == k.shape[0]
    )


def fused_qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    head_dim: int,
    eps: float,
    q_scale: float,
    rope: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """q: [T, HQ*D] (any row stride, e.g. a split view of the qkv buffer), k: [T, HK*D]. Returns
    contiguous bf16 (normed_q * q_scale, normed_k). ``rope`` = (positions [T], fp32 cos | sin cache
    [positions, head_dim]) also applies the GPT-J rotary to both, as the separate rotary kernel would."""
    T = q.shape[0]
    qo = torch.empty(T, q.shape[1], dtype=torch.bfloat16, device=q.device)
    ko = torch.empty(T, k.shape[1], dtype=torch.bfloat16, device=k.device)
    if T == 0:
        return qo, ko
    _qk_norm_kernel[(T,)](
        q,
        k,
        qo,
        ko,
        q.stride(0),
        k.stride(0),
        float(eps),
        float(q_scale),
        rope[0] if rope is not None else None,
        rope[1] if rope is not None else None,
        rope[1].stride(0) if rope is not None else 0,
        HQ=q.shape[1] // head_dim,
        HK=k.shape[1] // head_dim,
        D=head_dim,
        HAS_ROPE=rope is not None,
        # gfx1250: one wave per token is faster than four at 8K-16K rows and ties at 128-512.
        num_warps=1,
    )
    return qo, ko


@triton.jit
def _qk_norm_kv_store_kernel(
    Q,
    K,
    V,
    QO,
    KO,
    KC,
    VC,
    LOC,
    MAP,
    KS,
    VS,
    PART,
    K8,
    V8,
    n_rows,
    q_stride,
    k_stride,
    v_stride,
    eps,
    q_scale,
    POS,
    COS_SIN,
    cos_sin_stride,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_MAP: tl.constexpr,
    HAS_COPIES: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Tokens [pid * BLOCK_T, +BLOCK_T), each handled exactly as _qk_norm_kernel handles its one token (same loads,
    # reshapes and reductions, so the same roundings), then: FP8 K/V into the cache slot of the token
    # (reshape_and_cache_flash's ``value / scale`` then the store's downcast; slot -> SWA table -> store as
    # qk_norm_rope_cache._muse_qk_rope_cache does it per head) and the block's |q| maximum of the stored BF16 Q
    # into PART[pid]. HAS_COPIES: the same FP8 K/V also into the contiguous [T, HK * D] copies K8 / V8 (every
    # token, slot or not), the operands of the FlyDSL extend kernel.
    pid = tl.program_id(0)
    offs_q = tl.arange(0, HQ * D)
    offs_k = tl.arange(0, HK * D)
    amax = tl.zeros([1], dtype=tl.float32)
    for i in tl.static_range(BLOCK_T):
        t = pid * BLOCK_T + i
        if t < n_rows:
            t64 = t.to(tl.int64)
            q = tl.load(Q + t64 * q_stride + offs_q).to(tl.float32)
            q2 = tl.reshape(q, (HQ, D))
            rstd_q = tl.rsqrt(tl.sum(q2 * q2, axis=1) / D + eps)
            qn = (q2 * rstd_q[:, None]).to(tl.bfloat16).to(tl.float32) * q_scale
            k = tl.load(K + t64 * k_stride + offs_k).to(tl.float32)
            k2 = tl.reshape(k, (HK, D))
            rstd_k = tl.rsqrt(tl.sum(k2 * k2, axis=1) / D + eps)
            kn = k2 * rstd_k[:, None]
            if HAS_ROPE:
                pos = tl.load(POS + t64)
                cs = COS_SIN + pos * cos_sin_stride + tl.arange(0, D // 2)
                cos = tl.load(cs).to(tl.bfloat16).to(tl.float32)[None, :]
                sin = tl.load(cs + D // 2).to(tl.bfloat16).to(tl.float32)[None, :]
                qn = _rope_pairs(qn, cos, sin, HQ, D)
                kn = _rope_pairs(kn, cos, sin, HK, D)
            qo = tl.reshape(qn, (HQ * D,)).to(tl.bfloat16)
            ko = tl.reshape(kn, (HK * D,)).to(tl.bfloat16)
            tl.store(QO + t64 * (HQ * D) + offs_q, qo)
            tl.store(KO + t64 * (HK * D) + offs_k, ko)
            amax = tl.maximum(amax, tl.max(tl.abs(qo.to(tl.float32)), axis=0))
            slot = tl.load(LOC + t64).to(tl.int64)
            if HAS_COPIES:
                v = tl.load(V + t64 * v_stride + offs_k)
                # reshape_and_cache_flash: BF16 value / fp32 scale in fp32, downcast to FP8 (the store's rounding).
                k8 = (ko / tl.load(KS)).to(K8.dtype.element_ty)
                v8 = (v / tl.load(VS)).to(V8.dtype.element_ty)
                tl.store(K8 + t64 * (HK * D) + offs_k, k8)
                tl.store(V8 + t64 * (HK * D) + offs_k, v8)
                if slot >= 0:
                    if HAS_MAP:
                        slot = tl.load(MAP + slot).to(tl.int64)
                    if slot >= 0:
                        dst = slot * (HK * D) + offs_k
                        tl.store(KC + dst, k8)
                        tl.store(VC + dst, v8)
            elif slot >= 0:
                if HAS_MAP:
                    slot = tl.load(MAP + slot).to(tl.int64)
                if slot >= 0:
                    v = tl.load(V + t64 * v_stride + offs_k)
                    # reshape_and_cache_flash: BF16 value / fp32 scale in fp32, downcast to FP8 by the store.
                    k_value = ko / tl.load(KS)
                    v_value = v / tl.load(VS)
                    dst = slot * (HK * D) + offs_k
                    tl.store(KC + dst, k_value)
                    tl.store(VC + dst, v_value)
    tl.store(PART + pid + tl.arange(0, 1), amax)


def fused_qk_norm_kv_store(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    head_dim: int,
    eps: float,
    q_scale: float,
    rope: tuple[torch.Tensor, torch.Tensor] | None,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    locations: torch.Tensor,
    swa_mapping: torch.Tensor | None,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    block_tokens: int = 8,
    fp8_copies: bool = False,
):
    """``fused_qk_norm`` (same bytes) that also stores this step's K/V as FP8 into the NHD cache ``k_cache`` /
    ``v_cache`` [slots, HK, D] (contiguous; ``locations`` [T] slot per token, through ``swa_mapping`` when given,
    negative slots skipped, ``value / scale`` rounding of ``reshape_and_cache_flash``) and returns
    (normed_q * q_scale, normed_k, |q| maxima [cdiv(T, block_tokens)] fp32 of the returned BF16 q, one per token
    block, FP8 copies) for ``quantize_q_fp8_from_partials``. ``fp8_copies``: the FP8 copies are
    (k8, v8) [T, HK * D], every token's stored bytes in token order, for the FlyDSL extend kernel
    (``muse_extend_attention_fly_gfx1250``); else None. ``v`` [T, HK*D] may be a strided view like ``q`` and ``k``."""
    T = q.shape[0]
    qo = torch.empty(T, q.shape[1], dtype=torch.bfloat16, device=q.device)
    ko = torch.empty(T, k.shape[1], dtype=torch.bfloat16, device=k.device)
    n_part = triton.cdiv(T, block_tokens)
    # every program stores its slot, so no fill (quantize_q_fp8's atomic needs one)
    partials = torch.empty(n_part, dtype=torch.float32, device=q.device)
    copies = None
    if fp8_copies:
        copies = (
            torch.empty(T, k.shape[1], dtype=k_cache.dtype, device=k.device),
            torch.empty(T, k.shape[1], dtype=v_cache.dtype, device=k.device),
        )
    if T == 0:
        return qo, ko, partials, copies
    assert v.shape == k.shape and v.stride(1) == 1
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    assert k_cache.is_contiguous() and v_cache.is_contiguous()
    assert k.shape[1] in (k_cache.shape[-1], k_cache.shape[-1] * k_cache.shape[-2])
    assert locations.shape[0] == T
    _qk_norm_kv_store_kernel[(n_part,)](
        q,
        k,
        v,
        qo,
        ko,
        k_cache,
        v_cache,
        locations,
        swa_mapping,
        k_scale,
        v_scale,
        partials,
        copies[0] if copies is not None else None,
        copies[1] if copies is not None else None,
        T,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        float(eps),
        float(q_scale),
        rope[0] if rope is not None else None,
        rope[1] if rope is not None else None,
        rope[1].stride(0) if rope is not None else 0,
        HQ=q.shape[1] // head_dim,
        HK=k.shape[1] // head_dim,
        D=head_dim,
        HAS_ROPE=rope is not None,
        HAS_MAP=swa_mapping is not None,
        HAS_COPIES=copies is not None,
        BLOCK_T=block_tokens,
        # one wave per program as fused_qk_norm; the tokens of a block are unrolled for the loads to overlap
        num_warps=1,
    )
    return qo, ko, partials, copies
