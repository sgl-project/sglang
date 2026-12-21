import torch

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.srt.utils import is_cuda

_is_cuda = is_cuda()

if _is_cuda:
    from sglang.kernels.ops.attention.concat_mla import concat_mla_absorb_q

import os as _os

import triton
import triton.language as tl

# SGLANG_ROPEQUANT_IMPL = flashinfer (default) | triton | shadow
# triton: Triton rewrite of flashinfer.rope.mla_rope_quantize_fp8 (interleave RoPE, nope 512, rope 64), bitwise-equal FP8 output, ~1.8x faster
# shadow: serve flashinfer, compare the Triton result on the same inputs (torch.equal on the FP8 bytes), log mismatches and every 200th call
_ROPEQUANT_STATS = {"calls": 0, "bad": 0}


@triton.jit
def _mla_rq_kernel(
    nope,
    rope,
    cache,
    pos,
    o_nope,
    o_rope,
    s_n_t,
    s_n_h,
    s_r_t,
    s_r_h,
    s_on_t,
    s_on_h,
    s_or_t,
    s_or_h,
    H,
    scale,
    HB: tl.constexpr,
    NOPE: tl.constexpr,
    ROPE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * HB + tl.arange(0, HB)
    hm = h < H
    d = tl.arange(0, NOPE)
    xn = tl.load(
        nope + t * s_n_t + h[:, None] * s_n_h + d[None, :], mask=hm[:, None], other=0.0
    ).to(tl.float32)
    tl.store(
        o_nope + t * s_on_t + h[:, None] * s_on_h + d[None, :],
        (xn * scale).to(tl.float8e4nv),
        mask=hm[:, None],
    )
    p = tl.arange(0, ROPE // 2)
    j = tl.arange(0, 2)
    x = tl.load(
        rope
        + t * s_r_t
        + h[:, None, None] * s_r_h
        + p[None, :, None] * 2
        + j[None, None, :],
        mask=hm[:, None, None],
        other=0.0,
    ).to(tl.float32)
    x0, x1 = tl.split(x)
    pp = tl.load(pos + t).to(tl.int64)
    c = tl.load(cache + pp * ROPE + p)[None, :]
    s = tl.load(cache + pp * ROPE + ROPE // 2 + p)[None, :]
    # fma(x, cos, y*sin): matches the flashinfer kernel's nvcc contraction bit for bit (tested against variants without it)
    o0 = tl.fma(x0, c, (-x1) * s)
    o1 = tl.fma(x1, c, x0 * s)
    o = tl.reshape(tl.join(o0 * scale, o1 * scale), [HB, ROPE])
    r = tl.arange(0, ROPE)
    tl.store(
        o_rope + t * s_or_t + h[:, None] * s_or_h + r[None, :],
        o.to(tl.float8e4nv),
        mask=hm[:, None],
    )


def _rope_quant_triton(
    q_nope,
    q_rope,
    k_nope,
    k_rope,
    cache,
    pos,
    q_out,
    k_nope_out,
    k_rope_out,
    HB=32,
    nw=4,
):
    T, H = q_nope.shape[0], q_nope.shape[1]
    qn_o, qr_o = q_out[..., :512], q_out[..., 512:]
    _mla_rq_kernel[(T, triton.cdiv(H, HB))](
        q_nope,
        q_rope,
        cache,
        pos,
        qn_o,
        qr_o,
        q_nope.stride(0),
        q_nope.stride(1),
        q_rope.stride(0),
        q_rope.stride(1),
        qn_o.stride(0),
        qn_o.stride(1),
        qr_o.stride(0),
        qr_o.stride(1),
        H,
        1.0,
        HB=HB,
        NOPE=512,
        ROPE=64,
        num_warps=nw,
    )
    _mla_rq_kernel[(T, 1)](
        k_nope,
        k_rope,
        cache,
        pos,
        k_nope_out,
        k_rope_out,
        k_nope.stride(0),
        0,
        k_rope.stride(0),
        0,
        k_nope_out.stride(0),
        0,
        k_rope_out.stride(0),
        0,
        1,
        1.0,
        HB=1,
        NOPE=512,
        ROPE=64,
        num_warps=1,
    )


# When num_kv_heads=1, we have tensors with degenerate strides,
# For example, as below, where we have stride[-3] == stride[-2]:
# - shape: [num_pages, 1, 64, 128]
# - stride: [8192, 128, 128, 1]
# This will cause TMA desc validation fail in flashinfer (trtllm-mha backend).
#
# See: https://github.com/flashinfer-ai/flashinfer/issues/2232
def canonicalize_stride(tensor: torch.Tensor) -> torch.Tensor:
    """Give each size-1 dim whose stride collides with the next dim's a
    canonical stride; every other stride is kept, so a non-contiguous KV view
    keeps its addressing.

    Example: shape ``[num_pages, 1, 64, 128]`` with stride
    ``[8192, 128, 128, 1]`` becomes stride ``[8192, 8192, 128, 1]``.
    """
    sizes = tensor.size()
    strides = list(tensor.stride())
    new_strides = list(strides)
    for i in range(tensor.dim() - 2, -1, -1):
        if sizes[i] == 1 and strides[i] == strides[i + 1]:
            new_strides[i] = new_strides[i + 1] * sizes[i + 1]
    if new_strides == strides:
        return tensor
    return tensor.as_strided(sizes, new_strides)


def mla_quantize_and_rope_for_fp8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    pos_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import flashinfer.rope

    """Quantize and apply RoPE for FP8 attention path.

        This function handles the FP8 quantization and RoPE application for MLA attention.
        It takes separate query/key nope and rope components, applies RoPE to the rope parts,
        quantizes all components to FP8, and merges the query components into a single tensor.

        Args:
            q_nope: Query no-position-encoding component [seq_len, num_heads, kv_lora_rank]
                - expected dtype: torch.bfloat16
            q_rope: Query RoPE component [seq_len, num_heads, qk_rope_head_dim]
                - expected dtype: torch.bfloat16
            k_nope: Key no-position-encoding component [seq_len, num_heads, kv_lora_rank]
                - expected dtype: torch.bfloat16
            k_rope: Key RoPE component [seq_len, num_heads, qk_rope_head_dim]
                - expected dtype: torch.bfloat16
            pos_ids: Position indices for each token
                - expected dtype: torch.int64 or torch.int32
            cos_sin_cache: Precomputed cosine/sine cache for RoPE
                - expected dtype: matches q_/k_ input dtype (torch.bfloat16)
            is_neox: Whether to use NeoX-style RoPE (interleaved) or GPT-style (half rotation)
            kv_lora_rank: Dimension of the no-position-encoding component
            qk_rope_head_dim: Dimension of the RoPE component

        Returns:
            tuple: (merged_q_out, k_nope_out, k_rope_out) quantized to FP8
                - merged_q_out: [seq_len, num_heads, kv_lora_rank + qk_rope_head_dim], dtype=torch.float8_e4m3fn
                - k_nope_out:   [seq_len, num_heads, kv_lora_rank], dtype=torch.float8_e4m3fn
                - k_rope_out:   [seq_len, num_heads, qk_rope_head_dim], dtype=torch.float8_e4m3fn
        """
    attn_dtype = torch.float8_e4m3fn
    q_len, num_heads = q_rope.shape[0], q_rope.shape[1]

    # Allocate output tensors with FP8 dtype
    # Query output will contain merged nope + rope components
    q_out = q_rope.new_empty(
        q_len,
        num_heads,
        kv_lora_rank + qk_rope_head_dim,
        dtype=attn_dtype,
    )

    # Key outputs maintain original shapes but with FP8 dtype
    k_rope_out = k_rope.new_empty(k_rope.shape, dtype=attn_dtype)
    k_nope_out = k_nope.new_empty(k_nope.shape, dtype=attn_dtype)

    def _flashinfer_call(q_o, kn_o, kr_o):
        flashinfer.rope.mla_rope_quantize_fp8(
            q_rope=q_rope,
            k_rope=k_rope,
            q_nope=q_nope,
            k_nope=k_nope,
            cos_sin_cache=cos_sin_cache,
            pos_ids=pos_ids,
            is_neox=is_neox,
            quantize_dtype=attn_dtype,
            q_rope_out=q_o[..., kv_lora_rank:],
            k_rope_out=kr_o,
            q_nope_out=q_o[..., :kv_lora_rank],
            k_nope_out=kn_o,
            quant_scale_q=1.0,
            quant_scale_kv=1.0,
            enable_pdl=is_arch_support_pdl(),
        )

    impl = _os.environ.get("SGLANG_ROPEQUANT_IMPL", "flashinfer")
    triton_ok = (
        impl != "flashinfer"
        and not is_neox
        and kv_lora_rank == 512
        and qk_rope_head_dim == 64
        and q_nope.dim() == 3
        and q_rope.dim() == 3
        and cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.is_contiguous()
        and cos_sin_cache.shape[-1] == 64
        and q_nope.stride(-1) == 1
        and q_rope.stride(-1) == 1
        and k_nope.dim() == 2
        and k_rope.dim() == 2
        and k_nope.stride(-1) == 1
        and k_rope.stride(-1) == 1
        and not torch.cuda.is_current_stream_capturing()
    )
    if not triton_ok:
        _flashinfer_call(q_out, k_nope_out, k_rope_out)
    elif impl == "triton":
        _rope_quant_triton(
            q_nope,
            q_rope,
            k_nope,
            k_rope,
            cos_sin_cache,
            pos_ids,
            q_out,
            k_nope_out,
            k_rope_out,
        )
    else:
        _flashinfer_call(q_out, k_nope_out, k_rope_out)
        q2, kn2, kr2 = (
            torch.empty_like(q_out),
            torch.empty_like(k_nope_out),
            torch.empty_like(k_rope_out),
        )
        _rope_quant_triton(
            q_nope, q_rope, k_nope, k_rope, cos_sin_cache, pos_ids, q2, kn2, kr2
        )
        ok = all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in ((q_out, q2), (k_nope_out, kn2), (k_rope_out, kr2))
        )
        _ROPEQUANT_STATS["calls"] += 1
        _ROPEQUANT_STATS["bad"] += 0 if ok else 1
        if not ok or _ROPEQUANT_STATS["calls"] % 200 == 1:
            print(
                f"[rope_quant shadow] tokens={q_nope.shape[0]} equal={ok} "
                f"calls={_ROPEQUANT_STATS['calls']} bad={_ROPEQUANT_STATS['bad']}",
                flush=True,
            )

    return q_out, k_nope_out, k_rope_out


def mla_quantize_for_fp8_no_rope(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    attn_dtype = torch.float8_e4m3fn
    q_len, num_heads = q_rope.shape[:2]
    q_out = q_rope.new_empty(
        q_len,
        num_heads,
        kv_lora_rank + qk_rope_head_dim,
        dtype=attn_dtype,
    )
    q_out[..., :kv_lora_rank] = q_nope.to(attn_dtype)
    q_out[..., kv_lora_rank:] = q_rope.to(attn_dtype)
    return q_out, k_nope.to(attn_dtype), k_rope.to(attn_dtype)


def mla_quantize_without_rope_for_fp8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize MLA components to FP8 without applying rotary embeddings."""
    attn_dtype = torch.float8_e4m3fn
    q = concat_mla_absorb_q_general(q_nope, q_rope).to(attn_dtype)
    return q, k_nope.to(attn_dtype), k_rope.to(attn_dtype)


def concat_mla_absorb_q_general(q_nope, q_rope):
    if _is_cuda and q_nope.shape[-1] == 512 and q_rope.shape[-1] == 64:
        return concat_mla_absorb_q(q_nope, q_rope)
    else:
        return torch.cat([q_nope, q_rope], dim=-1)


def assert_buffer_fits(used: int, capacity: int, what: str, **context) -> None:
    """Safety guard: a preallocated cuda-graph buffer must hold the runtime write.

    The kv_indices / page_table scatter kernels bound writes only per-row, not
    against the destination buffer, so an undersized buffer silently overflows
    into the adjacent row. Fail fast on the host-known extent instead. All args
    are host ints, so this is always-on (no device sync, unlike async probes).
    """
    assert used <= capacity, f"{what}: used {used} > capacity {capacity}" + (
        f" ({', '.join(f'{k}={v}' for k, v in context.items())})" if context else ""
    )
