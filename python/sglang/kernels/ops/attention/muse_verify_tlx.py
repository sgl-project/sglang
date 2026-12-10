"""Muse Spark full-layer target verify on gfx950 with the vendored ``tlx.ops`` paged decode
(``sglang.kernels.ops.attention.tlx_paged_attn_decode``), the TLX side of ``SGLANG_ROCM_MUSE_VERIFY_TLX``.

Shape: 8 verify tokens per request, GQA 8, head_dim 64, FP8 e4m3 KV in the page-major token pool
``[pages, 16, kv_heads, 64]`` with per-tensor descales, BF16 Q and output; causal across the 8 query positions.
Two launches: split-KV partials, then the LSE merge into ``out``. The K and V bytes are dequantized to the MFMA type, so
the results are close to, not bitwise equal to, the exact-BF16 FlyDSL kernel (both within ~5e-5 of an FP32 reference).

The upstream plan takes the LDS pipeline for query_length 8; this module picks the direct-to-register K/V plan with
256-key tiles, 4 warps and ~512 split programs, which was best at 1x190K, 4x131K and 8x32K contexts (2 KV heads,
MI355X) and is within 0.80-1.20x of the FlyDSL kernel from 1 to 8 requests and 2K to 190K keys.
"""

import functools

import torch
import triton

from sglang.kernels.jit.utils.tlx_runtime import tlx_missing

QL = 8
GQA = 8
HEAD_DIM = 64
BLOCK_N = 256
TARGET_PROGRAMS = 512


def _kernels():
    from sglang.kernels.ops.attention import tlx_paged_attn_decode as gfx950_decode

    return gfx950_decode


@functools.cache
def available() -> bool:
    try:
        _kernels()
    except ImportError as e:
        # No TLX: the FlyDSL / Triton verify kernels stay in charge.
        if not tlx_missing(e):
            raise
        return False
    return True


def applies(q, k, v, block_table) -> bool:
    return (
        q.dim() == 3
        and q.shape[2] == HEAD_DIM
        and k.dim() == 4
        and k.shape[1] == 16
        and k.shape[3] == HEAD_DIM
        and q.shape[1] == GQA * k.shape[2]
        and k.dtype == v.dtype == torch.float8_e4m3fn
        and q.dtype == torch.bfloat16
        and block_table.dim() == 2
    )


@functools.lru_cache(maxsize=256)
def _plan(num_seqs, kv_heads, max_pages, page_size):
    progs = num_seqs * kv_heads
    tiles = triton.cdiv(max_pages * page_size, BLOCK_N)
    return max(
        1,
        min(256, triton.next_power_of_2(max(1, TARGET_PROGRAMS // progs)), tiles),
    )


@functools.cache
def _unit_descale(device) -> torch.Tensor:
    return torch.ones(1, dtype=torch.float32, device=device)


def muse_verify_tlx(
    q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale
):
    """``out[t, h] = attention`` for the ``num_seqs * 8`` verify tokens of ``q``; ``seqused_k`` holds each request's
    context length including its 8 verify tokens."""
    pa = _kernels()
    if block_table.dtype != torch.int32:
        block_table = block_table.to(torch.int32)
    kd = k_descale if k_descale is not None else _unit_descale(q.device)
    vd = v_descale if v_descale is not None else _unit_descale(q.device)
    num_seqs = q.shape[0] // QL
    splits = _plan(num_seqs, k.shape[2], block_table.shape[1], k.shape[1])
    config = pa.get_pa_decode_config(
        q,
        k,
        v,
        block_table,
        query_length=QL,
        kv_layout="NHD",
        direct_kv=True,
        kv_stages=1,
        block_n=BLOCK_N,
        num_warps=4,
        num_splits=splits,
    )
    workspace = pa.allocate_pa_decode_workspace(q, k, config)
    pa.pa_decode_tlx(
        out,
        q,
        k,
        v,
        seqused_k,
        block_table,
        softmax_scale,
        query_length=QL,
        workspace=workspace,
        config=config,
        kv_layout="NHD",
        k_descale=kd,
        v_descale=vd,
    )
    return out
