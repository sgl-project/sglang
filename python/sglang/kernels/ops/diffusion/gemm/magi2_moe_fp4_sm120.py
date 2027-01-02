# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Base on SM120. Stream one 256-expert head from host memory at a time."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.gemm.magi2_moe_fp4_blackwell import (
    MAGI2_SWIGLU7_ALPHA,
    MAGI2_SWIGLU7_BETA,
    MAGI2_SWIGLU7_LIMIT,
    Magi2BlackwellFp4Experts,
    _exact_fp4_weight_quant_scope,
    _pack_projection,
)
from sglang.kernels.ops.diffusion.routing.magi2_route_triton import _head_expert_ranks


@triton.jit
def _unpack_kernel(Q, S, A, Y, M: tl.constexpr, K: tl.constexpr, GATE: tl.constexpr):
    # Each E4M3 scale covers 16 E2M1 elements in a 128 x 4 scale tile.
    b = tl.program_id(0) * 256 + tl.arange(0, 256)
    row, col = b // (K // 16), b % (K // 16)
    offset = (
        (row // 128) * (128 * K // 16)
        + col // 4 * 512
        + row % 32 * 16
        + (row // 32) % 4 * 4
        + col % 4
    )
    scale = tl.load(S + offset).to(tl.float32) * tl.load(A + row // M)
    byte = tl.load(Q + 8 * b[:, None] + tl.arange(0, 8)[None, :])
    code = tl.reshape(tl.join(byte >> 4, byte & 15), (256, 16)).to(tl.int32)
    mag = code & 7
    bits = tl.where(mag == 0, 0, 16128 + tl.where(mag == 1, 0, mag * 64))
    v = ((code & 8) * 4096 + bits).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    if GATE:
        # Base BF16 GEMM consumes alternating gate/up rows.
        row = row // M * M + row % (M // 2) * 2 + (row % M) // (M // 2)
    dst = row * (K // 16) + col
    tl.store(
        Y + 16 * dst[:, None] + tl.arange(0, 16)[None, :],
        v.to(tl.float32) * scale[:, None],
    )


def _bf16(q, sf, alpha, *, gate):
    e, m, k2 = q.shape
    y = torch.empty((e, m, 2 * k2), dtype=torch.bfloat16, device=q.device)
    _unpack_kernel[(y.numel() // 4096,)](q, sf, alpha, y, m, 2 * k2, gate)
    return y


@triton.jit
def _swap_kernel(Q, Y, HALF: tl.constexpr):
    # B12x expects low nibble first and contiguous [up | gate] halves.
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    b = tl.load(Q + (i ^ HALF)).to(tl.uint32)
    tl.store(Y + i, (b << 4) | (b >> 4))


def _b12x(q, sf, alpha, *, gate):
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

    e, m, k2 = q.shape
    data = torch.empty_like(q)
    _swap_kernel[(q.numel() // 1024,)](q, data, m * k2 // 2 if gate else 0)
    sf = sf.view(torch.uint8)
    if gate:
        sf = sf.roll(m // 2, dims=1)
    layout = convert_sf_to_mma_layout(
        sf.view(e * m, k2 // 8), m=m, k=2 * k2, num_groups=e, sf_vec_size=16
    )
    return data, layout, alpha


@functools.lru_cache(maxsize=1)
def _wrapper(stream, max_tokens):
    from flashinfer.fused_moe.cute_dsl import B12xMoEWrapper

    return B12xMoEWrapper(
        256,
        8,
        512,
        2048,
        max_num_tokens=max_tokens,
        activation="swigluoai_uninterleave",
        swiglu_alpha=MAGI2_SWIGLU7_ALPHA,
        swiglu_beta=MAGI2_SWIGLU7_BETA,
        swiglu_limit=MAGI2_SWIGLU7_LIMIT,
        quant_mode="nvfp4",
    )


class Magi2Sm120Experts(torch.nn.Module):
    """Keep checkpoint tensors off the module's device even with a resident DiT."""

    w4a16_early_steps = 2

    def __init__(self, packed):
        super().__init__()
        # The file-backed tensors outlive safe_open. Registering them as buffers
        # would move 243 GiB onto a single GPU during component activation.
        self.host = packed

    @staticmethod
    def pack_host(weight, device):
        """Quantize native [gate | up] or down rows without a full BF16 layer on GPU."""
        e, m, k = weight.shape
        q = torch.empty((e, m, k // 2), dtype=torch.uint8, device="cpu")
        sf = torch.empty((e, m, k // 16), dtype=torch.float8_e4m3fn, device="cpu")
        alpha = torch.empty(e, dtype=torch.float32, device="cpu")
        with _exact_fp4_weight_quant_scope():
            for start in range(0, e, 256):
                sl = slice(start, start + 256)
                codes, scales, a = _pack_projection(
                    weight[sl].to(device), gate_up=False
                )
                # Preserve the same host layout as the prequantized checkpoint.
                q[sl].copy_((codes << 4) | (codes >> 4))
                sf[sl].view(torch.uint8).copy_(scales.view_as(sf[sl]))
                alpha[sl].copy_(a)
        return q, sf, alpha

    def forward(
        self,
        x,
        ids,
        weights,
        *,
        early_step,
        nonvideo_tail_start,
        nonvideo_tail_ranges,
        packed=None,
        take_head=None,
    ):
        from sglang.kernels.ops.diffusion import magi2_moe_bf16_ranked

        n, heads, dim = x.shape
        if not n:
            return torch.empty_like(x).flatten(0, 1)
        if (dim, ids.shape) != (512, (heads, n, 8)) or self.host[0].shape != (
            heads * 256,
            4096,
            256,
        ):
            raise ValueError(
                "SM120 requires MAGI-2 Base heads with 256 experts and top-8 routing"
            )
        protected = (
            ((0, n),)
            if early_step
            else Magi2BlackwellFp4Experts._normalize_nonvideo_ranges(
                n, nonvideo_tail_start, nonvideo_tail_ranges
            )
        )
        spans = []
        prev = 0
        for lo, hi in protected:
            if prev < lo:
                spans.append((slice(prev, lo), None))
            # Base IDs are already sorted. A16 scatter positions restart in each span.
            sl = slice(lo, hi)
            spans.append((sl, _head_expert_ranks(ids[:, sl], 256)))
            prev = hi
        if prev < n:
            spans.append((slice(prev, n), None))

        # FlashInfer 0.7.1 reads both FC1 scales' version counters, which
        # inference tensors lack. Keep distinct live slices for all heads so
        # its pointer-keyed scale cache cannot reuse the previous head's alpha.
        q1_host, s1_host, a1_host, q2_host, s2_host, a2_host = packed or self.host
        with torch.inference_mode(False), torch.no_grad():
            alpha1 = a1_host.to(x.device, non_blocking=True)
            alpha2 = a2_host.to(x.device, non_blocking=True)
            input_scale = torch.ones_like(alpha1)

        out = torch.empty_like(x)
        for h in range(heads):
            rows = slice(h * 256, (h + 1) * 256)
            if take_head is not None:
                q1, s1, q2, s2 = take_head(h)
                bank = (q1, s1, alpha1[rows], q2, s2, alpha2[rows])
            else:
                bank = (
                    q1_host[rows].to(x.device, non_blocking=True),
                    s1_host[rows].to(x.device, non_blocking=True),
                    alpha1[rows],
                    q2_host[rows].to(x.device, non_blocking=True),
                    s2_host[rows].to(x.device, non_blocking=True),
                    alpha2[rows],
                )
            a4 = a16 = None
            for sl, ranked in spans:
                tokens = x[sl, h].contiguous()
                local, scales = ids[h, sl], weights[h, sl]
                if ranked is not None:
                    ranks, counts = ranked
                    if a16 is None:
                        a16 = _bf16(*bank[:3], gate=True), _bf16(*bank[3:], gate=False)
                    y = magi2_moe_bf16_ranked(
                        tokens,
                        local,
                        ranks[h],
                        counts[h],
                        scales,
                        *a16,
                        MAGI2_SWIGLU7_ALPHA,
                        MAGI2_SWIGLU7_LIMIT,
                        base_mode=True,
                        round_gu_bf16=True,
                        exact_small=False,
                    )
                else:
                    if a4 is None:
                        q1, s1, a1 = _b12x(*bank[:3], gate=True)
                        q2, s2, a2 = _b12x(*bank[3:], gate=False)
                        # SwiGLU7 is bounded by 56, so the FC2 scale is 56 / 2688.
                        a4 = dict(
                            w1_weight=q1,
                            w1_weight_sf=s1,
                            w1_alpha=a1,
                            w2_weight=q2,
                            w2_weight_sf=s2,
                            w2_alpha=a2 / 48,
                            input_global_scale=input_scale[rows],
                            fc2_input_scale=torch.full_like(a2, 1 / 48),
                        )
                    y = _wrapper(torch.cuda.current_stream(x.device), n).run(
                        x=tokens,
                        token_selected_experts=local,
                        token_final_scales=scales,
                        **a4,
                    )
                out[sl, h].copy_(y)
            del bank, a4, a16
        return out.flatten(0, 1)
