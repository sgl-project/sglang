# Copyright 2026 SGLang Team
#
# Adapted from https://github.com/gauravjain14/muse-okc-submissions
# (muse_moe_w4a16, commit 30a2bcfcee0f0f4b1a10043191a359c725c2f5e1, Apache-2.0);
# see python/sglang/kernels/jit/csrc/moe/sm90_mxfp4_w4a16/THIRD_PARTY_NOTICES.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Weight packer and expert-cap selector for SM90 W4A16 MXFP4 fused MoE.

Supports non-gated unary clamped-ReLU^2 (limit=16.0) MXFP4 (E2M1 weights with
per-32 UE8M0 scales) routed experts on Hopper (SM90 / H100 / H200).

Kernel sources: ``kernels/jit/csrc/moe/sm90_mxfp4_w4a16/``.
"""

from __future__ import annotations

import functools

import torch

_ENC_TABLE_CACHE: dict[torch.device, torch.Tensor] = {}


def _decoded(pair: int) -> int:
    """16 FP4 codes decoded by the register decoder from a stored 64-bit pair.

    Mirrors the in-register Hopper FP4-to-BF16 unpack sequence used by the
    SM90 MXFP4 W4A16 MoE kernels under ``csrc/moe/sm90_mxfp4_w4a16/``.
    """
    w0, w1 = pair & 0xFFFFFFFF, pair >> 32

    def rotl(x: int, n: int) -> int:
        return (x << n | x >> (32 - n)) & 0xFFFFFFFF

    f = (w0 >> 8 & 255) | (w1 & 255) << 8 | (w0 >> 24) << 16 | (w1 >> 16 & 255) << 24
    regs = (
        w0,
        (w0 << 2) ^ f,
        w0 << 6,
        rotl(w0, 12),
        w1,
        w1 << 4,
        rotl(w1, 10),
        rotl(w1, 14) ^ f,
    )
    codes = 0
    for n in range(16):
        o = regs[n // 2] >> 16 * (n % 2)
        codes |= ((o >> 6 & 7) | (o >> 15 & 1) << 3) << 4 * n
    return codes


def _signed64(v: int) -> int:
    return v - (v >> 63 << 64)


@functools.cache
def _code_encode_table_cpu() -> torch.Tensor:
    """GF(2) inverse lookup table ``enc[i, b]`` -> stored int64 word pair."""
    rows = [[_decoded(1 << k), 1 << k] for k in range(64)]
    for i in range(64):
        pivot = next(r for r in rows[i:] if r[0] >> i & 1)
        rows.remove(pivot)
        rows.insert(i, pivot)
        for r in rows:
            if r is not pivot and r[0] >> i & 1:
                r[0] ^= pivot[0]
                r[1] ^= pivot[1]
    byte = torch.arange(256, dtype=torch.int64)
    enc = torch.zeros(8, 256, dtype=torch.int64)
    for k, (_, pair) in enumerate(rows):
        enc[k // 8] ^= (byte >> (k % 8) & 1) * _signed64(pair)
    return enc


def _get_enc_table(device: torch.device) -> torch.Tensor:
    table = _ENC_TABLE_CACHE.get(device)
    if table is None:
        table = _code_encode_table_cpu().to(device=device)
        _ENC_TABLE_CACHE[device] = table
    return table


def select_expert_cap(num_local_experts: int) -> tuple[int, int]:
    """Return ``(expert_cap, max_chunk_m)`` tuned for SM90 228 KiB shared memory."""
    if num_local_experts <= 64:
        return 64, 1024
    if num_local_experts <= 128:
        return 128, 1024
    return 512, 512


def _pack_mxfp4_batch(
    *,
    packed_u8: torch.Tensor,
    sf_u8: torch.Tensor,
    enc: torch.Tensor,
    pi_inv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a batch of ``[B, R, K/2]`` MXFP4 weights + ``[B, R, K/32]`` UE8M0 scales.

    UE8M0 scales must be finite (``<= 254``; ``0xFF`` is NaN per the OCP MX spec).
    Per-expert shifts keep ``e_stored`` in ``[1, 254]`` and ``gs = 2^(126 - shift)``
    exact in FP32 for typical checkpoint exponent windows (nonzero spread ``<= 126``).
    """
    B, R, half_k = packed_u8.shape
    K = half_k * 2
    kc = K // 256
    r_blk = R // 256

    if pi_inv is not None:
        packed_u8 = (
            packed_u8.view(B, R // 64, 32, 2, half_k)[:, :, pi_inv]
            .reshape(B, R, half_k)
            .contiguous()
        )
        sf_u8 = (
            sf_u8.view(B, R // 64, 32, 2, -1)[:, :, pi_inv]
            .reshape(B, R, -1)
            .contiguous()
        )

    codes = torch.stack((packed_u8 & 15, packed_u8 >> 4), dim=-1).reshape(B, R, K)
    sf_i32 = sf_u8.to(torch.int32)
    max_e = sf_i32.amax(dim=(1, 2))
    if bool((max_e > 254).any()):
        raise ValueError("UE8M0 scale_u8 contains NaN exponent 0xFF (> 254)")
    shift = 254 - max_e  # [B]
    e_stored = (sf_i32 + shift.view(B, 1, 1)).clamp(min=1, max=254).to(torch.uint8)
    # Zero out FP4 codes wherever the original UE8M0 scale was 0 (subnormal/zero).
    zero_mask = (sf_u8 == 0).repeat_interleave(32, dim=2)
    codes = codes.masked_fill(zero_mask, 0)

    gs = torch.pow(2.0, (126 - shift).to(torch.float32)).contiguous()

    c = (
        codes.view(B, R // 16, 2, 8, kc, 4, 4, 4, 2, 2)
        .permute(0, 4, 1, 5, 3, 6, 7, 8, 2, 9)
        .reshape(B, -1, 16)
    )
    pairs = torch.zeros((c.shape[0], c.shape[1]), dtype=torch.int64, device=c.device)
    for i in range(8):
        byte_idx = (c[:, :, 2 * i] | (c[:, :, 2 * i + 1] << 4)).long()
        pairs ^= enc[i][byte_idx]
    del c

    # Deduplicated MXFP4 (per-32) UE8M0 scales: 2048 B per 256x256 block (128 B/RG).
    scales = (
        e_stored.reshape(B, R // 32, 2, 2, 8, kc, 4, 2)
        .permute(0, 5, 1, 4, 7, 2, 6, 3)
        .reshape(B, kc, r_blk, 2048)
        .contiguous()
    )
    packed_out = torch.cat(
        [pairs.view(torch.uint8).view(B, kc, r_blk, 32768), scales], dim=-1
    ).contiguous()
    return packed_out, gs


def pack_mxfp4_weights(
    *,
    weight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    batch_size: int = 16,
    permute_g1_slab: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``[E, R, K/2]`` uint8 MXFP4 weights + ``[E, R, K/32]`` UE8M0 scales."""
    if weight_u8.ndim != 3:
        raise ValueError(
            f"weight_u8 must be 3D [E, R, K/2], got shape={tuple(weight_u8.shape)}"
        )
    E, R, half_k = weight_u8.shape
    K = half_k * 2
    if R <= 0 or R % 256 != 0 or K <= 0 or K % 256 != 0:
        raise ValueError(f"R and K must be positive multiples of 256, got R={R}, K={K}")
    if scale_u8.shape != (E, R, K // 32):
        raise ValueError(
            f"scale_u8 shape mismatch: got {tuple(scale_u8.shape)}, "
            f"expected {(E, R, K // 32)}"
        )
    kc = K // 256
    r_blk = R // 256
    device = weight_u8.device
    enc = _get_enc_table(device)

    pi_inv = None
    if permute_g1_slab:
        s = torch.arange(32, device=device)
        wq, wa = s >> 2, s & 3
        pi = 16 * (wq & 1) + 4 * wa + (wq >> 1)
        pi_inv = torch.argsort(pi)

    packed = torch.empty((E, kc, r_blk, 34816), dtype=torch.uint8, device=device)
    gs = torch.empty((E,), dtype=torch.float32, device=device)
    for e0 in range(0, E, batch_size):
        e1 = min(e0 + batch_size, E)
        p_blk, g_blk = _pack_mxfp4_batch(
            packed_u8=weight_u8[e0:e1],
            sf_u8=scale_u8[e0:e1],
            enc=enc,
            pi_inv=pi_inv,
        )
        packed[e0:e1].copy_(p_blk)
        gs[e0:e1].copy_(g_blk)
    return packed, gs
