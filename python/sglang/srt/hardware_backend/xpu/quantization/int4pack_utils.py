# SPDX-License-Identifier: Apache-2.0
"""Helpers for lowering GPTQ/AWQ int4 weights to the torch XPU int4pack layout."""

from __future__ import annotations

import torch

# AutoAWQ packs 8 nibbles per int32 in this interleaved order; reversing it
# recovers natural column order. Matches reverse_awq_pack_order used in
# moe_wna16.convert_awq_tensor and awq_triton.
AWQ_REVERSE_PACK_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]

# Group sizes accepted by _weight_int4pack_mm_with_scales_and_zeros on XPU.
SUPPORTED_GROUP_SIZES = (32, 64, 128, 256)


def pack_int4_to_uint8(q: torch.Tensor) -> torch.Tensor:
    """Pack an ``[N, K]`` tensor of codes ``q in [0, 15]`` into ``[N, K // 2]``.

    Low nibble holds even ``k``, high nibble holds odd ``k`` (torch int4pack B).
    """
    assert q.shape[-1] % 2 == 0, "K must be even to pack into int4 bytes"
    q = q.to(torch.uint8)
    low = q[..., 0::2]
    high = q[..., 1::2]
    return (low | (high << 4)).contiguous()


def unpack_awq_to_codes(packed: torch.Tensor, rows: int) -> torch.Tensor:
    """Deinterleave AWQ-packed int32 ``[rows, cols]`` into codes ``[rows, cols*8]``.

    Codes are in ``[0, 15]`` and restored to natural (non-interleaved) order.
    """
    t = packed.contiguous().view(torch.uint8)  # [rows, cols * 4]
    shifter = torch.tensor([0, 4], dtype=torch.uint8, device=t.device)
    t = (t[:, :, None] >> shifter) & 0xF  # [rows, cols * 4, 2]
    t = t.view(-1, 8)[:, AWQ_REVERSE_PACK_ORDER]  # undo interleave
    return t.reshape(rows, -1)  # [rows, cols * 8]


def _nibble_shifts(device: torch.device, bits: int = 4) -> torch.Tensor:
    return torch.arange(0, 32, bits, device=device, dtype=torch.int32)


def unpack_gptq_qweight(qweight: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """``[K // pf, N]`` int32 packed along K -> ``[K, N]`` codes, ``pf = 32 // bits``."""
    n = qweight.shape[1]
    shifts = _nibble_shifts(qweight.device, bits)  # [pf]
    # [K // pf, pf, N]; sub-index i selects k = row * pf + i
    codes = (qweight.unsqueeze(1) >> shifts.view(1, -1, 1)) & ((1 << bits) - 1)
    return codes.reshape(-1, n)  # [K, N]


def unpack_compressed_tensors_qweight(weight_packed: torch.Tensor) -> torch.Tensor:
    """``[N, K // 8]`` int32 packed along K -> ``[N, K]`` codes in ``[0, 15]``.

    ``pack_quantized`` uses natural nibble order, unlike AWQ's interleave.
    """
    n = weight_packed.shape[0]
    shifts = _nibble_shifts(weight_packed.device)  # [8]
    # [N, K // 8, 8]; sub-index i selects k = col * 8 + i
    codes = (weight_packed.unsqueeze(-1) >> shifts.view(1, 1, 8)) & 0xF
    return codes.reshape(n, -1)  # [N, K]


def unpack_gptq_qzeros(qzeros: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """``[K // gs, N // pf]`` int32 packed along N -> ``[K // gs, N]`` codes."""
    rows = qzeros.shape[0]
    shifts = _nibble_shifts(qzeros.device, bits)  # [pf]
    # [K // gs, N // pf, pf]; sub-index j selects n = col * pf + j
    codes = (qzeros.unsqueeze(-1) >> shifts.view(1, 1, -1)) & ((1 << bits) - 1)
    return codes.reshape(rows, -1)  # [K // gs, N]


def xpu_int4pack_mm(
    x: torch.Tensor,
    qweight_packed: torch.Tensor,
    group_size: int,
    scales: torch.Tensor,
    zero_points: torch.Tensor,
    out_features: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run XPU int4pack MM with leading-dim flatten / restore and bias."""
    out_shape = x.shape[:-1] + (out_features,)
    reshaped_x = x.reshape(-1, x.shape[-1]).contiguous()
    out = torch.ops.aten._weight_int4pack_mm_with_scales_and_zeros(
        reshaped_x, qweight_packed, group_size, scales, zero_points
    )
    if bias is not None:
        out = out + bias
    return out.reshape(out_shape)
