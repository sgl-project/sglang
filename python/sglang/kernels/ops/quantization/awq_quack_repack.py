"""AWQ int4 checkpoint tensors -> quack ``gemm_w4a16`` int4awq weights (format conversion).

quack's int4awq strip holds a bf16 scale and a bf16 bias per row and 64-wide k-tile,
so the result takes 1.083x the bytes of the AWQ checkpoint (group 128).
"""

from __future__ import annotations

import torch

# Nibble i of an AWQ int32 holds column _AWQ_ORDER[i].
_AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
# Output rows repacked per step. quack's repack widens its input ~20x, so a whole
# 32B gate_up at once peaks at ~2.5 GB; 1024 rows keep it near 20 * 1024 * K / 2 bytes.
_CHUNK_N = 1024


def _awq_unpack_t(packed: torch.Tensor) -> torch.Tensor:
    """(R, C/8) int32 AWQ -> (C, R) uint8 values."""
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    nib = (packed.unsqueeze(-1) >> shifts) & 0xF
    q = torch.empty_like(nib)
    q[..., list(_AWQ_ORDER)] = nib
    return q.reshape(packed.shape[0], -1).to(torch.uint8).t()


def _repack_rows(
    qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from quack.gemm_w4 import prepare_w4_weight

    q = _awq_unpack_t(qweight)  # (N, K)
    return prepare_w4_weight(
        (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(),
        (scales.t().contiguous(), _awq_unpack_t(qzeros).contiguous()),
        wformat="int4awq",
    )


def awq_to_quack_w4a16(
    qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """AWQ (K, N/8) qweight, (G, N/8) qzeros, (G, N) bf16 scales -> quack int4awq (blob, sf)."""
    n = scales.shape[1]
    if n % _CHUNK_N != 0:  # quack pads N to 128 itself; one step
        return _repack_rows(qweight, qzeros, scales)
    # blob and strip are laid out per 64 output rows, so row chunks repack independently.
    blob = sf = None
    for c in range(0, n, _CHUNK_N):
        b, s = _repack_rows(
            qweight[:, c // 8 : (c + _CHUNK_N) // 8],
            qzeros[:, c // 8 : (c + _CHUNK_N) // 8],
            scales[:, c : c + _CHUNK_N],
        )
        if blob is None:
            blob = b.new_empty(n // 64, *b.shape[1:])
            sf = s.new_empty(n // 64, *s.shape[1:])
        blob[c // 64 : (c + _CHUNK_N) // 64] = b
        sf[c // 64 : (c + _CHUNK_N) // 64] = s
    return blob, sf
