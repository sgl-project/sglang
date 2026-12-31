# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 GPTQ W4A16, asymmetric groups of 64 along the input dimension."""

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(Q, S, Z, Y, ROWS: tl.constexpr, K: tl.constexpr):
    # Packed codes are row-major, but scale and zero use [K / 64, rows].
    group = tl.program_id(0) * 32 + tl.arange(0, 32)
    offset = (group % (K // 64)) * ROWS + group // (K // 64)
    scale = tl.load(S + offset).to(tl.float32)
    zero = tl.load(Z + offset).to(tl.float32)
    byte = tl.load(Q + group[:, None] * 32 + tl.arange(0, 32)[None, :])
    code = tl.reshape(tl.join(byte & 15, byte >> 4), (32, 64))
    value = (code.to(tl.float32) - zero[:, None]) * scale[:, None]
    tl.store(Y + group[:, None] * 64 + tl.arange(0, 64)[None, :], value)


class Magi2GptqExperts(torch.nn.Module):
    """One head's worth of BF16 scratch, with the original alternating gate/up rows."""

    def __init__(self, packed):
        super().__init__()
        if packed[0].is_cuda:
            for name, value in zip(
                ("q1", "s1", "z1", "q2", "s2", "z2"), packed, strict=True
            ):
                self.register_buffer(name, value, persistent=False)
            self.host = None
        else:
            # Keep mmap-backed weights on the host across module.to(device).
            self.host = packed

    def forward(self, head, device, *, packed=None):
        weights = (
            packed
            or self.host
            or (self.q1, self.s1, self.z1, self.q2, self.s2, self.z2)
        )

        def unpack(q, s, z):
            q, s, z = (t[head].to(device, non_blocking=True) for t in (q, s, z))
            rows, half_k = q.shape
            out = torch.empty(
                (256, rows // 256, 2 * half_k), device=device, dtype=torch.bfloat16
            )
            _unpack[(out.numel() // 2048,)](q, s, z, out, rows, 2 * half_k)
            return out

        return unpack(*weights[:3]), unpack(*weights[3:])
