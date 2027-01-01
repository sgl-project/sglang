# SPDX-License-Identifier: Apache-2.0
"""Copy BF16 K and V without arithmetic or mutation, matching two torch.cat calls.

Verified on SM80 with one batch item, one head, width 256, prefix lengths
1, 918 and 919, suffix length 50 and row strides 256 and 2560.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pi05_append(
    PK,
    PV,
    K,
    V,
    A,
    B,
    P: tl.constexpr,
    T: tl.constexpr,
    PSK: tl.constexpr,
    PSV: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    R: tl.constexpr,
):
    block = tl.program_id(0)
    npre = tl.cdiv(P, R)
    j = tl.arange(0, 256)
    if block < npre:
        r = block * R + tl.arange(0, R)
        a = tl.load(PK + r[:, None] * PSK + j[None, :], mask=r[:, None] < P, other=0.0)
        b = tl.load(PV + r[:, None] * PSV + j[None, :], mask=r[:, None] < P, other=0.0)
        off = r[:, None] * 256 + j[None, :]
        tl.store(A + off, a, mask=r[:, None] < P)
        tl.store(B + off, b, mask=r[:, None] < P)
    else:
        r = (block - npre) * R + tl.arange(0, R)
        a = tl.load(K + r[:, None] * SK + j[None, :], mask=r[:, None] < T, other=0.0)
        b = tl.load(V + r[:, None] * SV + j[None, :], mask=r[:, None] < T, other=0.0)
        off = (r[:, None] + P) * 256 + j[None, :]
        tl.store(A + off, a, mask=r[:, None] < T)
        tl.store(B + off, b, mask=r[:, None] < T)


def pi05_append_kv(pk, pv, k, v):
    """Return fresh K/V or None for layouts outside the single-request action path."""
    if (
        torch.is_grad_enabled()
        or not k.is_cuda
        or torch.version.cuda is None
        or pk.shape != pv.shape
        or k.shape != v.shape
        or not all(
            x.ndim == 4
            and x.shape[:2] == (1, 1)
            and x.shape[3] == 256
            and x.device == k.device
            and x.stride(-1) == 1
            and x.dtype == torch.bfloat16
            and 0 < x.size(2) <= 4096
            and x.stride(-2) <= 65536
            and not x.is_neg()
            for x in (pk, pv, k, v)
        )
        or torch.cuda.get_device_capability(k.device) != (8, 0)
    ):
        return None
    p, t = pk.shape[2], k.shape[2]
    rows = 4
    a = k.new_empty(1, 1, p + t, 256)
    b = torch.empty_like(a)
    with torch.cuda.device(k.device):
        _pi05_append[(triton.cdiv(p, rows) + triton.cdiv(t, rows),)](
            pk,
            pv,
            k,
            v,
            a,
            b,
            p,
            t,
            pk.stride(-2),
            pv.stride(-2),
            k.stride(-2),
            v.stride(-2),
            rows,
            num_warps=4,
        )
    return a, b
