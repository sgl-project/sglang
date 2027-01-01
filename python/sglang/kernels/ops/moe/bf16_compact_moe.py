"""Compact BF16 MoE experts for small-to-medium batches on gfx950 (L0 / L61 BF16 MoE layers).

Muse Spark EP8 / EP4 layout: 32 or 64 local experts, top-8 routing, hidden 4096, intermediate 4096,
BF16 checkpoint weights ``[E, 8192, 4096]`` and ``[E, 4096, 4096]`` used as stored.

Replaces the FlyDSL BF16 grouped GEMM (4.4-5.0 TB/s on MI355X due to cache-polluting loads and
ds_bpermute fragment transposes) with streaming non-temporal Triton GEMMs (``.cs``, 6.2-6.5 TB/s,
-19% to -34% latency across M = 8..256 on both EP4 and EP8, bitwise identical to FlyDSL).
Returns unweighted per-(token, slot) BF16 rows ``[M * 8, 4096]`` matching ``compact_a4_experts``
so callers can finalize with either FlyDSL finalize or fused finalize + all-reduce.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.mxfp4_compact_a4_moe import _route_quant_a4

MIN_ROWS = 8
MAX_ROWS = 512
BLOCK_M = 16


@triton.jit
def _expert_bf16(
    A,
    W,
    SORTED,
    EXPERT,
    OUT,
    ROWS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ACT: tl.constexpr,
    BM: tl.constexpr,
):
    expert_block, n_block = tl.program_id(1), tl.program_id(0)
    expert = tl.load(EXPERT + expert_block)
    if expert >= 0:
        slot = tl.load(SORTED + expert_block * BM + tl.arange(0, BM))
        valid = slot < ROWS
        src = slot // 8 if ACT else slot
        n = n_block * BN + tl.arange(0, BN)
        kk = tl.arange(0, BK)
        wn: tl.constexpr = 8192 if ACT else 4096
        w_base = W + expert.to(tl.int64) * (wn * 4096)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        if ACT:
            up = tl.zeros((BM, BN), dtype=tl.float32)
        for kt in range(4096 // BK):
            k0 = kt * BK
            a = tl.load(
                A + src[:, None] * 4096 + k0 + kk[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            w = tl.load(
                w_base + n[None, :].to(tl.int64) * 4096 + (k0 + kk)[:, None],
                cache_modifier=".cs",
            )
            acc = tl.dot(a, w, acc)
            if ACT:
                wu = tl.load(
                    w_base
                    + (n + 4096)[None, :].to(tl.int64) * 4096
                    + (k0 + kk)[:, None],
                    cache_modifier=".cs",
                )
                up = tl.dot(a, wu, up)
        if ACT:
            out = (acc * tl.sigmoid(acc) * up).to(tl.bfloat16)
            tl.store(OUT + slot[:, None] * 4096 + n[None, :], out, mask=valid[:, None])
        else:
            tl.store(
                OUT + slot[:, None] * 4096 + n[None, :],
                acc.to(tl.bfloat16),
                mask=valid[:, None],
            )


def compact_bf16_applies(m: int, h: int, w13: torch.Tensor, w2: torch.Tensor) -> bool:
    e = w13.shape[0]
    return (
        MIN_ROWS <= m <= MAX_ROWS
        and h == 4096
        and e in (32, 64)
        and w13.shape == (e, 8192, 4096)
        and w2.shape == (e, 4096, 4096)
        and w13.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and w13.is_contiguous()
        and w2.is_contiguous()
    )


def compact_bf16_experts(
    x: torch.Tensor,
    ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    local_start: int,
) -> torch.Tensor:
    """Per-(token, slot) expert outputs BF16 ``[M * 8, 4096]`` for the 32 or 64 local BF16 experts."""
    m, h = ids.shape[0], w2.shape[1]
    if not (
        compact_bf16_applies(m, h, w13, w2)
        and ids.shape == (m, 8)
        and x.dtype == torch.bfloat16
        and x.shape == (m, h)
    ):
        raise ValueError(
            f"compact BF16 MoE requires {MIN_ROWS} <= M <= {MAX_ROWS}, top-8, local32/local64 BF16 4096x4096 experts"
        )
    dev = ids.device
    if not x.is_contiguous():
        x = x.contiguous()
    ids32 = ids.to(torch.int32).contiguous()
    bm, e_local = BLOCK_M, w13.shape[0]
    rows = m * 8
    cap = rows + e_local * (bm - 1)
    nb = triton.cdiv(cap, bm)
    sid = torch.empty(cap, device=dev, dtype=torch.int32)
    eid = torch.empty(nb, device=dev, dtype=torch.int32)
    inter = torch.empty((rows, 4096), device=dev, dtype=torch.bfloat16)
    y = torch.empty((rows, h), device=dev, dtype=torch.bfloat16)
    s_pow2 = triton.next_power_of_2(rows)
    per_e = triton.next_power_of_2(triton.cdiv(rows, bm))
    # QUANT=False: only scatter local routes into blocks; dummy pointers are never dereferenced.
    _route_quant_a4[(e_local,)](
        ids32,
        sid,
        eid,
        x,
        x,
        x,
        None,  # LOAD: BF16 layers do not record compact A4 expert load.
        m,
        local_start,
        e_local,
        s_pow2,
        per_e,
        bm,
        nb,
        triton.next_power_of_2(nb),
        False,
        num_warps=4,
    )
    bn = 64
    bk = 256
    grid = (4096 // bn, nb)
    options = dict(num_warps=4, num_stages=2, matrix_instr_nonkdim=16)
    _expert_bf16[grid](
        x,
        w13,
        sid,
        eid,
        inter,
        rows,
        bn,
        bk,
        True,
        bm,
        **options,
    )
    _expert_bf16[grid](
        inter,
        w2,
        sid,
        eid,
        y,
        rows,
        bn,
        bk,
        False,
        bm,
        **options,
    )
    return y
