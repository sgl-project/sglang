# SPDX-License-Identifier: Apache-2.0
"""PAIRATT2: GLM-5.2 DSA prefill sparse MLA, two adjacent query tokens of one request in one
128-row tcgen05 MMA, one persistent CTA an SM on Rubin (sm_107, 576 exclusive TMEM columns).

Kernel: kernel.py (the h8 Rubin kernel changed to 128 rows a unit, Q latent as an SS operand,
O^T N = 128, per-token masks, union rows, 64-row token stores). Interface as PAIRATT v1:
build_pairs(phys, rid) -> plan (torch reference); union_build.build_pairs_jit (served);
pair_attend(q, kv, plan, scale, out=).
"""
import os
from functools import cache

import torch

BN = 64
LOG2E = 1.4426950408889634


def build_pairs(phys: torch.Tensor, rid: torch.Tensor):
    """Pairs of adjacent query rows of one request (a request's odd last row alone).

    phys [T, K] int32 physical KV rows (-1 = none), rid [T] request id of each row (rows of a request
    contiguous). Returns dict(tok [G, NT], mask [G, NT / 64, 2, 2] int32, meta [G, 4] = row0, rows, listed,
    tiles; NT a multiple of 64). Unused tok slots repeat a listed row (their bits are 0)."""
    T, K = phys.shape
    dev = phys.device
    start = torch.ones(T, dtype=torch.bool, device=dev)
    start[1:] = rid[1:] != rid[:-1]
    first = torch.cummax(torch.where(start, torch.arange(T, device=dev), 0), 0).values
    pos = torch.arange(T, device=dev) - first
    lead = (pos % 2 == 0)
    row0 = lead.nonzero().flatten()
    nxt = row0 + 1
    has2 = (nxt < T) & ~start[nxt.clamp(max=T - 1)]
    G = row0.numel()
    a = phys[row0].long()
    b = torch.where(has2[:, None], phys[nxt.clamp(max=T - 1)].long(), torch.full_like(a, -1))
    BIG = 1 << 40
    both = torch.cat([a, b], 1)
    s, _ = both.sort(1)
    dup = torch.zeros_like(s, dtype=torch.bool)
    dup[:, 1:] = s[:, 1:] == s[:, :-1]
    s = torch.where(dup | (s < 0), torch.full_like(s, BIG), s)
    s, _ = s.sort(1)
    listed = (s < BIG).sum(1)
    NT = max(BN, int((listed.max().item() + BN - 1) // BN * BN))
    s = s[:, :NT] if s.shape[1] >= NT else torch.cat([s, torch.full((G, NT - s.shape[1]), BIG, device=dev, dtype=s.dtype)], 1)
    valid = s < BIG
    fill = s[:, :1].clamp(max=BIG - 1)
    tok = torch.where(valid, s, fill).to(torch.int32)
    # membership of each union row in each token's set
    sa, _ = a.sort(1)
    sb, _ = b.sort(1)
    ia = torch.searchsorted(sa, s).clamp(max=K - 1)
    ib = torch.searchsorted(sb, s).clamp(max=K - 1)
    ma = valid & (sa.gather(1, ia) == s)
    mb = valid & (sb.gather(1, ib) == s) & has2[:, None]
    bits = torch.stack([ma, mb], 1).view(G, 2, NT // 32, 32).long()
    words = (bits << torch.arange(32, device=dev)).sum(-1)
    words = torch.where(words >= (1 << 31), words - (1 << 32), words).to(torch.int32)  # [G, 2, NT / 32]
    mask = words.view(G, 2, NT // BN, BN // 32).permute(0, 2, 1, 3).contiguous()
    tiles = (listed + BN - 1) // BN
    meta = torch.stack([row0, 1 + has2.long(), listed, tiles], 1).to(torch.int32).contiguous()
    return {'tok': tok.contiguous(), 'mask': mask, 'meta': meta, 'nt': NT, 'groups': G}




@cache
def _compiled(grid: int, knobs: tuple, rs: tuple):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from . import kernel as K
    from .kernel import SparseMlaPrefillH8
    K.P_PRE, K.THR = rs  # P = 2^(s - m + P_PRE); O rescaled when the max grows by > THR log2 units
    k = SparseMlaPrefillH8(grid, knobs, 0, physical_rows=False)
    a = (Int64(0), Int32(1), Int64(0), Int32(64), Int64(0), Int32(64), Int64(0), Int64(0), Float32(1.0), Float32(1.0),
         Int32(1), Int64(0), Int64(0), Int64(0), Int32(1), Int32(2), Int32(0), cuda.CUstream(0))
    return cute.compile(k, *a)


RS = tuple(float(x) for x in os.environ.get('SGLANG_DSA_PAIR_ATTN2_RS', '6,2').split(','))


def pair_attend(q, kv, plan, scale, *, out=None, knobs=(), grid=None, rs=None):
    """q [T, 64, 576] E4M3, kv [rows, 576] E4M3 (physical rows), out [T, 64, 512] BF16."""
    import cuda.bindings.driver as cuda
    from cutlass import Float32, Int32, Int64
    T = q.shape[0]
    assert q.is_contiguous() and q.shape[1:] == (64, 576) and q.dtype == torch.float8_e4m3fn
    kv2 = kv.view(-1, 576)
    if out is None:
        out = torch.empty(T, 64, 512, dtype=torch.bfloat16, device=q.device)
    G = plan['groups']
    if grid is None:
        grid = min(torch.cuda.get_device_properties(q.device).multi_processor_count, G)
    fn = _compiled(grid, tuple(knobs), tuple(rs or RS))
    if 'listed' not in plan:
        plan['listed'] = plan['meta'][:, 2].contiguous()
    nt = plan['nt']
    fn(Int64(q.data_ptr()), Int32(G), Int64(kv2.data_ptr()), Int32(64), Int64(plan['tok'].data_ptr()), Int32(nt),
       Int64(plan['listed'].data_ptr()), Int64(out.data_ptr()), Float32(float(scale) * LOG2E), Float32(1.0),
       Int32(kv2.shape[0]), Int64(0), Int64(plan['mask'].data_ptr()), Int64(plan['meta'].data_ptr()), Int32(nt // BN),
       Int32(T), Int32(0), cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream))
    return out
