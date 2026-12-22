# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""One-workgroup expert sort for up to 768 tokens (16 / 32-row blocks); no output clearing.
V16.2: extends single-CTA sort to M <= 768 (512T for >512 tokens, 68 KiB LDS, PRELOAD_HINTS)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.add_rmsnorm.common import PRELOAD_HINTS
from sgl_amd_mono.ops.common.warm_up import launcher
from .common.launch import _run_compiled
from .common.sort import max_sorted_rows
from .common.utils import _lds_atomic_add_i32, wave_incl_scan_i32


SORT_RANK_FROM = 17
SORT_TOKEN_TIERS = (64, 128, 192, 256, 384, 448, 512, 640, 768)


@functools.cache
@launcher
def compile_a16w4_sort(
    *, E: int, topk: int, block_m: int, max_tokens: int, rank: bool = True, pair_meta: bool = False
):
    """Histogram, padded-count scan and placement, with no cross-CTA state."""
    assert E == 128
    assert (block_m & (block_m - 1)) == 0
    assert (not pair_meta) or block_m == 32
    threads = 512 if max_tokens >= 256 else 256
    assert threads >= E
    bm_shift = block_m.bit_length() - 1
    PPT = (max_tokens * topk + threads - 1) // threads
    tag = f"e{E}_top{topk}_bm{block_m}_ppt{PPT}_t{threads}" + ("_rank" if rank else "") + ("_pm" if pair_meta else "")
    COUNT = E + threads * PPT if rank else E
    CURSOR = E if rank else E + threads * PPT
    MS = max_sorted_rows(max_tokens, E, topk, block_m)
    CH = (MS // 4 + threads - 1) // threads
    TAB = CH * threads * 4
    assert TAB > MS
    NB = MS // block_m
    assert NB <= threads

    @fx.struct
    class Shared:
        count: fx.Array[fx.Int32, COUNT]
        cursor: fx.Array[fx.Int32, CURSOR]
        scan: fx.Array[fx.Int32, E]
        nvs: fx.Array[fx.Int32, 4]
        tab: fx.Array[fx.Int32, 2 * TAB, 16]
        blk: fx.Array[fx.Int32, threads + threads * PPT]

    @flyc.kernel(name=f"sort_a16w4_pairs_{tag}_v162", known_block_size=[threads, 1, 1])
    def sort_a16w4(
        topk_ids: fx.Tensor,
        topk_w: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_w: fx.Tensor,
        sorted_eids: fx.Tensor,
        num_valid: fx.Tensor,
        n_tok: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        if bx == 0:
            count, cursor, blk = smem.count.ptr, smem.cursor.ptr, smem.blk.ptr
            scan = [smem.scan.ptr]
            n_pairs = n_tok * topk
            last_pair = n_pairs - 1
            t_lt_E = tx < E
            active = (n_pairs < E).select(n_pairs, fx.Int32(E))
            ms_rows = ((n_pairs + active * (block_m - 1) + (block_m - 1)) >> bm_shift) << bm_shift
            ids_r = buffer_ops.create_buffer_resource(sorted_ids, max_size=False, num_records_bytes=ms_rows * 4)
            w_r = buffer_ops.create_buffer_resource(sorted_w, max_size=False, num_records_bytes=ms_rows * 4)
            e_r = buffer_ops.create_buffer_resource(
                sorted_eids, max_size=False, num_records_bytes=(ms_rows >> bm_shift) * 4
            )

            pairs = []
            for k in range_constexpr(PPT):
                p = tx + k * threads
                valid = p < n_pairs
                pc = valid.select(p, last_pair)
                pairs.append((p, valid, fx.Int32(topk_ids[pc]), fx.Float32(topk_w[pc])))

            lds16 = fx.logical_divide(
                fx.make_view(fx.recast_iter(fx.Int32, smem.tab.ptr), fx.make_layout(2 * TAB, 1)),
                fx.make_layout(4, 1),
            )
            lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

            def lds_store16(tile, vec4):
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                r.store(vec4)
                fx.copy(lds_atom, r, fx.slice(lds16, (None, tile)))

            def lds_load16(tile):
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                fx.copy(lds_atom, fx.slice(lds16, (None, tile)), r)
                return Vec(r.load())

            pad_ids = Vec.from_elements([n_tok] * 4, fx.Int32)
            pad_w = Vec.filled(4, 0, fx.Int32)
            for j in range_constexpr(CH):
                lds_store16(tx + j * threads, pad_ids)
                lds_store16(tx + (j + CH) * threads, pad_w)
            tab = smem.tab.ptr

            if t_lt_E:
                count[tx] = 0
            fx.gpu.barrier()

            ranks = []
            for k, (p, valid, e, _w) in enumerate(pairs):
                if const_expr(rank):
                    slot = valid.select(e, fx.Int32(E + k * threads) + tx)
                    ranks.append(_lds_atomic_add_i32(count + slot, 1))
                else:
                    if valid:
                        _lds_atomic_add_i32(count + e, 1)
            fx.gpu.barrier()

            if wave == 0:
                c0, c1 = fx.Int32(count[lane * 2]), fx.Int32(count[lane * 2 + 1])
                p0 = (c0 + (block_m - 1)) & ~(block_m - 1)
                p1 = (c1 + (block_m - 1)) & ~(block_m - 1)
                pair_end = wave_incl_scan_i32(p0 + p1)
                pair_start = pair_end - (p0 + p1)
                for j in range_constexpr(2):
                    e_t = lane * 2 + j
                    start = pair_start + (p0 if const_expr(j == 1) else fx.Int32(0))
                    end = start + (p0 if const_expr(j == 0) else p1)
                    scan[0][e_t] = start if const_expr(rank) else end
                    if const_expr(not rank):
                        cursor[e_t] = start
                if const_expr(pair_meta):
                    mb0 = pair_start >> bm_shift
                    mb1 = (pair_start + p0) >> bm_shift
                    n4_0 = (c0 + 15) >> 6
                    rem0 = c0 & 63
                    n3_0 = ((rem0 >= 33) & (rem0 <= 48)).select(fx.Int32(1), fx.Int32(0))
                    n2_0 = ((rem0 >= 17) & (rem0 <= 32)).select(fx.Int32(1), fx.Int32(0))
                    n1_0 = ((rem0 >= 1) & (rem0 <= 16)).select(fx.Int32(1), fx.Int32(0))
                    n4_1 = (c1 + 15) >> 6
                    rem1 = c1 & 63
                    n3_1 = ((rem1 >= 33) & (rem1 <= 48)).select(fx.Int32(1), fx.Int32(0))
                    n2_1 = ((rem1 >= 17) & (rem1 <= 32)).select(fx.Int32(1), fx.Int32(0))
                    n1_1 = ((rem1 >= 1) & (rem1 <= 16)).select(fx.Int32(1), fx.Int32(0))
                    pcnt = (n4_0 + n4_1) | ((n3_0 + n3_1) << 8) | ((n2_0 + n2_1) << 16) | ((n1_0 + n1_1) << 24)
                    pend = wave_incl_scan_i32(pcnt)
                    pstart = pend - pcnt
                    ptot = fx.Int32(fx.rocdl.readlane(T.i32, pend, fx.Int32(63)))
                    tot4 = ptot & 0xFF
                    tot3 = (ptot >> 8) & 0xFF
                    tot2 = (ptot >> 16) & 0xFF
                    tot1 = (ptot >> 24) & 0xFF
                    off4 = fx.Int32(0)
                    off3 = tot4
                    off2 = off3 + tot3
                    off1 = off2 + tot2
                    total_pairs = off1 + tot1
                    s4_0 = pstart & 0xFF
                    s3_0 = (pstart >> 8) & 0xFF
                    s2_0 = (pstart >> 16) & 0xFF
                    s1_0 = (pstart >> 24) & 0xFF
                    s4_1 = s4_0 + n4_0
                    s3_1 = s3_0 + n3_0
                    s2_1 = s2_0 + n2_0
                    s1_1 = s1_0 + n1_0
                    for ej, mbj, n4j, n3j, n2j, n1j, s4j, s3j, s2j, s1j in (
                        (lane * 2, mb0, n4_0, n3_0, n2_0, n1_0, s4_0, s3_0, s2_0, s1_0),
                        (lane * 2 + 1, mb1, n4_1, n3_1, n2_1, n1_1, s4_1, s3_1, s2_1, s1_1),
                    ):
                        k4 = fx.Int32(0)
                        while k4 < n4j:
                            blk[off4 + s4j + k4] = ej | ((mbj + k4 * 2) << 8) | fx.Int32(4 << 20)
                            k4 = k4 + fx.Int32(1)
                        tail_mb = mbj + n4j * 2
                        if n3j != 0:
                            blk[off3 + s3j] = ej | (tail_mb << 8) | fx.Int32(3 << 20)
                        if n2j != 0:
                            blk[off2 + s2j] = ej | (tail_mb << 8) | fx.Int32(2 << 20)
                        if n1j != 0:
                            blk[off1 + s1j] = ej | (tail_mb << 8) | fx.Int32(1 << 20)
                    if lane == 63:
                        num_valid[1] = total_pairs
                        smem.nvs.ptr[1] = total_pairs
                if lane == 63:
                    num_valid[0] = pair_end
                    smem.nvs.ptr[0] = pair_end
            fx.gpu.barrier()

            rows = []
            for k, (p, valid, e, w) in enumerate(pairs):
                if const_expr(rank):
                    rows.append(fx.Int32(scan[0][e]) + ranks[k])
                else:
                    slot = valid.select(e, fx.Int32(E + k * threads) + tx)
                    rows.append(_lds_atomic_add_i32(cursor + slot, 1))
            nv = fx.Int32(smem.nvs.ptr[0])
            for k, (p, valid, e, w) in enumerate(pairs):
                r = valid.select(rows[k], fx.Int32(MS))
                tab[r] = ((p // topk) & 0x00FFFFFF) | ((p % topk) << 24)
                tab[r + TAB] = w.bitcast(fx.Int32)
                if const_expr(not pair_meta):
                    first = valid & ((r & (block_m - 1)) == 0)
                    blk[first.select(r >> bm_shift, fx.Int32(threads + k * threads) + tx)] = e
            fx.gpu.barrier()

            tiles = []
            for j in range_constexpr(CH):
                t = tx + j * threads
                tiles.append((t, lds_load16(t), lds_load16(t + CH * threads)))
            blk_e = fx.Int32(blk[tx])
            n_e_out = fx.Int32(smem.nvs.ptr[1]) if const_expr(pair_meta) else (nv >> bm_shift)
            buffer_ops.buffer_store(blk_e, e_r, tx, mask=tx < n_e_out, cache_modifier=1)
            for t, vi, vw in tiles:
                in_rows = t * 4 < nv
                buffer_ops.buffer_store(vi, ids_r, t * 4, mask=in_rows, cache_modifier=1)
                buffer_ops.buffer_store(vw, w_r, t * 4, mask=in_rows, cache_modifier=1)

    @flyc.jit
    def launch_sort_pairs_mxfp4_a16w4(
        topk_ids: fx.Tensor,
        topk_w: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_w: fx.Tensor,
        sorted_eids: fx.Tensor,
        num_valid: fx.Tensor,
        n_tokens: fx.Int32,
        stream: fx.Stream,
    ):
        sort_a16w4(
            topk_ids, topk_w, sorted_ids, sorted_w, sorted_eids, num_valid, n_tokens
        ).launch(grid=(1, 1, 1), block=(threads, 1, 1), stream=stream)

    launch_sort_pairs_mxfp4_a16w4.compile_hints = PRELOAD_HINTS
    return launch_sort_pairs_mxfp4_a16w4


def moe_sort_a16w4(topk_ids, topk_weights, E, block_m, *, rank=None, pair_meta=False):
    n_tokens, topk = topk_ids.shape
    if rank is None:
        rank = n_tokens >= SORT_RANK_FROM
    dev = topk_ids.device
    ms = max_sorted_rows(n_tokens, E, topk, block_m)
    sorted_ids = torch.empty(ms, dtype=torch.int32, device=dev)
    sorted_w = torch.empty(ms, dtype=torch.float32, device=dev)
    sorted_eids = torch.empty(ms // block_m, dtype=torch.int32, device=dev)
    num_valid = torch.empty(2, dtype=torch.int32, device=dev)
    assert n_tokens <= 768, f"sort_a16w4 supports n_tokens <= 768, got {n_tokens}"
    launch = compile_a16w4_sort(
        E=E, topk=topk, block_m=block_m,
        max_tokens=next(t for t in SORT_TOKEN_TIERS if n_tokens <= t), rank=rank, pair_meta=pair_meta,
    )
    _run_compiled(
        launch,
        topk_ids.contiguous().int().view(-1),
        topk_weights.contiguous().float().view(-1),
        sorted_ids, sorted_w, sorted_eids, num_valid, int(n_tokens),
        torch.cuda.current_stream(),
    )
    return sorted_ids, sorted_w, sorted_eids, num_valid
