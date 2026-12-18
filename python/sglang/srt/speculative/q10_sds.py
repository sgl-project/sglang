# SPDX-License-Identifier: Apache-2.0
"""Q10B1 H1 SDS, the sharded draft sampler (SGLANG_Q10_SDS, read per call; Rubin TEP default on).

One launch per MTP draft point, on each rank's vocabulary shard of the draft logits (no logits gather):
every program reduces its columns to a partial (key, y at the key, local max, local sum-exp) and
multicasts it into an epoch-tagged LL slot; program (0, 0) of every rank polls all ranks' partials and
finalizes the row: token X (max key), logZ = M + log(sum s exp(m - M)) and q(X) = exp(y_X - logZ),
with y = logits / T. Per row, from the same binary:
  - rs == 0 (rejection sampling off, the stock RS-off draft): X = the argmax key of _g3_key_ll3, bit for
    bit (same key, same NaN modes); only the key words are exchanged.
  - rs != 0, top_k <= 1: the same argmax X, plus logZ and q(X) (sample_draft_proposal's greedy rows).
  - rs != 0, top_k > 1: X = argmax of y - log(E), the exponential-race (Gumbel-max) form of
    sample_draft_proposal, X ~ softmax(logits / T) over the whole vocabulary (the stock draft applies no
    top-k / top-p). E = -log(u), u = (h + 0.5) / 2^32 and h = murmur3(seed + salt, position, step * V + id),
    the hash of spec_utils.fast_sample's seeded path; unseeded rows hash (base + row, call epoch).
"""

from __future__ import annotations

import os
from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.sampling.murmur_hash import fmix32, murmur3_mix
from sglang.srt.environ import envs
from sglang.srt.speculative.sharded_verify import (
    _KEY_BLOCK,
    _KEY_FLOOR,
    VocabShard,
    _ll_ld_b64,
    _ll_st_b64,
    _ll_trap,
    key_splits,
)

_SALT = 0x44524146545F0000  # spec_utils._DRAFT_GUMBEL_SEED_SALT
_SLOTS = 3
_MAXN = 128  # partials per rank and slot: rows * parts
_RMAX = 4
_NW = 5  # words per partial: key lo, key hi, y at the key, local max, local sum-exp
_SPIN_LIMIT = 1 << 26
_WARPS = 8


class SdsArgs(NamedTuple):
    """Per-row sampling inputs of one draft point (device tensors; graph buffers under capture)."""

    top_ks: torch.Tensor  # [rows] int32
    temperatures: torch.Tensor  # [rows] or [rows, 1] float32
    seeds: Optional[torch.Tensor]  # [rows] int64 (deterministic inference) or None
    positions: Optional[torch.Tensor]  # [rows] int64 hash positions (seeded rows)
    hpos_add: int  # added to positions before hashing (decode: 1, extend: 0)
    draft_step: int  # fast_sample's draft_step (column block step * V)
    # Q10H2 H1.1 (rs only): (positions [rows] int64, mrope [3, rows] int64 or None, delta), advanced by the q launch
    fold: Optional[tuple] = None


def h2_on() -> bool:
    """Q10H2 RS-mode graph coverage: on with SGLANG_Q10_SDS (read per call; set at boot for its static buffer)."""
    return envs.SGLANG_Q10_SDS.get()


@triton.jit
def _sys_st_b64(addr, val, mask):
    # rig form of _ll_st_b64 on one GPU: a relaxed system-scope store to the local buffer
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $3, 1;
            @!%p0 bra end;
            st.relaxed.sys.global.b64 [$1], $2;
            end:
        }
        """,
        "=r,l,l,r",
        args=[addr, val, mask.to(tl.int32)],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _st_words(mc_addr, uc_addr, idx, val, mask, IO: tl.constexpr):
    # IO 0: multimem (served); 1: local relaxed.sys (1-GPU rig); 2: plain store (CPU interpreter)
    if IO == 0:
        _ll_st_b64(mc_addr.to(tl.pointer_type(tl.uint64)) + idx, val, mask)
    elif IO == 1:
        _sys_st_b64(uc_addr.to(tl.pointer_type(tl.uint64)) + idx, val, mask)
    else:
        tl.store(uc_addr.to(tl.pointer_type(tl.uint64)) + idx, val, mask=mask)


@triton.jit
def _ld_words(uc_addr, idx, mask, IO: tl.constexpr):
    if IO == 2:
        return tl.load(uc_addr.to(tl.pointer_type(tl.uint64)) + idx, mask=mask, other=0, volatile=True)
    else:
        return _ll_ld_b64(uc_addr.to(tl.pointer_type(tl.uint64)) + idx, mask)


@triton.jit
def _exp(x, ACC: tl.constexpr):
    # ACC: libdevice (served); else tl.math (the CPU interpreter has no libdevice)
    if ACC:
        r = libdevice.exp(x)
    else:
        r = tl.exp(x)
    return r


@triton.jit
def _log(x, ACC: tl.constexpr):
    if ACC:
        r = libdevice.log(x)
    else:
        r = tl.log(x)
    return r


@triton.jit
def _log1p(x, ACC: tl.constexpr):
    if ACC:
        r = libdevice.log1p(x)
    else:
        u = 1.0 + x
        r = tl.where(u == 1.0, x, tl.log(u) * (x / (u - 1.0)))
    return r


@triton.jit
def _row_mode(rs, tk):
    # 0: argmax only (rs off); 1: argmax + q stats (top_k <= 1); 2: Gumbel sample + q stats
    return tl.where(rs != 0, tl.where(tk <= 1, 1, 2), 0)


@triton.jit
def _ordered_key(v, gid):
    # _g3_key_ll3's key: order-preserving FP32 bits << 32 | (0xFFFFFFFF - id), the smaller id wins ties
    bits = v.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)
    return (ordered << 32) | (4294967295 - gid.to(tl.int64))


@triton.jit(do_not_specialize=["rs", "col_off", "base_lo", "base_hi"])
def _sds_ll_kernel(
    logits_ptr,
    stride_row,
    start,
    valid,
    vocab_size,
    span,
    rs,
    topk_ptr,
    temp_ptr,
    temp_stride,
    seed_ptr,
    hpos_ptr,
    col_off,
    base_lo,
    base_hi,
    mc_addr,
    uc_addr,
    epoch_ptr,
    tokens_ptr,
    qx_ptr,
    logz_ptr,
    KEY_FLOOR: tl.constexpr,
    BLOCK: tl.constexpr,
    NAN_MODE: tl.constexpr,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    MAXN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    RMAX: tl.constexpr,
    LANES: tl.constexpr,
    SPIN_LIMIT: tl.constexpr,
    SALT: tl.constexpr,
    SEEDED: tl.constexpr,
    HPOS_ADD: tl.constexpr,
    IO: tl.constexpr,
    POLL: tl.constexpr,
    POLLER_LAST: tl.constexpr,
    ACC: tl.constexpr = True,
    EMU: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    rows = tl.num_programs(0)
    parts = tl.num_programs(1)
    if EMU:
        # 1-GPU rig: emulated rank = grid axis 2 of ONE launch (equal shards side by side; per-rank epoch and
        # outputs). The pollers then wait only on CTAs of their own grid, never on another kernel being resident.
        rk = tl.program_id(2)
        logits_ptr += rk * valid
        start += rk * valid
        epoch_ptr += rk
        tokens_ptr += rk * rows
        qx_ptr += rk * rows
        logz_ptr += rk * rows
    else:
        rk = RANK
    tag = (tl.load(epoch_ptr) + 1).to(tl.uint64)
    slot = (tag % 3).to(tl.int64)
    # rs off: topk / temp are 4-row dummies (rows <= 4)
    md = _row_mode(rs, tl.load(topk_ptr + row))
    temp = tl.load(temp_ptr + row * temp_stride)
    lo = part * span
    hi = tl.minimum(lo + span, valid)
    # murmur3 state after (seed lo, seed hi, position), as fast_sample's seeded hash
    h0 = tl.zeros([1], tl.uint64)
    if md == 2:
        if SEEDED:
            sd = (tl.load(seed_ptr + row) + SALT).to(tl.uint64, bitcast=True)
            hp = (tl.load(hpos_ptr + row) + HPOS_ADD).to(tl.uint64, bitcast=True)
            sd_lo = (sd & 0xFFFFFFFF).to(tl.uint32)
            sd_hi = (sd >> 32).to(tl.uint32)
            hp32 = (hp & 0xFFFFFFFF).to(tl.uint32)
        else:
            sd_lo = (base_lo + row).to(tl.uint32)
            sd_hi = base_hi.to(tl.uint32)
            hp32 = (tag & 0xFFFFFFFF).to(tl.uint32)
        h0 = murmur3_mix(h0, sd_lo + tl.zeros([1], tl.uint32)).to(tl.uint64)
        h0 = murmur3_mix(h0, sd_hi + tl.zeros([1], tl.uint32)).to(tl.uint64)
        h0 = murmur3_mix(h0, hp32 + tl.zeros([1], tl.uint32)).to(tl.uint64)
    # one block per program (launch: BLOCK >= span)
    cols = lo + tl.arange(0, BLOCK)
    gid = start + cols
    mask = (cols < hi) & (gid < vocab_size)
    x = tl.load(logits_ptr + row * stride_row + cols, mask=mask, other=float("-inf"))
    x = x.to(tl.float32)
    # the argmax key, _g3_key_ll3's expression for expression
    if NAN_MODE == 2:
        nan = x != x
    if NAN_MODE == 1:
        xa = tl.where(x == x, x, -1e30) + 0.0
    else:
        xa = tl.where(x == x, x, float("-inf")) + 0.0
    bits = xa.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)
    if NAN_MODE == 2:
        ordered = tl.where(nan, 2147483647, ordered)
    key = (ordered << 32) | (4294967295 - gid.to(tl.int64))
    y = xa
    if md != 0:
        # stock: probs = softmax(logits / T) in FP32 (IEEE division); NaN never wins, never counts
        y = tl.math.div_rn(x, temp)
        y = tl.where(mask & (y == y), y, float("-inf"))
        if md == 2:
            h = murmur3_mix(h0, (col_off + gid).to(tl.uint32))
            h = h ^ 16
            h = fmix32(h)
            # E = -log((h + 0.5) / 2^32); the upper half through log1p of the complement, so E keeps its
            # FP32 precision where it is small (u near 1) and the Gumbel tail is exact
            hl = (h.to(tl.float32) + 0.5) * 2.3283064365386963e-10
            hc = ((4294967295 - h).to(tl.float32) + 0.5) * 2.3283064365386963e-10
            e = tl.where(h < 2147483648, -_log(hl, ACC), -_log1p(-hc, ACC))
            v = tl.where(y > float("-inf"), y - _log(e, ACC), float("-inf")) + 0.0
            key = _ordered_key(v, gid)
    key = tl.where(mask, key, KEY_FLOOR)
    k1 = tl.max(key, axis=0)
    y1 = 0.0
    m1 = 0.0
    s1 = 0.0
    if md != 0:
        y1 = tl.max(tl.where(key == k1, y, float("-inf")), axis=0)
        m1 = tl.max(y, axis=0)
        s1 = tl.sum(tl.where(y > float("-inf"), tl.exp(y - m1), 0.0), axis=0)
    # one lane per word, so no thread repeats a multicast store
    lane = tl.arange(0, LANES)
    nw = tl.where(md != 0, 5, 2)
    ku = k1.to(tl.uint64, bitcast=True)
    pay = tl.where(
        lane == 0,
        ku & 0xFFFFFFFF,
        tl.where(
            lane == 1,
            ku >> 32,
            tl.where(
                lane == 2,
                y1.to(tl.uint32, bitcast=True).to(tl.uint64),
                tl.where(
                    lane == 3,
                    m1.to(tl.uint32, bitcast=True).to(tl.uint64),
                    s1.to(tl.uint32, bitcast=True).to(tl.uint64),
                ),
            ),
        ),
    )
    widx = ((slot * WORLD + rk) * MAXN + row * parts + part) * 5 + lane
    _st_words(mc_addr, uc_addr, widx, pay | (tag << 32), lane < nw, IO)
    if POLLER_LAST:
        poller = (row == rows - 1) & (part == parts - 1)
    else:
        poller = (row == 0) & (part == 0)
    if POLL:
        if poller:
            n = tl.arange(0, BLOCK_N)
            nmask = n < rows * parts
            rown = n // parts
            mdn = _row_mode(rs, tl.load(topk_ptr + rown, mask=nmask, other=1))
            s = tl.arange(0, WORLD)
            m2 = nmask[None, :] & (s[:, None] < WORLD)
            mq = m2 & (mdn[None, :] != 0)
            words = ((slot * WORLD + s[:, None]) * MAXN + n[None, :]) * 5
            tl.debug_barrier()
            w0 = _ld_words(uc_addr, words, m2, IO)
            w1 = _ld_words(uc_addr, words + 1, m2, IO)
            w2 = _ld_words(uc_addr, words + 2, mq, IO)
            w3 = _ld_words(uc_addr, words + 3, mq, IO)
            w4 = _ld_words(uc_addr, words + 4, mq, IO)
            ok = (((w0 >> 32) == tag) & ((w1 >> 32) == tag)) | (~m2)
            okq = (((w2 >> 32) == tag) & ((w3 >> 32) == tag) & ((w4 >> 32) == tag)) | (~mq)
            pending = tl.sum(2 - ok.to(tl.int32) - okq.to(tl.int32))
            spins = 0
            while pending > 0:
                tl.debug_barrier()
                w0 = _ld_words(uc_addr, words, m2, IO)
                w1 = _ld_words(uc_addr, words + 1, m2, IO)
                w2 = _ld_words(uc_addr, words + 2, mq, IO)
                w3 = _ld_words(uc_addr, words + 3, mq, IO)
                w4 = _ld_words(uc_addr, words + 4, mq, IO)
                ok = (((w0 >> 32) == tag) & ((w1 >> 32) == tag)) | (~m2)
                okq = (((w2 >> 32) == tag) & ((w3 >> 32) == tag) & ((w4 >> 32) == tag)) | (~mq)
                pending = tl.sum(2 - ok.to(tl.int32) - okq.to(tl.int32))
                spins += 1
                if spins > SPIN_LIMIT:
                    _ll_trap()
            kk = (((w1 & 0xFFFFFFFF) << 32) | (w0 & 0xFFFFFFFF)).to(tl.int64, bitcast=True)
            kk = tl.where(m2, kk, KEY_FLOOR)
            yy = (w2 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
            mm = (w3 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
            ss = (w4 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
            one = tl.arange(0, 1)
            for r in tl.static_range(RMAX):
                sel = m2 & (rown[None, :] == r)
                kmax = tl.max(tl.max(tl.where(sel, kk, KEY_FLOOR), axis=1), axis=0)
                selq = sel & (mdn[None, :] != 0)
                yx = tl.max(tl.max(tl.where(selq & (kk == kmax), yy, float("-inf")), axis=1), axis=0)
                mrow = tl.max(tl.max(tl.where(selq, mm, float("-inf")), axis=1), axis=0)
                fin = selq & (mm > float("-inf"))
                srow = tl.sum(tl.sum(tl.where(fin, ss * _exp(mm - mrow, ACC), 0.0), axis=1), axis=0)
                logz = mrow + _log(srow, ACC)
                mdr = tl.max(tl.where(rown == r, mdn, 0), axis=0)
                qx = tl.where(mdr != 0, _exp(yx - logz, ACC), 1.0)
                logz = tl.where(mdr != 0, logz, 0.0)
                live = (one + r) < rows
                tl.store(tokens_ptr + r + one, tl.zeros([1], tl.int64) + (4294967295 - (kmax & 4294967295)), mask=live)
                tl.store(qx_ptr + r + one, tl.zeros([1], tl.float32) + qx, mask=live)
                tl.store(logz_ptr + r + one, tl.zeros([1], tl.float32) + logz, mask=live)
            tl.store(epoch_ptr, tag.to(tl.int32))


@triton.jit(do_not_specialize=["mrope_stride", "delta"])
def _sds_q_kernel(
    logits_ptr, stride_row, temp_ptr, temp_stride, logz_ptr, out_ptr, out_stride, V, pos_ptr, mrope_ptr, mrope_stride,
    delta, BLOCK: tl.constexpr, ACC: tl.constexpr = True, FOLD: tl.constexpr = False,
    WRITE_MROPE: tl.constexpr = False,
):
    # the draft distribution the SDS draw came from, q = exp(logits / T - logZ), for the stock RS verify
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < V
    x = tl.load(logits_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    t = tl.load(temp_ptr + row * temp_stride)
    lz = tl.load(logz_ptr + row)
    q = _exp(tl.math.div_rn(x, t) - lz, ACC)
    tl.store(out_ptr + row * out_stride + cols, q, mask=mask)
    if FOLD:
        # Q10H2 H1.1: the draft pass's position advance (G3 FIN_FOLD's finalize rule: positions += delta, mrope += 1),
        # after the ll launch has read the hash positions
        if tl.program_id(1) == 0:
            tl.store(pos_ptr + row, tl.load(pos_ptr + row) + delta)
            if WRITE_MROPE:
                for a in tl.static_range(3):
                    tl.store(mrope_ptr + a * mrope_stride + row, tl.load(mrope_ptr + a * mrope_stride + row) + 1)


_state = None
_dummy = {}
_seen = set()


def _build(tp_group, device):
    """The SDS exchange's symmetric buffer (own slots and epoch, beside the LL keys'), or False."""
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    world = tp_group.world_size
    try:
        with torch.inference_mode(False), torch.no_grad():
            buf = symm_mem.empty((_SLOTS * world * _MAXN * _NW,), dtype=torch.int64, device=device)
        hdl = symm_mem.rendezvous(buf, group=tp_group.device_group)
    except Exception as e:
        print(f"Q10B1_SDS: symmetric buffer failed ({e}); not used", flush=True)
        return False
    if hdl.multicast_ptr == 0:
        print("Q10B1_SDS: no multicast mapping; not used", flush=True)
        return False
    buf.zero_()
    torch.cuda.synchronize(device)
    dist.barrier(group=tp_group.cpu_group if hasattr(tp_group, "cpu_group") else tp_group.device_group)
    epoch = torch.zeros(1, dtype=torch.int32, device=device)
    # per-rank stream base for unseeded rows (31-bit halves: one int32 kernel signature)
    base = int.from_bytes(os.urandom(8), "little")
    return (buf, hdl, epoch, base & 0x7FFFFFFF, (base >> 32) & 0x7FFFFFFF)


def _dummies(device):
    d = _dummy.get(device)
    if d is None:
        d = _dummy[device] = (
            torch.ones(_RMAX, dtype=torch.int32, device=device),
            torch.ones(_RMAX, dtype=torch.float32, device=device),
            torch.zeros(_RMAX, dtype=torch.int64, device=device),
        )
    return d


def splits_for(width: int, rows: int) -> int:
    """Programs per row: the ll3 key_splits. rows * splits must stay <= _MAXN."""
    return key_splits(width)


def launch(
    logits: torch.Tensor,
    shard: VocabShard,
    nan_mode: int,
    args: Optional[SdsArgs],
    *,
    rank: int,
    world: int,
    mc_addr: int,
    uc_addr: int,
    epoch: torch.Tensor,
    base: tuple,
    splits: int,
    io: int = 0,
    poll: bool = True,
    poller_last: bool = False,
    out: Optional[tuple] = None,
    emu: int = 0,
):
    """One SDS launch (also the rig's entry): returns (tokens [rows] int64, qx [rows] fp32, logz [rows] fp32).
    emu = world > 0 (1-GPU rig): all ranks in one launch, rank r's shard = logits columns [r * valid, (r + 1) *
    valid), epoch [emu] int32, outputs [emu, rows]."""
    rows = logits.shape[0]
    dev = logits.device
    if io == 1 and world > 1 and poll and emu != world:
        # sdsrig1: per-rank spinning launches on one GPU deadlock unless every rank's kernel is co-resident, which
        # CUDA does not guarantee (lazy module load, kernel serialization); emulate the ranks inside one grid.
        raise ValueError("q10_sds IO=1 with world > 1 needs emu=world (all ranks in one launch)")
    if emu:
        assert shard.start == 0 and logits.shape[-1] >= emu * shard.valid and epoch.numel() >= emu, "emu layout"
    oshape = (emu, rows) if emu else (rows,)
    if out is None:
        out = (
            torch.empty(oshape, dtype=torch.int64, device=dev),
            torch.empty(oshape, dtype=torch.float32, device=dev),
            torch.empty(oshape, dtype=torch.float32, device=dev),
        )
    tokens, qx, logz = out
    tk_d, t_d, i64_d = _dummies(dev)
    if args is None:
        rs, topk, temp, tstride, seed, hpos, col_off, seeded, hadd = 0, tk_d, t_d, 1, i64_d, i64_d, 0, False, 0
    else:
        temp = args.temperatures
        tstride = temp.stride(0)
        seeded = args.seeds is not None
        rs, topk = 1, args.top_ks
        seed = args.seeds if seeded else i64_d
        hpos = args.positions if seeded else i64_d
        col_off = (args.draft_step * shard.vocab_size) & 0xFFFFFFFF
        hadd = args.hpos_add
    _sds_ll_kernel[(rows, splits, max(emu, 1))](
        logits,
        logits.stride(0),
        shard.start,
        shard.valid,
        shard.vocab_size,
        -(-shard.valid // splits),
        rs,
        topk,
        temp,
        tstride,
        seed,
        hpos,
        col_off,
        base[0],
        base[1],
        mc_addr,
        uc_addr,
        epoch,
        tokens,
        qx,
        logz,
        KEY_FLOOR=_KEY_FLOOR,
        BLOCK=max(256, triton.next_power_of_2(-(-shard.valid // splits))),
        NAN_MODE=nan_mode,
        RANK=rank,
        WORLD=world,
        MAXN=_MAXN,
        BLOCK_N=_MAXN,
        RMAX=_RMAX,
        LANES=_WARPS * 32,
        SPIN_LIMIT=_SPIN_LIMIT,
        SALT=_SALT,
        SEEDED=seeded,
        HPOS_ADD=hadd,
        IO=io,
        POLL=poll,
        POLLER_LAST=poller_last,
        ACC=io != 2,
        EMU=emu > 0,
        num_warps=_WARPS,
    )
    return tokens, qx, logz


def sds_select(
    logits: torch.Tensor,
    shard: VocabShard,
    tp_group,
    nan_mode: int,
    args: Optional[SdsArgs] = None,
) -> Optional[tuple]:
    """(tokens, q(X), logZ) of the draft point from this rank's shard, or None when the SDS exchange cannot take
    it (no multicast, rows * parts > 128, rows > 4). args None: rejection sampling off (argmax rows only)."""
    global _state
    rows = logits.shape[0]
    splits = splits_for(logits.shape[-1], rows)
    if not (0 < rows <= _RMAX and rows * splits <= _MAXN and logits.stride(-1) == 1 and tp_group.world_size <= 16):
        return None
    if _state is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # built by the eager warmups that precede every capture
        _state = _build(tp_group, logits.device)
    if _state is False:
        return None
    buf, hdl, epoch, blo, bhi = _state
    return launch(
        logits,
        shard,
        nan_mode,
        args,
        rank=hdl.rank,
        world=tp_group.world_size,
        mc_addr=hdl.multicast_ptr,
        uc_addr=hdl.buffer_ptrs[hdl.rank],
        epoch=epoch,
        base=(blo, bhi),
        splits=splits,
    )


def materialize_q(
    full_logits: torch.Tensor, temperatures: torch.Tensor, logz: torch.Tensor, fold: Optional[tuple] = None
) -> torch.Tensor:
    """[rows, V] FP32 q = exp(logits / T - logZ) over the gathered draft logits: the distribution the SDS draw
    came from, for the stock rejection-sampling verify (until H4 consumes the shards in place). fold (Q10H2 H1.1):
    SdsArgs.fold, the pass's position advance done by the same launch."""
    rows, v = full_logits.shape
    out = torch.empty((rows, v), dtype=torch.float32, device=full_logits.device)
    if rows:
        block = 4096
        i64_d = _dummies(full_logits.device)[2]
        pos, mrope, delta = fold if fold is not None else (i64_d, None, 0)
        _sds_q_kernel[(rows, -(-v // block))](
            full_logits, full_logits.stride(0), temperatures, temperatures.stride(0), logz, out, out.stride(0), v,
            pos, i64_d if mrope is None else mrope, 0 if mrope is None else mrope.stride(0), delta,
            BLOCK=block, ACC=full_logits.is_cuda, FOLD=fold is not None, WRITE_MROPE=mrope is not None, num_warps=8,
        )
    return out


def gather_q(
    logits: torch.Tensor, shard: VocabShard, tp_group, temperatures: torch.Tensor, logz: torch.Tensor,
    fold: Optional[tuple] = None,
):
    """q over the all-gathered shard logits, read in their own dtype (no FP32 logits copy, unlike
    sharded_verify.gather_full_logits)."""
    tp, rows = tp_group.world_size, logits.shape[0]
    out = torch.empty((tp,) + tuple(logits.shape), dtype=logits.dtype, device=logits.device)
    tp_group.all_gather_into_tensor(out.view(-1), logits.contiguous().view(-1))
    full = out.movedim(0, 1).reshape(rows, -1)[:, : shard.vocab_size]
    return materialize_q(full, temperatures, logz, fold)


def fold_ok(positions: torch.Tensor, mrope: Optional[torch.Tensor], rows: int) -> bool:
    """Q10H2 H1.1: the layouts the q launch's fold writes (one int64 position per row, mrope [3, rows] rows-contiguous,
    no storage shared with the positions)."""
    return (
        positions.dtype == torch.int64
        and positions.shape == (rows,)
        and positions.stride(0) == 1
        and (
            mrope is None
            or (
                mrope.dtype == torch.int64
                and mrope.shape == (3, rows)
                and mrope.stride(1) == 1
                and mrope.untyped_storage().data_ptr() != positions.untyped_storage().data_ptr()
            )
        )
    )


def h2_engaged(what: str, **kw):
    """One Q10H2_ENGAGED line per rank, site and arguments (warmup / capture time)."""
    key = ("h2", what) + tuple(sorted(kw.items()))
    if key not in _seen:
        _seen.add(key)
        import torch.distributed as dist

        rank = dist.get_rank() if dist.is_initialized() else 0
        args = " ".join(f"{k}={v}" for k, v in sorted(kw.items()))
        print(f"Q10H2_ENGAGED {what} {args} rank={rank}", flush=True)


def engaged(mode: str, rows: int, rs: bool, parts: int, rank: int):
    key = (mode, rows, rs)
    if key not in _seen:
        _seen.add(key)
        print(f"Q10B1_SDS_ENGAGED mode={mode} rows={rows} rs={int(rs)} parts={parts} rank={rank}", flush=True)


def capture_miss(mode: str, rows: int, rs: bool, why: str):
    key = ("miss", mode, rows, rs)
    if key not in _seen:
        _seen.add(key)
        print(f"Q10B1_SDS_CAPTURE_MISS mode={mode} rows={rows} rs={int(rs)} why={why}", flush=True)


def q38_preflight():
    """ovlpre compile hook: compile the SDS kernels (served IO, rs on, both NaN modes, seeded or not, BF16 and FP32
    shard logits) for one draft row, without launching."""
    dev = torch.device("cuda", torch.cuda.current_device())
    splits = key_splits(62080)
    i32 = torch.zeros(1, dtype=torch.int32, device=dev)
    i64 = torch.zeros(1, dtype=torch.int64, device=dev)
    f32 = torch.ones(1, dtype=torch.float32, device=dev)
    for dt in (torch.bfloat16, torch.float32):
        logits = torch.zeros((1, 62080), dtype=dt, device=dev)
        for nan_mode in (1, 2):
            for seeded in (False, True):
                _sds_ll_kernel.warmup(
                    logits, logits.stride(0), 0, 62080, 248320, -(-62080 // splits), 1, i32, f32, 1, i64, i64, 0,
                    12345, 67890, i64.data_ptr(), i64.data_ptr(), i32, i64, f32, f32,
                    KEY_FLOOR=_KEY_FLOOR, BLOCK=_KEY_BLOCK, NAN_MODE=nan_mode, RANK=0, WORLD=4, MAXN=_MAXN,
                    BLOCK_N=_MAXN, RMAX=_RMAX, LANES=_WARPS * 32, SPIN_LIMIT=_SPIN_LIMIT, SALT=_SALT, SEEDED=seeded,
                    HPOS_ADD=1 if nan_mode == 1 else 0, IO=0, POLL=True, POLLER_LAST=False, num_warps=_WARPS,
                    grid=(1, splits),
                )
        for fold, mr in ((False, False), (True, False), (True, True)):
            _sds_q_kernel.warmup(
                logits, 248320, f32, 1, f32, f32, 248320, 248320, i64, i64, 1, 1, BLOCK=4096, FOLD=fold,
                WRITE_MROPE=mr, num_warps=8, grid=(1, 61)
            )
