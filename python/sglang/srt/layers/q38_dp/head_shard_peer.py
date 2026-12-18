"""Peer-buffer LM-head shard (SGLANG_Q38_HEAD_SHARD_PEER): the TRT GroupShardedVerify idea on
SGLang's L6b head shard. Each rank stores its rows into every member's buffer with SM stores
(no NCCL), multiplies all rows by its V/G slice, keeps a local top-K, and stores each row's
candidates into the owner's buffer; the owner merges G*K candidates exactly as L6b does.

Ordering, no barriers between calls: one counter per buffer per rank, raised once per sending
CTA per call (red.release.sys) and awaited by the receiver as (calls done + 1) * G * NPROG.
A rank can only overwrite a peer's rows / candidates of call n after that peer has pushed the
next stage of call n, which it does after it has consumed them, so single buffers suffice.
The call count lives on the device (`ep`) so captured graphs replay correctly."""

import os

import torch
import triton
import triton.language as tl

# L49: the owner's merge re-sorts the G*K candidates, so the per-shard top-K need not be sorted.
_L49_UNSORTED = os.environ.get("SGLANG_Q38_HEAD_SHARD_UNSORTED", "0") == "1"
# L49: SGLANG_Q38_HEAD_SHARD_TOPK1=1 replaces the per-shard flashinfer top-K with l49_topk1 (one HBM pass, values equal; ties by column).
_L49_TOPK1 = os.environ.get("SGLANG_Q38_HEAD_SHARD_TOPK1", "0") == "1"
if _L49_TOPK1:
    from sglang.srt.layers.q38_dp.shard_topk1 import shard_topk as _shard_topk1
# L49: SGLANG_Q38_HEAD_SHARD_MERGE=1 merges the G*K candidates in one launch (l49_merge; values equal, ties by candidate order).
_L49_MERGE = os.environ.get("SGLANG_Q38_HEAD_SHARD_MERGE", "0") == "1"
_l49_merge_logged = False
if _L49_MERGE:
    from sglang.srt.layers.q38_dp.shard_merge import merge_candidates as _shard_merge_candidates
_l49_logged = False

NPROG_ROWS = 32  # CTAs of the row push (fixed: the counter target depends on it)
NPROG_CAND = 256  # CTAs of the candidate push and of the fused K=1 argmax push (one counter: same count)


@triton.jit
def _bar_sync():
    tl.inline_asm_elementwise("bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _signal_peers(addr0, stride, G: tl.constexpr):
    # thread t < G adds 1 (release, system scope) to the counter at member t: addr0 + t * stride
    g = tl.full((), G, tl.int32)
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32 %t;
            .reg .u64 %a, %w;
            .reg .pred %p;
            mov.u32 %t, %tid.x;
            setp.ge.u32 %p, %t, $3;
            @%p bra sig_end;
            cvt.u64.u32 %w, %t;
            mul.lo.u64 %w, %w, $2;
            add.u64 %a, $1, %w;
            red.release.sys.global.add.u64 [%a], 1;
            sig_end:
            mov.u32 $0, 0;
        }
        """,
        "=r,l,l,r",
        [addr0, stride, g],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_ge(addr, target):
    # thread 0 spins (acquire, system scope) until *addr >= target
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32 %t;
            .reg .u64 %v;
            .reg .pred %p;
            mov.u32 %t, %tid.x;
            setp.ne.u32 %p, %t, 0;
            @%p bra wait_end;
            wait_loop:
            ld.acquire.sys.global.u64 %v, [$1];
            setp.lt.u64 %p, %v, $2;
            @%p bra wait_loop;
            wait_end:
            mov.u32 $0, 0;
        }
        """,
        "=r,l,l",
        [addr, target],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _push_rows_kernel(
    x_ptr, rows, ep_ptr, base, stride, cnt_off, hid_off,
    ME: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, NPROG: tl.constexpr,
):
    """Row r of this rank's [rows, D] goes to member d's buffer at row ME*rows + r (all d)."""
    pid = tl.program_id(0)
    e = tl.load(ep_ptr)
    base = tl.cast(base, tl.int64)
    stride = tl.cast(stride, tl.int64)
    offs = tl.arange(0, BLOCK)
    for r in range(pid, rows, NPROG):
        for c0 in tl.static_range(0, D, BLOCK):
            m = c0 + offs < D
            v = tl.load(x_ptr + r * D + c0 + offs, mask=m)
            dst = (ME * rows + r).to(tl.int64) * D + c0 + offs
            for d in tl.static_range(G):
                p = (base + d * stride + hid_off).to(tl.pointer_type(tl.bfloat16))
                tl.store(p + dst, v, mask=m)
    _bar_sync()
    _signal_peers(base + cnt_off, stride, G)
    if pid == 0:
        _wait_ge(base + ME * stride + cnt_off, (e + 1) * G * NPROG)


@triton.jit
def _push_cand_kernel(
    val_ptr, idx_ptr, rows, ep_ptr, base, stride, cnt_off, val_off, idx_off, id_base,
    ME: tl.constexpr, G: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, NPROG: tl.constexpr,
):
    """Candidates of gathered row j (owner d = j // rows) go to d's [G, rows, K] at [ME, j % rows];
    ids are shifted by id_base (this rank's first vocab column). CTA 0 waits, then bumps ep."""
    pid = tl.program_id(0)
    e = tl.load(ep_ptr)
    base = tl.cast(base, tl.int64)
    stride = tl.cast(stride, tl.int64)
    n = G * rows * K
    for s in range(pid * BLOCK, n, NPROG * BLOCK):
        o = s + tl.arange(0, BLOCK)
        m = o < n
        v = tl.load(val_ptr + o, mask=m)
        i = tl.load(idx_ptr + o, mask=m).to(tl.int32) + id_base
        j = o // K
        k = o % K
        d = j // rows
        dst = ((ME * rows + (j % rows)) * K + k).to(tl.int64)
        peer = base + d.to(tl.int64) * stride
        tl.store((peer + val_off).to(tl.pointer_type(tl.float32)) + dst, v, mask=m)
        tl.store((peer + idx_off).to(tl.pointer_type(tl.int32)) + dst, i, mask=m)
    _bar_sync()
    _signal_peers(base + cnt_off, stride, G)
    if pid == 0:
        _wait_ge(base + ME * stride + cnt_off, (e + 1) * G * NPROG)
        _bar_sync()  # the rest of CTA 0 waits for thread 0 before ep moves on
        tl.store(ep_ptr, e + 1)


@triton.jit
def _argmax_push_kernel(
    logits_ptr, rows, S, ep_ptr, base, stride, cnt_off, val_off, idx_off, id_base, out_val, out_idx,
    ME: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr, NPROG: tl.constexpr, BR: tl.constexpr,
):
    """K=1 in one launch: argmax of each gathered row over this rank's S columns, pushed to the
    row's owner; CTA 0 then waits for all members and merges its own rows over the G slices."""
    pid = tl.program_id(0)
    e = tl.load(ep_ptr)
    base = tl.cast(base, tl.int64)
    stride = tl.cast(stride, tl.int64)
    offs = tl.arange(0, BLOCK)
    for j in range(pid, G * rows, NPROG):
        best_v = tl.full((BLOCK,), float("-inf"), tl.float32)
        best_i = tl.zeros((BLOCK,), tl.int32)
        for c0 in range(0, S, BLOCK):
            c = c0 + offs
            x = tl.load(logits_ptr + j.to(tl.int64) * S + c, mask=c < S, other=float("-inf")).to(tl.float32)
            up = x > best_v
            best_v = tl.where(up, x, best_v)
            best_i = tl.where(up, c, best_i)
        mv = tl.max(best_v, axis=0)
        mi = tl.min(tl.where(best_v == mv, best_i, 2147483647), axis=0)
        d = j // rows
        dst = (ME * rows + j % rows).to(tl.int64)
        peer = base + d.to(tl.int64) * stride
        tl.store((peer + val_off).to(tl.pointer_type(tl.float32)) + dst, mv)
        tl.store((peer + idx_off).to(tl.pointer_type(tl.int32)) + dst, mi + id_base)
    _bar_sync()
    _signal_peers(base + cnt_off, stride, G)
    if pid == 0:
        _wait_ge(base + ME * stride + cnt_off, (e + 1) * G * NPROG)
        _bar_sync()
        own = base + ME * stride
        r = tl.arange(0, BR)
        m = r < rows
        bv = tl.full((BR,), float("-inf"), tl.float32)
        bi = tl.zeros((BR,), tl.int32)
        for s in tl.static_range(G):
            v = tl.load((own + val_off).to(tl.pointer_type(tl.float32)) + s * rows + r, mask=m, other=float("-inf"))
            i = tl.load((own + idx_off).to(tl.pointer_type(tl.int32)) + s * rows + r, mask=m, other=0)
            up = v > bv
            bv = tl.where(up, v, bv)
            bi = tl.where(up, i, bi)
        tl.store(out_val + r, bv, mask=m)
        tl.store(out_idx + r, bi.to(tl.int64), mask=m)
        tl.store(ep_ptr, e + 1)


# MEGA2 Lamport path (SGLANG_Q38_HEAD_SHARD_LAMPORT=1, default on) for K=1 and for full logits. No counters, fences or
# cross-GPU atomics: each pushed word carries its own validity. Receivers poll their own buffer until no sentinel is
# left (bf16 -0.0 for rows and logits, all-ones for a packed (id, value) candidate), then reset what they consumed.
# Senders write -0.0 as +0.0 (equal value). A buffer is rewritten only by the next call, which a peer starts after its
# own previous call polled data this rank sent after resetting, so single buffers suffice.
_LAMPORT = os.environ.get("SGLANG_Q38_HEAD_SHARD_LAMPORT", "1") == "1"
_DIE_LOCAL = os.environ.get("SGLANG_Q38_HEAD_SHARD_DIE_LOCAL", "0") == "1"
LAM_ROWS_NP = int(os.environ.get("SGLANG_Q38_HEAD_SHARD_LAM_ROWS_NP", "64"))
LAM_NP = int(os.environ.get("SGLANG_Q38_HEAD_SHARD_LAM_NP", "256"))  # argmax: CTAs
LAM_IPC = int(os.environ.get("SGLANG_Q38_HEAD_SHARD_LAM_IPC", "1"))  # argmax: (row, chunk) items a CTA loads at once
LAM_CW = int(os.environ.get("SGLANG_Q38_HEAD_SHARD_LAM_CW", "8192"))  # argmax: columns an item
LAM_WARPS = int(os.environ.get("SGLANG_Q38_HEAD_SHARD_LAM_WARPS", "8"))
LAM_LG_NP = int(os.environ.get("SGLANG_Q38_HEAD_SHARD_LAM_LG_NP", "0"))  # logits: CTAs (0: one per SM)
LAM_LG_CW = int(os.environ.get("SGLANG_Q38_HEAD_SHARD_LAM_LG_CW", "4096"))  # logits: columns an item
# Full-logits rows (draft decode rows under rejection sampling); 0 = no logits buffer
LAM_LG_ROWS = int(os.environ.get("SGLANG_Q38_HEAD_SHARD_LOGITS_ROWS", "96"))
LAM_MAXNCH = 32  # candidate slots a row per member
# Every CTA that polls must be co-resident with the CTAs (here and on peers) whose pushes it waits for, so grids whose
# CTAs all poll stay at one CTA per SM (_sms()); in the argmax kernel only the first `rows` CTAs poll.
_SMS = []


def _sms():
    if not _SMS:
        _SMS.append(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    return _SMS[0]
NEG0 = -32768  # bf16 -0.0 bits as int16
_NEG0 = tl.constexpr(NEG0)
_NEG4 = tl.constexpr(-0x7FFF7FFF7FFF8000)  # four bf16 -0.0 in one int64 word (0x8000800080008000)


@triton.jit
def _ld_sys(addr):
    # relaxed system-scope 64-bit load per element (addr: int64 addresses); never cached or hoisted
    return tl.inline_asm_elementwise("ld.relaxed.sys.global.b64 $0, [$1];", "=l,l", [addr], dtype=tl.int64,
                                     is_pure=False, pack=1)


@triton.jit
def _has_neg0(w):
    # w: int64 words of four bf16 each; true where any of the four is -0.0
    return (((w & 0xFFFF) == 0x8000) | (((w >> 16) & 0xFFFF) == 0x8000) | (((w >> 32) & 0xFFFF) == 0x8000)
            | (((w >> 48) & 0xFFFF) == 0x8000))


@triton.jit
def _lam_rows_kernel(
    x_ptr, stage_ptr, rows, base, stride, hid_off,
    ME: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, NPROG: tl.constexpr,
):
    """Row r of this rank's [rows, D] goes to every member's buffer at row ME*rows + r; then this rank's G*rows
    gathered rows are polled, copied to stage and reset to -0.0."""
    pid = tl.program_id(0)
    base = tl.cast(base, tl.int64)
    stride = tl.cast(stride, tl.int64)
    offs = tl.arange(0, BD)
    m = offs < D
    neg = tl.full((BD,), _NEG0, tl.int16)
    for r in range(pid, rows, NPROG):
        v = tl.load(x_ptr + r.to(tl.int64) * D + offs, mask=m, other=0.0).to(tl.int16, bitcast=True)
        v = tl.where(v == neg, tl.zeros_like(v), v)
        dst = (ME * rows + r).to(tl.int64) * D + offs
        for d in tl.static_range(G):
            tl.store((base + d * stride + hid_off).to(tl.pointer_type(tl.int16)) + dst, v, mask=m)
    # receive in int64 words (four bf16): stage_ptr is the int64 view of the [G*max_rows, D] stage
    own_a = base + ME * stride + hid_off
    own = own_a.to(tl.pointer_type(tl.int64))
    offw = tl.arange(0, BD // 4)
    mw = offw < D // 4
    neg4 = tl.full((BD // 4,), _NEG4, tl.int64)
    for j in range(pid, G * rows, NPROG):
        o = j.to(tl.int64) * (D // 4) + tl.where(mw, offw, 0)
        w = _ld_sys(own_a + o * 8)
        bad = tl.sum((mw & _has_neg0(w)).to(tl.int32), axis=0)
        while bad > 0:
            w = _ld_sys(own_a + o * 8)
            bad = tl.sum((mw & _has_neg0(w)).to(tl.int32), axis=0)
        tl.store(stage_ptr + o, w, mask=mw)
        tl.debug_barrier()
        tl.store(own + o, neg4, mask=mw)


@triton.jit
def _lam_argmax_kernel(
    logits_ptr, rows, S, base, stride, cand_off, id_base, out_val, out_idx,
    ME: tl.constexpr, G: tl.constexpr, NCH: tl.constexpr, CW: tl.constexpr, IPC: tl.constexpr, NP: tl.constexpr,
    GN: tl.constexpr,
):
    """K=1: item (j, c) is the max of gathered row j over this rank's columns [c*CW, (c+1)*CW) and its lowest column,
    packed (id << 32 | value bits) into the owner's slot [ME, j % rows, c]. Each owned row then merges its G*NCH
    slots: the max value, lowest global id among equal maxima (torch's first argmax; a NaN never wins)."""
    pid = tl.program_id(0)
    base = tl.cast(base, tl.int64)
    stride = tl.cast(stride, tl.int64)
    total = G * rows * NCH
    it = tl.arange(0, IPC)
    col = tl.arange(0, CW)
    for g0 in range(pid * IPC, total, NP * IPC):
        item = g0 + it
        ok = item < total
        j = item // NCH
        c = item % NCH
        cols = c[:, None] * CW + col[None, :]
        mk = ok[:, None] & (cols < S)
        x = tl.load(logits_ptr + j[:, None].to(tl.int64) * S + cols, mask=mk, other=float("-inf")).to(tl.float32)
        x = tl.where(x == x, x, float("-inf"))
        mv = tl.max(x, axis=1)
        mi = tl.min(tl.where(mk & (x == mv[:, None]), cols, 2147483647), axis=1)
        mi = tl.where(mi == 2147483647, 0, mi)
        w = ((mi + id_base).to(tl.int64) << 32) | (mv.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF)
        slot = ((ME * rows + j % rows) * NCH + c).to(tl.int64)
        dst = (base + (j // rows).to(tl.int64) * stride + cand_off).to(tl.pointer_type(tl.int64)) + slot
        tl.store(dst, w, mask=ok)
    q = tl.arange(0, GN)
    qm = q < G * NCH
    own_a = base + ME * stride + cand_off
    own = own_a.to(tl.pointer_type(tl.int64))
    for r in range(pid, rows, NP):
        o = tl.where(qm, ((q // NCH) * rows + r) * NCH + q % NCH, 0).to(tl.int64)
        a = own + o
        w = _ld_sys(own_a + o * 8)
        bad = tl.sum((qm & (w == -1)).to(tl.int32), axis=0)
        while bad > 0:
            w = _ld_sys(own_a + o * 8)
            bad = tl.sum((qm & (w == -1)).to(tl.int32), axis=0)
        # the [GN] slots are replicated over the warps, each polling on its own: no warp may reset them while
        # another still waits (it would spin on the sentinel forever)
        tl.debug_barrier()
        idx = (w >> 32).to(tl.int32)
        val = tl.where(qm, (w & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True), float("-inf"))
        mv = tl.max(val, axis=0)
        mi = tl.min(tl.where(qm & (val == mv), idx, 2147483647), axis=0)
        tl.store(out_val + r, mv)
        tl.store(out_idx + r, mi.to(tl.int64))
        tl.store(a, tl.full((GN,), -1, tl.int64), mask=qm)


@triton.jit
def _lam_logits_kernel(
    logits_ptr, out_ptr, rows, S, V, base, stride, lg_off,
    ME: tl.constexpr, G: tl.constexpr, CW: tl.constexpr, NP: tl.constexpr,
):
    """Full logits: gathered row j's [S] slice goes to owner j // rows at [j % rows, ME*S:(ME+1)*S] of its [rows, V];
    then this rank's [rows, V] is polled chunk by chunk, copied to out and reset to -0.0."""
    pid = tl.program_id(0)
    base = tl.cast(base, tl.int64)
    stride = tl.cast(stride, tl.int64)
    col = tl.arange(0, CW)
    neg = tl.full((CW,), _NEG0, tl.int16)
    ns = tl.cdiv(S, CW)
    for t in range(pid, G * rows * ns, NP):
        j = t // ns
        cols = (t % ns) * CW + col
        m = cols < S
        v = tl.load(logits_ptr + j.to(tl.int64) * S + cols, mask=m, other=0.0).to(tl.int16, bitcast=True)
        v = tl.where(v == neg, tl.zeros_like(v), v)
        dst = (base + (j // rows).to(tl.int64) * stride + lg_off).to(tl.pointer_type(tl.int16))
        tl.store(dst + (j % rows).to(tl.int64) * V + ME * S + cols, v, mask=m)
    # receive in int64 words (four bf16; V % 4 == 0): out_ptr is the int64 view of the [rows, V] output
    own_a = base + ME * stride + lg_off
    own = own_a.to(tl.pointer_type(tl.int64))
    V4 = V // 4
    colw = tl.arange(0, CW // 4)
    neg4 = tl.full((CW // 4,), _NEG4, tl.int64)
    nv = tl.cdiv(V4, CW // 4)
    for t in range(pid, rows * nv, NP):
        r = t // nv
        cw = (t % nv) * (CW // 4) + colw
        m = cw < V4
        o = r.to(tl.int64) * V4 + tl.where(m, cw, 0)
        w = _ld_sys(own_a + o * 8)
        bad = tl.sum((m & _has_neg0(w)).to(tl.int32), axis=0)
        while bad > 0:
            w = _ld_sys(own_a + o * 8)
            bad = tl.sum((m & _has_neg0(w)).to(tl.int32), axis=0)
        tl.store(out_ptr + o, w, mask=m)
        tl.debug_barrier()
        tl.store(own + o, neg4, mask=m)


class PeerHeadShard:
    """Symmetric MNNVL buffers for one group. Collective: construct on every rank of the
    group in the same order, outside CUDA-graph capture."""

    def __init__(self, cpu_group, rank: int, world: int, max_rows: int, dim: int, max_k: int, device, vocab: int = 0):
        from flashinfer.comm.mnnvl import SymmDeviceMemory

        from sglang.srt.layers.moe.token_dispatcher.flashinfer_utils import (
            TorchDistributedCommBackend,
        )

        self.rank, self.world, self.dim, self.max_rows, self.max_k = rank, world, dim, max_rows, max_k
        hid = world * max_rows * dim * 2
        cand = world * max_rows * max_k * 4
        self.cnt_rows_off = 0
        self.cnt_cand_off = 64
        self.hid_off = 1024
        self.val_off = self.hid_off + (hid + 1023) // 1024 * 1024
        self.idx_off = self.val_off + (cand + 1023) // 1024 * 1024
        # Lamport regions (sentinel-filled below): gathered rows, packed K=1 candidates, full logits
        self.lam_hid_off = self.idx_off + (cand + 1023) // 1024 * 1024
        self.lam_cand_off = self.lam_hid_off + (hid + 1023) // 1024 * 1024
        lam_cand = world * max_rows * LAM_MAXNCH * 8
        self.lam_lg_off = self.lam_cand_off + (lam_cand + 1023) // 1024 * 1024
        self.vocab = vocab
        self.lg_rows = LAM_LG_ROWS if vocab else 0
        size = self.lam_lg_off + self.lg_rows * vocab * 2
        self.mem = SymmDeviceMemory(
            size, world, rank, torch.cuda.current_device(),
            comm_backend_for_handle_transfer=TorchDistributedCommBackend(cpu_group),
            enable_multicast=False, allocate_signal_pads=False,
        )
        ptrs = self.mem.uc_ptrs
        self.base = int(ptrs[0])
        self.stride = int(ptrs[1] - ptrs[0]) if world > 1 else 0
        assert all(int(p) == self.base + i * self.stride for i, p in enumerate(ptrs))
        own = int(ptrs[rank])
        from flashinfer.comm.mnnvl import create_tensor_from_cuda_memory

        self.own_bytes = create_tensor_from_cuda_memory(own, (size,), torch.uint8, torch.cuda.current_device())
        self.own_bytes.zero_()
        self.own(self.lam_hid_off, world * max_rows * dim, torch.int16).fill_(NEG0)
        self.own(self.lam_cand_off, world * max_rows * LAM_MAXNCH, torch.int64).fill_(-1)
        self.own(self.lam_lg_off, self.lg_rows * vocab, torch.int16).fill_(NEG0)
        self.stage = torch.empty((world * max_rows, dim), dtype=torch.bfloat16, device=device)
        torch.cuda.synchronize()
        cpu_group_barrier(cpu_group)
        self.ep = torch.zeros(1, dtype=torch.int64, device=device)

    def own(self, off, numel, dtype):
        nbytes = numel * torch.tensor([], dtype=dtype).element_size()
        return self.own_bytes[off : off + nbytes].view(dtype)

    def topk(self, hidden: torch.Tensor, weight: torch.Tensor, k: int):
        """Same contract as L6b head_shard_topk: exact top-k (fp32 values, int64 ids,
        descending) of hidden @ weight.T for this rank's rows."""
        G, me, D = self.world, self.rank, self.dim
        rows = hidden.shape[0]
        assert rows <= self.max_rows and k <= self.max_k and hidden.is_contiguous()
        shard = weight.shape[0] // G
        if k == 1 and _LAMPORT and triton.cdiv(shard, LAM_CW) <= LAM_MAXNCH and rows <= min(LAM_NP, _sms()):
            logits = self._lam_gemm(hidden, weight, rows, shard)
            out_val = torch.empty((rows, 1), dtype=torch.float32, device=hidden.device)
            out_idx = torch.empty((rows, 1), dtype=torch.int64, device=hidden.device)
            nch = triton.cdiv(shard, LAM_CW)
            _lam_argmax_kernel[(LAM_NP,)](
                logits, rows, shard, self.base, self.stride, self.lam_cand_off, me * shard, out_val, out_idx,
                ME=me, G=G, NCH=nch, CW=LAM_CW, IPC=LAM_IPC, NP=LAM_NP, GN=triton.next_power_of_2(G * nch),
                num_warps=LAM_WARPS,
            )
            return out_val, out_idx
        _push_rows_kernel[(NPROG_ROWS,)](
            hidden, rows, self.ep, self.base, self.stride, self.cnt_rows_off, self.hid_off,
            ME=me, G=G, D=D, BLOCK=1024, NPROG=NPROG_ROWS, num_warps=4,
        )
        gathered = self.own(self.hid_off, G * rows * D, torch.bfloat16).view(G * rows, D)
        logits = _shard_mm(gathered, weight, me, G, shard)
        if k == 1:
            out_val = torch.empty((rows, 1), dtype=torch.float32, device=hidden.device)
            out_idx = torch.empty((rows, 1), dtype=torch.int64, device=hidden.device)
            _argmax_push_kernel[(NPROG_CAND,)](
                logits, rows, shard, self.ep, self.base, self.stride, self.cnt_cand_off,
                self.val_off, self.idx_off, me * shard, out_val, out_idx,
                ME=me, G=G, BLOCK=2048, NPROG=NPROG_CAND, BR=triton.next_power_of_2(max(rows, 16)), num_warps=8,
            )
            return out_val, out_idx
        if k == 1:
            val, idx = logits.max(dim=-1, keepdim=True)
            val = val.float()
        else:
            from flashinfer import top_k as _top_k

            global _l49_logged
            if _L49_TOPK1:
                if not _l49_logged:
                    print(f"L49_SHARD_TOPK1_ENGAGED rows={logits.shape[0]} cols={logits.shape[1]} k={k}", flush=True)
                    _l49_logged = True
                val, idx = _shard_topk1(logits, k)
            elif _L49_UNSORTED and not _l49_logged:
                print(f"L49_SHARD_UNSORTED_ENGAGED rows={logits.shape[0]} cols={logits.shape[1]} k={k}", flush=True)
                _l49_logged = True
            if not _L49_TOPK1:
                val, idx = _top_k(logits, k, sorted=not _L49_UNSORTED, deterministic=False)  # bf16 in, no float copy
                val = val.float()
        val = val.contiguous()
        idx = idx.to(torch.int32).contiguous()
        _push_cand_kernel[(NPROG_CAND,)](
            val, idx, rows, self.ep, self.base, self.stride, self.cnt_cand_off,
            self.val_off, self.idx_off, me * shard,
            ME=me, G=G, K=k, BLOCK=1024, NPROG=NPROG_CAND, num_warps=4,
        )
        cand_val = self.own(self.val_off, G * rows * k, torch.float32).view(G, rows, k)
        cand_id = self.own(self.idx_off, G * rows * k, torch.int32).view(G, rows, k)
        if _L49_MERGE and k > 1:
            global _l49_merge_logged
            if not _l49_merge_logged:
                print(f"L49_SHARD_MERGE_ENGAGED rows={rows} G={G} k={k}", flush=True)
                _l49_merge_logged = True
            return _shard_merge_candidates(cand_val, cand_id, k)
        cand_val = cand_val.permute(1, 0, 2).reshape(rows, G * k)
        cand_id = cand_id.permute(1, 0, 2).reshape(rows, G * k)
        if k == 1:
            pos = cand_val.argmax(dim=-1, keepdim=True)
            return cand_val.gather(1, pos), cand_id.gather(1, pos).to(torch.int64)
        v, pos = torch.topk(cand_val, k, dim=-1)
        return v, cand_id.gather(1, pos).to(torch.int64)

    def _lam_gemm(self, hidden: torch.Tensor, weight: torch.Tensor, rows: int, shard: int) -> torch.Tensor:
        """Lamport row exchange, then this rank's vocab slice for all G*rows gathered rows: [G*rows, shard]."""
        G, me, D = self.world, self.rank, self.dim
        np_ = min(LAM_ROWS_NP, _sms())
        _lam_rows_kernel[(np_,)](
            hidden, self.stage.view(torch.int64), rows, self.base, self.stride, self.lam_hid_off,
            ME=me, G=G, D=D, BD=triton.next_power_of_2(D), NPROG=np_, num_warps=4,
        )
        return _shard_mm(self.stage[: G * rows], weight, me, G, shard)

    def can_logits(self, rows: int) -> bool:
        return _LAMPORT and 0 < rows <= self.lg_rows

    def logits(self, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """hidden @ weight.T for this rank's rows, [rows, V] bf16, computed vocab-sharded across the group (each
        rank reads 1/G of the head); same values as the unsharded bf16 GEMM up to accumulation order."""
        G, me = self.world, self.rank
        rows = hidden.shape[0]
        V = weight.shape[0]
        assert self.can_logits(rows) and V == self.vocab and hidden.is_contiguous()
        shard = V // G
        lg = self._lam_gemm(hidden, weight, rows, shard)
        out = torch.empty((rows, V), dtype=torch.bfloat16, device=hidden.device)
        np_ = min(LAM_LG_NP or _sms(), _sms())
        _lam_logits_kernel[(np_,)](
            lg, out.view(torch.int64), rows, shard, V, self.base, self.stride, self.lam_lg_off,
            ME=me, G=G, CW=LAM_LG_CW, NP=np_, num_warps=8,
        )
        return out


def _shard_mm(x: torch.Tensor, weight: torch.Tensor, me: int, G: int, shard: int) -> torch.Tensor:
    """x @ weight[me*shard:(me+1)*shard].T; from the die-split copy under SGLANG_Q38_HEAD_SHARD_DIE_LOCAL."""
    if _DIE_LOCAL:
        from sglang.srt.layers import q38_lmhead_die_local

        out = q38_lmhead_die_local.shard_matmul(x, weight, me, G)
        if out is not None:
            return out
    return torch.mm(x, weight[me * shard : (me + 1) * shard].T)


def cpu_group_barrier(cpu_group):
    import torch.distributed as dist

    dist.barrier(group=cpu_group)
