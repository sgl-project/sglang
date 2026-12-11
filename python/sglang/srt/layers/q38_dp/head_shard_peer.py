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


class PeerHeadShard:
    """Symmetric MNNVL buffers for one group. Collective: construct on every rank of the
    group in the same order, outside CUDA-graph capture."""

    def __init__(self, cpu_group, rank: int, world: int, max_rows: int, dim: int, max_k: int, device):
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
        size = self.idx_off + cand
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
        _push_rows_kernel[(NPROG_ROWS,)](
            hidden, rows, self.ep, self.base, self.stride, self.cnt_rows_off, self.hid_off,
            ME=me, G=G, D=D, BLOCK=1024, NPROG=NPROG_ROWS, num_warps=4,
        )
        gathered = self.own(self.hid_off, G * rows * D, torch.bfloat16).view(G * rows, D)
        logits = torch.mm(gathered, weight[me * shard : (me + 1) * shard].T)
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


def cpu_group_barrier(cpu_group):
    import torch.distributed as dist

    dist.barrier(group=cpu_group)
