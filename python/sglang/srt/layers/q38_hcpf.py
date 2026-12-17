"""LLHC2 form c (SGLANG_Q38_HC_PFOLD=1): the TEP4 decode HC write-back folded into the all-reduce epilogues.

A layer's read (mix) arms its write-back with (R, the read's gate partials, the next read's module). The next
all-reduce of that kind (attention: the TP sum; FFN: the decode MoE finalize all-reduce) runs its folded form
(hcpf_kern), which writes combined, y_w = bf16(combined * (1 + w)) and per-warp sums of squares besides y. The
write-back then hands (combined, y_w) on, and the next read runs the split-K down' / up' (hcpf_splitk: rstd from the
sums, xn = y_w * rstd in fp32, next gate partials: 16 slots when the next write-back folds too, else the served
[rows, 8, 4] layout). Captured decode calls of 1..8 rows only (SGLANG_Q38_HC_PFOLD_ROWS; t4d: rows 9-16 take split_k 8,
where a gate warp would load a 1280-column span); anything else (eager, other rows, a site whose operands do not fit) keeps the served path, and the arm is
dropped at the write-back. qwen4_exp's _HCPF handle is the q38_ab toggle.

HCK2 ARD (SGLANG_Q38_HC_ARD=1, read per call, q38_ab key): at an attention fold site whose split-K GEMM already
published (AR1 SR), tp_sum launches nothing; the next read's down' (hcpf_ard, 16 slots, split_k 16) polls the peers'
slot rows itself, sums in rank order and writes y, combined and y_w (bitwise the TP-sum fold -> down'). A read that
cannot take it (8 slots: its write-back stays served) launches the reduce-only TP-sum fold late into the same tensors.

DRAFTS1 (qwen4_exp passes the reads; keys read per call, q38_ab): the next read may be a terminal mixer (no
block_inject_weight: down' gets zero inject columns and its partials go unused), and entry() runs a read with no folded
write-back before it (the MTP layer's first) as yw_ss + down' / up'.
"""
from __future__ import annotations

import os

import torch

from sglang.kernels.ops.gemm import hcpf_kern as K
from sglang.kernels.ops.gemm import hcpf_splitk as FK

LO, HI = (int(v) for v in os.environ.get("SGLANG_Q38_HC_PFOLD_ROWS", "1:8").split(":"))
# 16: a folded read whose write-back is folded too writes one gate slot per down' split (640 columns) and the next
# P' sums 16; 8 keeps the served [rows, 8, 4] layout everywhere (down' then reads a 1280-column span per warp).
SLOTS = int(os.environ.get("SGLANG_Q38_HC_PFOLD_SLOTS", "16"))
assert SLOTS in K.NPINS, SLOTS
_arm = None  # (kind, rows, R, partials [rows, 32], next read's GatedResidual)
_out = None  # (y, combined, yw, ss, next read)
_pend = None  # (yw, ss, next read)
_seen: set = set()
_warm: set = set()
_ard_warm: set = set()  # (rows, npin, rank) with hcpf_ard compiled
_ARD_CNT: dict = {}  # device -> hcpf_ard reader counters (int32 [16], allocated outside capture)


def _ard_on() -> bool:
    return SLOTS == 16 and os.environ.get("SGLANG_Q38_HC_ARD", "0") == "1"


def _ard_maybe() -> bool:
    return SLOTS == 16 and (os.environ.get("SGLANG_Q38_HC_ARD", "0") == "1"
                            or "SGLANG_Q38_HC_ARD" in os.environ.get("SGLANG_Q38_AB_ARMS", ""))


def _ard_ok(hc, rows) -> bool:
    if SLOTS != 16 or not 1 <= rows <= 8:
        return False
    td, _ = _tactics(hc, rows)
    return td.mma_m == 64 and td.mma_n == 8 and td.split_k == 16


class _Ard:
    """An attention fold site left to the next read's down' (y / combined / y_w allocated, not yet written)."""

    __slots__ = ("op", "x", "slot", "R", "part", "normw", "y", "comb")

    def __init__(self, op, x, slot, R, part, normw, y, comb):
        self.op, self.x, self.slot, self.R, self.part, self.normw, self.y, self.comb = (
            op, x, slot, R, part, normw, y, comb)

    def late(self, yw):
        """The served reduce-only TP-sum fold into this site's tensors; returns its ss."""
        rows, op = self.x.shape[0], self.op
        ss = torch.empty((rows, K.NPP * K.HC), dtype=torch.float32, device=yw.device)
        K._tp_fold_fn(op.rank, self.part.shape[1] // K.HC, True, os.environ.get("SGLANG_Q38_HC_GE", "0") == "1")(
            self.x.data_ptr(), self.x.stride(0) * 2, self.y.data_ptr(), op.peers[0], op.peers[1], op.peers[2],
            op.peers[3], int(self.slot), self.R.data_ptr(), self.part.data_ptr(), self.normw.data_ptr(),
            self.comb.data_ptr(), yw.data_ptr(), ss.data_ptr(), op.state, int(rows), K.TA._stream())
        _say("ard-late", rows)
        return ss


def _say(site, rows):
    if (site, rows) not in _seen:
        _seen.add((site, rows))
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        print(f"HCPF_ENGAGED rank={rank} site={site} rows={rows}", flush=True)


def _tactics(hc, rows):
    from sglang.kernels.ops.gemm.hc_mix_splitk import _get_tactic, permute_pad_up_weight

    if hc._mix_up_weight_padded is None:
        hc._mix_up_weight_padded = permute_pad_up_weight(hc.input_mix_weight_up.weight.data, hc.hc_count)
    k = hc.hc_count * hc.hidden_size
    low = hc.input_mix_weight_down.weight.shape[0]
    td = _get_tactic(rows, low, k)
    tu = _get_tactic(rows, k, hc._mix_up_weight_padded.shape[1])
    return (FK.SplitKTactic(td.mma_m, td.mma_n, td.split_k, td.ab_stages),
            FK.SplitKTactic(tu.mma_m, tu.mma_n, tu.split_k, tu.ab_stages))


def _next_ok(hc, rows) -> bool:
    inj = hc._modules.get("block_inject_weight")  # None: a terminal mixer (DRAFTS1), zero inject columns
    if not (getattr(hc, "_jit_mix_ok", False) and hc.hc_count == K.HC and hc.hidden_size == K.H
            and rows <= hc._splitk_mix_max_rows and hc.config.hc_per_branch_norm
            and (inj is None or inj.weight.dtype == torch.bfloat16)
            and hc.hc_norm.weight.dtype == torch.bfloat16 and hc.params_dtype == torch.bfloat16):
        return False
    td, _ = _tactics(hc, rows)
    return td.mma_n == 8 and td.split_k in (8, 16)


_ZINJ: dict = {}  # device -> zero inject [4, 4 * H] for terminal mixers (allocated outside capture)


def _inject(hc):
    inj = hc._modules.get("block_inject_weight")
    if inj is not None:
        return inj.weight.data
    dev = hc.hc_norm.weight.device
    if dev not in _ZINJ:
        assert not torch.cuda.is_current_stream_capturing(), "HCPF terminal mixer: zero inject first built in capture"
        _ZINJ[dev] = torch.zeros((K.HC, K.HC * K.H), dtype=torch.bfloat16, device=dev)
    return _ZINJ[dev]


def _run_mix(yw, ss, hc, slots=K.NPIN):
    rows = yw.shape[0]
    td, tu = _tactics(hc, rows)
    from sglang.kernels.ops.gemm.hc_mix_splitk import _get_scratch

    w_down = hc.input_mix_weight_down.weight.data
    low = w_down.shape[0]
    t_pad = _get_scratch(low, yw.dtype, yw.device)
    rstd = torch.empty((rows, K.HC), dtype=torch.float32, device=yw.device)
    part = torch.empty((rows, slots * K.HC), dtype=torch.float32, device=yw.device)
    FK.run_splitk_dense_silu_fold(yw, w_down.T, t_pad[:rows, :low], True, td, 1.0 / hc.hc_count, ss, rstd,
                                  _inject(hc), part, npp=K.NPP, eps=hc.hc_norm.variance_epsilon, slots=slots)
    mixed = torch.empty((rows, hc.hidden_size), dtype=yw.dtype, device=yw.device)
    FK.run_splitk_dense_gate_fold(t_pad[:rows], hc._mix_up_weight_padded.T, yw, mixed, True, tu, 1.0 / hc.hc_count,
                                  hc.hc_count, rstd, k_real=low)
    return mixed, part


def _run_mix_ard(yw, ard, hc):
    """hcpf_ard down' (the TP sum + fold of `ard`'s site, then the served down') and the served up'."""
    from sglang.kernels.ops.gemm import hcpf_ard as A
    from sglang.kernels.ops.gemm.hc_mix_splitk import _get_scratch

    rows = yw.shape[0]
    td, tu = _tactics(hc, rows)
    w_down = hc.input_mix_weight_down.weight.data
    low = w_down.shape[0]
    t_pad = _get_scratch(low, yw.dtype, yw.device)
    rstd = torch.empty((rows, K.HC), dtype=torch.float32, device=yw.device)
    part = torch.empty((rows, 16 * K.HC), dtype=torch.float32, device=yw.device)
    A.run_splitk_dense_silu_ard(ard.x, ard.op.buffer[ard.slot], ard.R, ard.part, ard.normw, w_down.T,
                                t_pad[:rows, :low], td, 1.0 / hc.hc_count, rstd, hc.block_inject_weight.weight.data,
                                part, yw, ard.comb, ard.y, _ARD_CNT[yw.device], rank=ard.op.rank,
                                eps=hc.hc_norm.variance_epsilon, slots=16)
    mixed = torch.empty((rows, hc.hidden_size), dtype=yw.dtype, device=yw.device)
    FK.run_splitk_dense_gate_fold(t_pad[:rows], hc._mix_up_weight_padded.T, yw, mixed, True, tu, 1.0 / hc.hc_count,
                                  hc.hc_count, rstd, k_real=low)
    return mixed, part


def _ard_compile(R, hc):
    """Eager warmup: compile hcpf_ard for this row count (no launch: it would wait for a publish)."""
    from sglang.kernels.ops.gemm import hcpf_ard as A
    from sglang.kernels.ops.gemm.hc_mix_splitk import _get_scratch

    rows, dev = R.shape[0], R.device
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if dev not in _ARD_CNT:
        _ARD_CNT[dev] = A.ard_counter(dev)
    td, _ = _tactics(hc, rows)
    w_down = hc.input_mix_weight_down.weight.data
    low = w_down.shape[0]
    t_pad = _get_scratch(low, torch.bfloat16, dev)
    bf, f32 = torch.bfloat16, torch.float32
    for npin in sorted({K.NPIN, SLOTS}):
        A.run_splitk_dense_silu_ard(
            torch.zeros((rows, K.H), dtype=bf, device=dev), torch.zeros((4, 32 * K.H), dtype=bf, device=dev),
            torch.zeros((rows, K.HC * K.H), dtype=bf, device=dev), torch.zeros((rows, npin * K.HC), dtype=f32, device=dev),
            hc.hc_norm.weight.data, w_down.T, t_pad[:rows, :low], td, 1.0 / hc.hc_count,
            torch.zeros((rows, K.HC), dtype=f32, device=dev), hc.block_inject_weight.weight.data,
            torch.zeros((rows, 16 * K.HC), dtype=f32, device=dev), torch.zeros((rows, K.HC * K.H), dtype=bf, device=dev),
            torch.zeros((rows, K.HC * K.H), dtype=bf, device=dev), torch.zeros((rows, K.H), dtype=bf, device=dev),
            _ARD_CNT[dev], rank=rank, eps=hc.hc_norm.variance_epsilon, slots=16, compile_only=True)
        _ard_warm.add((rows, npin, rank))


def _slots(hc, rows) -> int:
    """SLOTS where down' has a split per slot (split_k 16 at rows <= 8 on the TEP tactic); else the served 8."""
    return SLOTS if SLOTS != K.NPIN and _tactics(hc, rows)[0].split_k % SLOTS == 0 else K.NPIN


def _will_arm(rows, next_hc) -> bool:
    return (LO <= rows <= HI and next_hc is not None and torch.cuda.is_current_stream_capturing()
            and _next_ok(next_hc, rows))


def arm(kind, R, part, next_hc):
    """Arm the write-back that follows this read; eager calls only compile the next read's kernels."""
    global _arm
    _arm = None
    rows = R.shape[0]
    if not (LO <= rows <= HI) or next_hc is None or not _next_ok(next_hc, rows):
        return
    if not torch.cuda.is_current_stream_capturing():
        _inject(next_hc)
        if rows not in _warm:  # eager warmup: compile down' / up' outside any capture
            _warm.add(rows)
            yw = torch.zeros((rows, K.HC * K.H), dtype=torch.bfloat16, device=R.device)
            for slots in {K.NPIN, _slots(next_hc, rows)}:
                _run_mix(yw, torch.ones((rows, K.NPP * K.HC), dtype=torch.float32, device=R.device), next_hc, slots)
        if kind == "attn" and _ard_maybe() and _ard_ok(next_hc, rows) and not any(k[0] == rows for k in _ard_warm):
            _ard_compile(R, next_hc)
        return
    wide = part is not None and part.numel() == rows * 16 * K.HC
    if (part is None or part.dtype != torch.float32 or part.numel() not in (rows * K.NPIN * K.HC, rows * 16 * K.HC)
            or not part.is_contiguous() or R.dtype != torch.bfloat16 or tuple(R.shape) != (rows, K.HC * K.H)
            or not R.is_contiguous()):
        if wide:
            raise RuntimeError("LLHC2 HC fold: 16-slot partials for a write-back that cannot fold")
        return
    _arm = (kind, rows, R, part.view(rows, -1), next_hc)


def wants(kind, rows) -> bool:
    return _arm is not None and _arm[0] == kind and _arm[1] == rows


def can_follow(rows, next_hc) -> bool:
    """DRAFTX1: an armed write-back can re-arm at `rows` (the rows a draft-extend prune keeps)."""
    return LO <= rows <= HI and next_hc is not None and _next_ok(next_hc, rows)


def follow_rows(kind, rows, R, part, next_hc) -> bool:
    """DRAFTX1: a draft-extend prune cut this read's rows (`rows` -> R.shape[0]) before its write-back; the armed
    write-back follows with the cut R / partials. True when re-armed in capture; eager calls compile, as arm does."""
    if not torch.cuda.is_current_stream_capturing():
        if can_follow(R.shape[0], next_hc):
            arm(kind, R, part, next_hc)
        return False
    if not wants(kind, rows):
        return False
    arm(kind, R, part, next_hc)
    if not wants(kind, R.shape[0]):
        raise RuntimeError("DRAFTX1: an armed write-back could not follow the prune to the kept rows")
    return True


def warm_finalize(comm, top_k, wdtype):
    for npin in {K.NPIN, SLOTS}:
        for ge in K.ge_variants():
            K._finalize_module(comm.world_size, top_k, wdtype, npin, ge)


def tp_sum(op, x, slot, pub=False):
    """pub (AR1 SR): the split-K GEMM already published x to the peers' slot; the folded TP sum runs reduce-only."""
    global _arm, _out
    (_, rows, R, part, nxt), _arm = _arm, None
    if pub and _ard_on() and (rows, part.shape[1] // K.HC, op.rank) in _ard_warm and _ard_ok(nxt, rows):
        assert op.takes(x) and 0 <= slot < K.TA.SLOTS and op.early and op.use_pdl and x.is_contiguous()
        y = torch.empty((rows, K.H), dtype=torch.bfloat16, device=x.device)
        comb = torch.empty((rows, K.HC * K.H), dtype=torch.bfloat16, device=x.device)
        yw = torch.empty_like(comb)
        _out = (y, comb, yw, _Ard(op, x, slot, R, part, nxt.hc_norm.weight.data, y, comb), nxt)
        _say("attn-ard", rows)
        return y
    y, comb, yw, ss = K.tp_sum_fold(op, x, slot, R, part, nxt.hc_norm.weight.data, pub)
    _out = (y, comb, yw, ss, nxt)
    _say("attn", rows)
    return y


def finalize(gemm2_out, idx, weights, shared, gate, comm):
    global _arm, _out
    (_, rows, R, part, nxt), _arm = _arm, None
    y, comb, yw, ss = K.finalize_fold(gemm2_out, idx, weights, shared, gate, comm, R, part, nxt.hc_norm.weight.data)
    _out = (y, comb, yw, ss, nxt)
    _say("ffn", rows)
    return y


def finalize_f(fin, weights, gate):
    """MOEC8 F form: the engine published its rows into the rings (q38_fin_f); the folded finalize is reduce-only."""
    global _arm, _out
    from sglang.kernels.ops.gemm import hcpf_finred as FR

    (_, rows, R, part, nxt), _arm = _arm, None
    ring, slot, tids = fin
    y, comb, yw, ss = FR.finred(ring.buffer, slot, tids, weights, gate, R, part, nxt.hc_norm.weight.data)
    _out = (y, comb, yw, ss, nxt)
    _say("ffn-f", rows)
    return y


def combine(block):
    """(combined, y_w) when `block` is the folded all-reduce's output; None otherwise (any arm is dropped)."""
    global _arm, _out, _pend
    out, _out, dropped, _arm = _out, None, _arm, None
    if out is None:
        if dropped is not None:
            if dropped[3].shape[1] != K.NPIN * K.HC:  # the served combine reads the [rows, 8, 4] layout only
                raise RuntimeError("LLHC2 HC fold: an armed write-back with 16-slot partials was not folded")
            _say("dropped-" + dropped[0], dropped[1])
        return None
    y = out[0]
    if block.data_ptr() != y.data_ptr() or block.shape != y.shape:
        raise RuntimeError("LLHC2 HC fold: the write-back's block output is not the folded all-reduce's output")
    _pend = (out[2], out[3], out[4])
    return out[1], out[2]


_ENTRY_WARM: set = set()


def entry(c, hc, next_hc):
    """DRAFTS1 site A: a read with no folded write-back before it (normalized_input None) as yw_ss + down' / up'.
    Returns (mixed, y_w, next gate partials [rows, slots, 4]) in capture; None otherwise (eager compiles)."""
    rows = c.shape[0]
    if not (LO <= rows <= HI and c.dim() == 2 and c.dtype == torch.bfloat16 and c.is_contiguous()
            and c.shape[1] == K.HC * K.H and _next_ok(hc, rows)):
        return None
    if not torch.cuda.is_current_stream_capturing():
        if rows not in _ENTRY_WARM:
            _ENTRY_WARM.add(rows)
            yw, ss = K.yw_ss(c, hc.hc_norm.weight.data)
            for slots in {K.NPIN, _slots(hc, rows)}:
                _run_mix(yw, ss, hc, slots)
        return None
    yw, ss = K.yw_ss(c, hc.hc_norm.weight.data)
    slots = _slots(hc, rows) if _will_arm(rows, next_hc) else K.NPIN
    mixed, part = _run_mix(yw, ss, hc, slots)
    _say("entry", rows)
    return mixed, yw, part.view(rows, slots, K.HC)


def mix(normed, hc, next_hc=None):
    """(mixed, next gate partials [rows, slots, 4]) when `normed` is a fold's y_w; None otherwise. `next_hc`: the
    read after this read's write-back (None: that write-back stays served), which picks the slot count."""
    global _pend
    pend, _pend = _pend, None  # a pend is for the very next read only; anything else leaves it stale
    if pend is None:
        return None
    yw, ss, nxt = pend
    ard = ss if isinstance(ss, _Ard) else None
    if normed is None or normed.data_ptr() != yw.data_ptr():
        if ard is not None:  # ARD: y / combined / y_w are still unwritten and the slot unread
            ard.late(yw)
        return None
    if nxt is not hc:
        raise RuntimeError("LLHC2 HC fold: y_w reached a read other than the one its write-back was armed for")
    slots = _slots(hc, yw.shape[0]) if _will_arm(yw.shape[0], next_hc) else K.NPIN
    if ard is not None and slots == 16:
        mixed, part = _run_mix_ard(yw, ard, hc)
    else:
        mixed, part = _run_mix(yw, ard.late(yw) if ard is not None else ss, hc, slots)
    _say("mix", yw.shape[0])
    # [rows, slots, 4]: a served write-back reads 2-D partials as extend gate totals and recomputes the gate from
    # residuals[1], which here is y_w, not xn (pf4/pf5 G1c and AL failure before PLE layers and the last layer)
    return mixed, part.view(part.shape[0], slots, K.HC)
