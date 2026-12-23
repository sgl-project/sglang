# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/collectives/fused/moe_finalize_sharded/gfx950.py at 6f4f919e0 (MIT); see kernels/README.md.
"""MoE finalize of column-sharded slot rows, on gfx950.

With tensor-parallel experts each rank computes the down projection for its ``C = H / W`` output columns of every
routed slot, so it holds columns ``[rank * C, (rank + 1) * C)`` of each slot row. The finalize's RMSNorm needs every
slot row's sum of squares over all ``H`` columns. This op computes each slot's partial sum over the rank's columns,
exchanges those ``T * top_k`` numbers with the other ranks, and then finalizes its own columns, so the slot rows
themselves never cross the links.

One program per token, which reads the token's slot rows one at a time. Rows of up to 2048 columns with at most 64
partial words a token are reduced on 4 waves in pinned layouts (``row_layout``, ``word_layout``), so
``tpmoe_mxfp4``'s finalize gets the same bits. Each partial travels in a 64-bit word that holds the
call's tag in the low half and the partial's bits in the high half (as in ``all_reduce_norm_residual_norm``), written
into every rank's uncached peer-mapped word buffer; the program polls its own buffer until the token's words of every
rank carry this call's tag. Programs wait only for the same token on other ranks, never for other programs of their own
launch.
With ``accumulate="fp32"`` the weighted slot sum stays in FP32 and is rounded to BF16 once (the contract of SGLang's HIP
TP-expert finalize); the default rounds each slot's normalized value and its weighted contribution as ``moe_finalize``.
The tags count the calls per token on the device (skipping 0, the value of a cleared word); consecutive calls use
alternate halves of the buffer, because a rank that has finished a call can already write its next words while a
slower rank still polls the current ones. The wait is bounded (``timeout_s``, ``trap``): see the workspace's error word
in ``all_reduce``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from sglang.kernels.ops.communication import tlx_all_reduce as comm

MAX_TOKENS: tl.constexpr = tl.constexpr(comm.WORD_TOKENS)
MAX_TOPK: tl.constexpr = tl.constexpr(comm.WORD_TOPK)
# Rows of at most this many columns, with at most 64 partial words per token (ranks x padded slots), are reduced in the
# pinned layouts below on 4 waves, which a 4-wave kernel that finalizes the same rows (``tpmoe_mxfp4``)
# reproduces bit for bit; other shapes keep the default layouts.
PINNED_MAX_C = 2048
PINNED_MAX_WORDS = 64
ACCUMULATE = ("bf16", "fp32")


@triton.constexpr_function
def row_layout(C):
    """A [C] slot row of a 4-wave program: lanes over columns 0 .. 63, the waves over the next columns when there are
    at least 4 x 512 columns (else each wave holds the whole row), registers over the rest."""
    warps = [64, 128] if C >= 2048 else [0, 0]
    first = 256 if C >= 2048 else 64
    regs = [first << i for i in range((C // first).bit_length() - 1)]
    return tlx.layout(shape=(tuple([2] * 8), tuple([2] * len(regs))),
                      stride=(tuple([1 << i for i in range(6)] + warps), tuple(regs)))


@triton.constexpr_function
def word_layout(W, KP):
    """[W, KP] partial words of a 4-wave program: lanes over the slots, then the ranks; every wave holds them all."""
    lanes = [1 << i for i in range(KP.bit_length() - 1)] + [KP << i for i in range(W.bit_length() - 1)]
    assert len(lanes) <= 6, "at most 64 partial words"
    lanes += [0] * (6 - len(lanes))
    return tlx.layout(shape=(tuple([2] * 8), ()), stride=(tuple(lanes + [0, 0]), ()))


@triton.jit
def sq(x):
    """x * x as its own rounded product: a multiply the compiler cannot contract into the adds of a reduction, so every
    kernel that sums the same squares in the same order gets the same bits."""
    return tl.inline_asm_elementwise("v_mul_f32 $0, $1, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _sum_sq(n, C: tl.constexpr, PINNED: tl.constexpr):
    """Sum of squares of a slot row, reduced in ``row_layout`` when pinned."""
    if PINNED:
        n = tlx.require_layout(n, row_layout(C), pin=True)
    return tl.sum(sq(n))


@triton.jit
def _weighted_add(acc, n, scale, s, FP32_ACC: tl.constexpr):
    """Slot row ``n`` (normalized by ``scale``, weighted by ``s``) added to the running sum ``acc``: with ``FP32_ACC``
    one FP32 fused multiply-add by ``scale * s`` (explicit, so every kernel that finalizes the rows rounds alike),
    else with ``moe_finalize``'s BF16 roundings of the normalized value and of the contribution."""
    if FP32_ACC:
        return tl.fma(n, scale * s, acc)
    else:
        y = (n * scale).to(tl.bfloat16).to(tl.float32)
        return acc + (y * s).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _normed_row(SLOTS, row, c, w, HAS_NORM_W: tl.constexpr, C: tl.constexpr):
    x = tl.load(SLOTS + row.to(tl.int64) * C + c).to(tl.float32)
    if HAS_NORM_W:
        x = (x * w).to(tl.bfloat16).to(tl.float32)
    return x


@triton.jit
def next_tag(tag):
    """The call tag after ``tag``: an int32 count that wraps after 2^32 calls and skips 0, the value of a cleared word
    (from 0xFFFFFFFF to 2, so the halves still alternate). The same in every lane: marked uniform, as the compare would
    otherwise make every buffer access that the tag offsets a waterfall loop."""
    tag = tag + 1
    return tlx.assume_uniform(tag + (tag == 0).to(tl.int32) * 2)


@triton.jit(do_not_specialize=["rank"])
def _finalize_sharded_kernel(SLOTS, WEIGHTS, NORM_W, OUT, WORD_PTRS, TAGS, ERR, ERR_PTRS, rank, eps, gain,
                             H: tl.constexpr, C: tl.constexpr, K: tl.constexpr, K_PAD: tl.constexpr, W: tl.constexpr,
                             HAS_NORM_W: tl.constexpr, PINNED: tl.constexpr, FP32_ACC: tl.constexpr,
                             MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr, TRAP: tl.constexpr, NW: tl.constexpr):
    failed = comm.entry_failed(ERR, NW)
    t = tl.program_id(0)
    k = tl.arange(0, K_PAD)
    c = tl.arange(0, C)
    kmask = k < K
    if HAS_NORM_W:
        w = (tl.load(NORM_W + rank * C + c).to(tl.float32) + gain).to(tl.bfloat16).to(tl.float32)
    else:
        w = tl.zeros((C, ), tl.float32)
    # Row by row: every thread keeps all the slots of its columns, so the slot-ordered sum below stays in registers.
    partial = tl.zeros((K_PAD, ), tl.float32)
    for kk in tl.static_range(K):
        n = _normed_row(SLOTS, t * K + kk, c, w, HAS_NORM_W, C)
        partial = tl.where(k == kk, _sum_sq(n, C, PINNED), partial)
    tag = next_tag(tl.load(TAGS + t))
    word = (partial.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (tag.to(tl.int64) & 0xFFFFFFFF)
    # Word (call parity, source rank, token, slot) of every rank's buffer.
    half = (tag & 1).to(tl.int64) * (W * MAX_TOKENS * MAX_TOPK)
    peers = tl.load(WORD_PTRS + tl.arange(0, W)).to(tl.pointer_type(tl.int64)) + half
    slot_off = (rank * MAX_TOKENS + t) * MAX_TOPK + k
    # A system-scope store goes out over the links at once (as the all-reduce's signals do).
    tl.atomic_store(peers[:, None] + slot_off[None, :], tl.broadcast_to(word[None, :], (W, K_PAD)), mask=kmask[None, :],
                    sem="relaxed", scope="sys")
    own = tl.load(WORD_PTRS + rank).to(tl.pointer_type(tl.int64)) + half
    src = own + (tl.arange(0, W)[:, None] * MAX_TOKENS + t) * MAX_TOPK + k[None, :]
    # The first read is the loop's only consumer (with a second use the compiler may issue it twice).
    words = tl.load(src, mask=kmask[None, :], other=0, volatile=True)
    n = 0
    late = failed * 2
    st = 1
    t0 = tl.to_tensor(0).to(tl.int64)
    while (st == 1) & (n < MAX_SPINS):
        # The poll state (see ``comm.poll_late``) over every word; at most 64 words, which every warp reads.
        st = comm.program_max(tl.max(tl.where(kmask[None, :],
                                              words.to(tl.int32) != tag, False).to(tl.int32) | late), NW)
        if st == 1:
            words = tl.load(src, mask=kmask[None, :], other=0, volatile=True)
            n += 1
            late, t0 = comm.poll_late(t0, n, ERR, TIMEOUT, NW)
    if st != 0:
        comm.fail(ERR_PTRS, W, TRAP)
    parts = (words >> 32).to(tl.int32).to(tl.float32, bitcast=True)
    if PINNED:
        parts = tlx.require_layout(parts, word_layout(W, K_PAD), pin=True)
    total = tl.sum(parts, axis=0)
    scale = tl.rsqrt(total / H + eps)
    s = tl.load(WEIGHTS + t * K + k, mask=kmask, other=0.0)
    acc = tl.zeros((C, ), tl.float32)
    for kk in tl.static_range(K):
        n = _normed_row(SLOTS, t * K + kk, c, w, HAS_NORM_W, C)
        acc = _weighted_add(acc, n, tl.sum(tl.where(k == kk, scale, 0.0)), tl.sum(tl.where(k == kk, s, 0.0)), FP32_ACC)
    if st == 0:
        tl.store(OUT + t.to(tl.int64) * C + c, acc.to(tl.bfloat16))
    tl.store(TAGS + t, tag)


def moe_finalize_sharded(slots, topk_weights, workspace, norm_weight, eps, gain_center, out, accumulate="bf16",
                         timeout_s=comm.TIMEOUT_S, trap=True):
    assert accumulate in ACCUMULATE
    T, K = topk_weights.shape
    C = slots.shape[1]
    W = workspace.world
    if out is None:
        out = torch.empty(T, C, device=slots.device, dtype=torch.bfloat16)
    if T == 0:
        return out
    pinned = C <= PINNED_MAX_C and W * triton.next_power_of_2(K) <= PINNED_MAX_WORDS
    args = (slots, topk_weights, norm_weight if norm_weight is not None else slots, out, workspace.word_ptrs,
            workspace.word_tags, workspace.err, workspace.err_ptrs, workspace.rank, float(eps), float(gain_center))
    meta = dict(H=C * W, C=C, K=K, K_PAD=triton.next_power_of_2(K), W=W, HAS_NORM_W=norm_weight is not None,
                PINNED=pinned, FP32_ACC=accumulate == "fp32", MAX_SPINS=comm.max_spins(timeout_s),
                TIMEOUT=comm.timeout_ticks(timeout_s), TRAP=bool(trap), num_stages=1)
    meta["NW"] = meta["num_warps"] = 4 if pinned else 1 if C <= 1024 else min(C // 512, 8)
    comm.barrier_first_launch(_finalize_sharded_kernel, args, (T, ), meta, workspace.group)
    _finalize_sharded_kernel[(T, )](*args, **meta)
    return out
