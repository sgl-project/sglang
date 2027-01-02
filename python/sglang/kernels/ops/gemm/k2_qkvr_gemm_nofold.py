"""Inkling-2-Small qkvr projection GEMM at small M, one TP8 rank (MI355X gfx950, Triton): out (M, 1896) = a (M, 4608) @
w (1896, 4608).T, bf16 in and out, fp32 accumulate. Derived from aiter's Triton gemm_a16w16 kernel.
Asm-free fold: every wave drains its partial stores by consuming a returning relaxed atomic on its tile ticket, then
counts in; the workgroup holding the last arrival folds in split order (FOLD_MAX_M = 64). No inline asm, one launch.
- M <= K2_MAX_M (128): split-K for small M with the last-arriving split folding the partials in a fixed order (per-tile
  ticket counters; no atomics on out, deterministic), Triton's global->LDS async-copy pipeliner on the buckets that gain
  from it, non-temporal weight loads when one M tile reads the weight.
- M > K2_MAX_M: torch.mm into out (the served route; in the server, keep the existing tgemm call there).
Serving integration: call k2_init(device) once at model load, before CUDA-graph capture. It allocates the ticket buffer at
its maximum size (it never grows later) and compiles every config bucket once, with the async-copy switch set only during
that compile, so launches never touch os.environ. Without k2_init the module still works: the buffer is sized on first use
and each launch sets the switch around its own compile and cache lookup.
"""

import contextlib
import os

import torch
import triton
import triton.language as tl

_ASYNC_ENV = "TRITON_HIP_USE_ASYNC_COPY"


class _async_copy:
    """Compile (and look up) this file's GEMM with Triton's global->LDS async copy pipeliner when on; restores the env."""

    def __init__(self, on):
        self.on = on

    entries = 0

    def __enter__(self):
        _async_copy.entries += 1
        self.old = os.environ.get(_ASYNC_ENV)
        if self.on:
            os.environ[_ASYNC_ENV] = "1"

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop(_ASYNC_ENV, None)
        else:
            os.environ[_ASYNC_ENV] = self.old


@triton.jit
def remap_xcd(pid, GRID_MN, NUM_XCDS: tl.constexpr = 8):
    # consecutive pids go round robin over the XCDs: give each XCD a contiguous range instead
    pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
    tall_xcds = GRID_MN % NUM_XCDS
    if tall_xcds == 0:
        tall_xcds = tl.cast(NUM_XCDS, tall_xcds.type)
    xcd = pid % NUM_XCDS
    local_pid = pid // NUM_XCDS
    if xcd < tall_xcds:
        pid = xcd * pids_per_xcd + local_pid
    else:
        pid = (
            tall_xcds * pids_per_xcd
            + (xcd - tall_xcds) * (pids_per_xcd - 1)
            + local_pid
        )
    return pid


@triton.jit
def _gemm_a16_w16_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    o_ptr,
    cnt_ptr,
    M,
    N: tl.constexpr,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_cn,
    stride_om: tl.constexpr,
    stride_on,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_MN: tl.constexpr,
    cache_modifier: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    FOLD: tl.constexpr,
    TILE_MAJOR: tl.constexpr = False,
    WAVES: tl.constexpr = 4,
    ONE_M_TILE: tl.constexpr = False,
    EQUAL_SPLITS: tl.constexpr = False,
):
    """C (or its NUM_KSPLIT fp32 partials) = A (M, K) x B (K, N); one program per (M tile, N tile, K split)."""
    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_ck > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)
    pid_unified = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    if ONE_M_TILE:
        # M <= BLOCK_M: the grid size and the pid split fold to constants (no runtime division in the prologue)
        num_pid_m = num_pid_m * 0 + 1
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_unified = remap_xcd(
        pid_unified, num_pid_m * num_pid_n * NUM_KSPLIT, NUM_XCDS=NUM_XCDS
    )
    pid_k = pid_unified % NUM_KSPLIT
    pid = pid_unified // NUM_KSPLIT
    # M tiles fastest: the M tiles that read one W slab (pid_n, pid_k) sit next to each other, on one XCD's L2
    pid_n = pid // num_pid_m
    pid_m = pid % num_pid_m
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(pid_k >= 0)

    split_k_start = pid_k * SPLITK_BLOCK_SIZE
    if split_k_start < K:
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        offs_k_split = split_k_start + offs_k
        if EVEN_MN:
            offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        else:
            if BLOCK_SIZE_M >= 16:
                # rows past M are masked (zero, no memory request) instead of wrapped onto duplicate rows of A
                offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            else:
                offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
            # columns past N re-read row N - 1 (their outputs are masked or land in the partial pad): one v_min per
            # element instead of a modulo by 1896 (mul_hi, shifts, mul, sub) before the first weight load
            offs_bn = tl.minimum(
                pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N), N - 1
            )
        a_mask = offs_am[:, None] < M
        a_ptrs = a_ptr + (
            offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak
        )
        b_ptrs = b_ptr + (
            offs_k_split[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        )
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        if EQUAL_SPLITS:
            # K is a whole number of splits (host-checked): every split has one constant length and trip count, so the
            # pipeliner's prologue loads need no trip-count guards
            k_span = SPLITK_BLOCK_SIZE
            num_k_iter = (SPLITK_BLOCK_SIZE + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
        else:
            split_k_end = tl.minimum(split_k_start + SPLITK_BLOCK_SIZE, K)
            k_span = split_k_end - split_k_start
            num_k_iter = tl.cdiv(k_span, BLOCK_SIZE_K)
        for k in range(num_k_iter):
            if EVEN_K:
                if EVEN_MN or BLOCK_SIZE_M < 16:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=a_mask, other=0.0)
                b = tl.load(b_ptrs, cache_modifier=cache_modifier)
            else:
                if EVEN_MN or BLOCK_SIZE_M < 16:
                    a = tl.load(
                        a_ptrs,
                        mask=offs_k[None, :] < k_span - k * BLOCK_SIZE_K,
                        other=0.0,
                    )
                else:
                    a = tl.load(
                        a_ptrs,
                        mask=a_mask & (offs_k[None, :] < k_span - k * BLOCK_SIZE_K),
                        other=0.0,
                    )
                b = tl.load(
                    b_ptrs,
                    mask=offs_k[:, None] < k_span - k * BLOCK_SIZE_K,
                    other=0.0,
                    cache_modifier=cache_modifier,
                )
            accumulator = tl.dot(a, b, acc=accumulator)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk
        offs_cm = pid_m.to(tl.int64) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n.to(tl.int64) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if NUM_KSPLIT == 1 or not FOLD:
            c = accumulator.to(c_ptr.type.element_ty)
            c_ptrs = (
                c_ptr
                + stride_cm * offs_cm[:, None]
                + stride_cn * offs_cn[None, :]
                + pid_k.to(tl.int64) * stride_ck
            )
            if EVEN_MN:
                tl.store(c_ptrs, c)
            elif NUM_KSPLIT > 1:
                # partial buffer rows are padded to whole tiles: only rows past M are masked, columns past N land in pad
                tl.store(c_ptrs, c, mask=offs_cm[:, None] < M)
            else:
                tl.store(
                    c_ptrs, c, mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N)
                )
        else:
            # fp32 partial of split pid_k, written through to memory
            c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
            if TILE_MAJOR:
                # partials tile-major (ks, tiles_n, rows, BLOCK_N): a narrow tile's rows are whole lines it owns alone
                p_base = (
                    c_ptr
                    + pid_n.to(tl.int64) * stride_cn
                    + offs_cm[:, None] * BLOCK_SIZE_N
                    + tl.arange(0, BLOCK_SIZE_N)[None, :]
                )
            else:
                p_base = (
                    c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
                )
            # partial rows are padded to whole tiles: only rows past M are masked (16-byte stores of whole segments)
            r_mask = offs_cm[:, None] < M
            tl.store(
                p_base + pid_k.to(tl.int64) * stride_ck,
                accumulator,
                mask=r_mask,
                cache_modifier=".wt",
            )
            # every wave counts in itself (one lane per wave), after its own partial stores have drained: no inline asm,
            # no agent-scope fences (a release here writes back the XCD's L2 per wave: 40 us at M 8), no debug_barrier
            # one ticket per 256-byte line: the arrivals of neighbouring tiles do not serialize on one line
            lane = tl.arange(0, WAVES * 64)
            one_per_wave = (lane % 64) == 0
            t_ptrs = cnt_ptr + pid * 64 + lane * 0
            # each wave probes its tile ticket with a returning relaxed atomic; the arrival below consumes the probe
            # (probe >> 31 is 0: the count is never negative), so the wave waits vmcnt(0), its partial stores included
            probe = tl.atomic_add(
                t_ptrs, 0, mask=one_per_wave, sem="relaxed", scope="gpu"
            )
            arrival = tl.atomic_add(
                t_ptrs, 1 + (probe >> 31), mask=one_per_wave, sem="relaxed", scope="gpu"
            )
            # the workgroup holding the last of the NUM_KSPLIT * WAVES arrivals folds
            last = tl.max(tl.where(one_per_wave, arrival, -1), axis=0)
            if last == NUM_KSPLIT * WAVES - 1:
                # reset for the next launch: -NUM_KSPLIT per wave (the buffer-atomic form of xchg names a missing LLVM
                # intrinsic in this Triton); partials were written through (sc0 sc1) and are read back with .cv
                tl.atomic_add(
                    t_ptrs, -NUM_KSPLIT, mask=one_per_wave, sem="relaxed", scope="gpu"
                )
                # last arrival folds all partials in split order: bitwise independent of arrival order
                acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for s in tl.static_range(NUM_KSPLIT):
                    acc += tl.load(
                        p_base + s * stride_ck,
                        mask=r_mask,
                        other=0.0,
                        cache_modifier=".cv",
                    )
                o_ptrs = (
                    o_ptr + stride_om * offs_cm[:, None] + stride_on * offs_cn[None, :]
                )
                # written through: no dirty output lines left for the kernel-end L2 writeback
                tl.store(
                    o_ptrs,
                    acc.to(o_ptr.type.element_ty),
                    mask=c_mask,
                    cache_modifier=".wt",
                )


@triton.jit
def _splitk_reduce_kernel(
    p_ptr,
    c_ptr,
    M,
    N: tl.constexpr,
    stride_pk,
    stride_pm: tl.constexpr,
    stride_cm: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """C = sum over the NUM_KSPLIT fp32 partials, in split order. N and the row strides are constexpr so the compiler
    sees their alignment (1896 = 8 x 237) and issues 16-byte loads and stores instead of 4-byte and 2-byte ones."""
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in tl.static_range(NUM_KSPLIT):
        acc += tl.load(
            p_ptr + s * stride_pk + offs_m[:, None] * stride_pm + offs_n[None, :],
            mask=mask,
            other=0.0,
        )
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :],
        acc.to(c_ptr.type.element_ty),
        mask=mask,
    )


# (max M, BLOCK_M, BLOCK_N, BLOCK_K, NUM_KSPLIT, num_warps, num_stages, waves_per_eu, async copy): the first row whose max M >= M
CONFIGS = [
    (16, 16, 16, 256, 6, 4, 3, 8, True),
    (32, 32, 32, 256, 4, 4, 3, 0, True),
    (64, 64, 32, 256, 4, 8, 3, 0, True),
    (128, 64, 64, 128, 4, 8, 3, 0, True),
    (1 << 30, 64, 64, 256, 1, 8, 3, 0, False),
]


def gemm(a, w, out):
    """out (M, N) bf16 = a (M, K) bf16 @ w (N, K) bf16 .T, in place. Graph-safe: shapes only."""
    M, K = a.shape
    N = w.shape[0]
    if M > K2_MAX_M:  # the kernel's last config row loses to the served route here
        return torch.mm(a, w.t(), out=out)
    _, bm, bn, bk, ks, nw, ns, wpe, use_async = next(c for c in CONFIGS if M <= c[0])
    splitk = triton.cdiv(K, ks)
    while ks > 1 and bk > splitk:
        ks = max(ks // 2, 1)
        splitk = triton.cdiv(K, ks)
    if 16 < M <= 32:
        # equal splits (4 x 1152, EVEN_K off): no split is a whole K tile longer than the others
        splitk = triton.cdiv(splitk, 64) * 64
    else:
        splitk = (
            triton.cdiv(splitk, bk) * bk
        )  # whole K tiles per split; only the last split may be shorter
    # every K tile is whole when K and the split are whole tiles; a shorter last split just runs fewer of them
    even_k = K % bk == 0 and splitk % bk == 0
    even_mn = M % bm == 0 and N % bn == 0
    extra = {"matrix_instr_nonkdim": 16}
    if wpe:
        extra["waves_per_eu"] = wpe
    ks = triton.cdiv(
        K, splitk
    )  # no empty split: every split must count in on its tile's ticket
    tiles = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    # W streams (nt) when one M tile reads it; with several M tiles (adjacent pids, one XCD) keep it in L2 for the sibling
    wcm = ".cg" if triton.cdiv(M, bm) == 1 else ""
    grid = (tiles * ks,)
    if ks == 1:
        with _launch_ctx(use_async, a.device):
            _gemm_a16_w16_kernel[grid](
                a,
                w,
                out,
                out,
                out,
                M,
                N,
                K,
                a.stride(0),
                a.stride(1),
                w.stride(1),
                w.stride(0),
                0,
                out.stride(0),
                out.stride(1),
                out.stride(0),
                out.stride(1),
                bm,
                bn,
                bk,
                ks,
                splitk,
                even_k,
                even_mn,
                wcm,
                8,
                False,
                ONE_M_TILE=M <= bm,
                EQUAL_SPLITS=K % splitk == 0,
                num_warps=nw,
                num_stages=ns,
                **extra,
            )
        return out
    fold = (
        M <= FOLD_MAX_M
    )  # small tiles: the last split folds in-kernel; big tiles: a separate reduce launch
    # partial rows padded to a multiple of 64 fp32 (256 B): every tile's row segment covers whole cache lines that no
    # other workgroup (or XCD) writes, so no line is written back in pieces from two L2s
    tile_major = fold and bn < 32
    if tile_major:
        # BLOCK_N 16 = 64 B row segments: two tiles would share each 128 B line; store each tile's rows contiguously
        part = torch.empty(
            (ks, triton.cdiv(N, bn), triton.cdiv(M, bm) * bm, bn),
            dtype=torch.float32,
            device=a.device,
        )
        p_strides = (part.stride(0), bn, part.stride(1))
    else:
        part = torch.empty(
            (ks, M, triton.cdiv(N, max(64, bn)) * max(64, bn)),
            dtype=torch.float32,
            device=a.device,
        )
        p_strides = (part.stride(0), part.stride(1), part.stride(2))
    cnt = _tile_counters(tiles * 64, a.device) if fold else part
    with _launch_ctx(use_async, a.device):
        _gemm_a16_w16_kernel[grid](
            a,
            w,
            part,
            out,
            cnt,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            w.stride(1),
            w.stride(0),
            p_strides[0],
            p_strides[1],
            p_strides[2],
            out.stride(0),
            out.stride(1),
            bm,
            bn,
            bk,
            ks,
            splitk,
            even_k,
            even_mn,
            wcm,
            8,
            fold,
            tile_major,
            nw,
            ONE_M_TILE=M <= bm,
            EQUAL_SPLITS=K % splitk == 0,
            num_warps=nw,
            num_stages=ns,
            **extra,
        )
    if not fold:
        _splitk_reduce_kernel[(triton.cdiv(M, 16), triton.cdiv(N, 64))](
            part,
            out,
            M,
            N,
            part.stride(0),
            part.stride(1),
            out.stride(0),
            ks,
            16,
            64,
            num_warps=4,
        )
    return out


FOLD_MAX_M = 64  # the last-arriving split folds in-kernel (no inline asm); folding M <= 128 too lost 8% at M 96


K2_MAX_M = 128
_COUNTERS = {}
_READY = set()


def _max_counters(n):
    """Largest ticket count a folding launch needs for N = n: tiles x 64 over the buckets that fold (M <= FOLD_MAX_M)."""
    best, lo = 0, 0
    for c in CONFIGS:
        if lo >= FOLD_MAX_M:
            break
        best = max(
            best, triton.cdiv(min(c[0], FOLD_MAX_M), c[1]) * triton.cdiv(n, c[2]) * 64
        )
        lo = c[0]
    return best


def _tile_counters(n, device):
    """Per-tile arrival tickets, zero between launches: the folding block resets its tile's ticket."""
    buf = _COUNTERS.get(device)
    if buf is None or buf.numel() < n:
        assert device not in _READY, "the ticket buffer must not grow after k2_init"
        buf = torch.zeros(max(n, 4096), dtype=torch.int32, device=device)
        _COUNTERS[device] = buf
    return buf


def _launch_ctx(use_async, device):
    return contextlib.nullcontext() if device in _READY else _async_copy(use_async)


def k2_init(device, n=1896, k=4608):
    """Once per device at model load, before graph capture: size the ticket buffer to its maximum and compile every config
    bucket at each M specialization the server can hit (M == 1, M % 16 == 0, other), each under its async-copy setting."""
    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    _tile_counters(_max_counters(n), device)
    w = torch.zeros(n, k, dtype=torch.bfloat16, device=device)
    for m in (1, 8, 13, 16, 24, 32, 40, 64, 72, 128):
        gemm(
            torch.zeros(m, k, dtype=torch.bfloat16, device=device),
            w,
            torch.empty(m, n, dtype=torch.bfloat16, device=device),
        )
    torch.cuda.synchronize(device)
    _READY.add(device)
