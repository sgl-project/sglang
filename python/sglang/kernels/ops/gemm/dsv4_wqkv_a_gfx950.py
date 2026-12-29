"""gfx950 DeepSeek-V4 ``wqkv_a`` GEMM (N 2048, K 7168) on bf16 activations.

``aiter_w8a8_block_fp8_linear`` runs this projection as a per-1x128 activation quant followed
by aiter's bpreshuffle GEMM dispatch (tuned table: Triton split-K, CK or asm split-K by M).
``wqkv_a_gemm`` replaces that pair for the row buckets in the tables below and returns None
everywhere else, so the caller keeps the stock chain. Coverage: bf16 [M, 7168] activations,
(16, 16)-preshuffled fp8 e4m3 weight [2048, 7168], fp32 128x128 block scales [16, 56], bias
None, bf16 output, gfx950 only.

Routes (rows inclusive):

- ``fused`` (1-77): one Triton kernel quantizes each 1x128 activation block in registers
  (bit-equal to aiter's dynamic per-group quant), runs the split-K block-fp8 GEMM on the
  preshuffled weight and reduces the split-K partials in a fixed order, either in the last
  arriving program (tail 1, counters reset in-kernel, so graph replays are safe) or in a
  separate reduce launch (tail 2). A compiled binary is used only after its ISA passed
  ``_isa_hazard_free``: some LLVM builds overwrite a VGPR source of ``v_mfma_*_f8f6f4`` one
  wait state after issue, which corrupts rows of that MFMA's sub-tile for this kernel.
- ``splitk`` (113-256, where the tuned table does not pick an asm split-K row): the Triton
  quant, then a split-K GEMM on the quantized operand and a fixed-order reduce.
- ``asm`` (257-800, 1345-2048): the Triton quant, then aiter's asm BpreShuffle GEMM with an
  explicit tile and split-K. With split-K 2 every output receives exactly two bf16 adds onto
  aiter's zero-filled output (0 + a, then a + b), so the result does not depend on the order
  the splits arrive in.

The workspace of the split-K routes (8 MiB of fp32 partials + 16 KiB of counters) is one per
(device, stream), allocated on the first eager call; inside a graph capture a missing
workspace or a not-yet-verified binary returns None (stock path).
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

N, K = 2048, 7168
_KB = K // 128

# (lo, hi, config); config keys: BM, BN, S (K splits), nw, ns, tail
FUSED_ROUTES = (
    (1, 16, dict(BM=16, BN=32, S=14, nw=2, ns=2, tail=1)),
    (17, 32, dict(BM=32, BN=64, S=14, nw=8, ns=2, tail=2)),
    (33, 77, dict(BM=32, BN=64, S=7, nw=8, ns=2, tail=2)),
)
# (lo, hi, config); config keys: BM, BN, S, nw, ns, wpe, nk (matrix_instr_nonkdim)
SPLITK_ROUTES = (
    (113, 184, dict(BM=64, BN=64, S=4, nw=4, ns=4, wpe=2, nk=32)),
    (185, 256, dict(BM=128, BN=64, S=4, nw=8, ns=4, wpe=2, nk=32)),
)
# (lo, hi, asm tile, split-K)
ASM_ROUTES = (
    (257, 320, "48x128", 2),
    (353, 376, "48x128", 2),
    (377, 512, "64x128", 2),
    (513, 640, "80x128", 2),
    (641, 800, "96x128", 2),
    (1345, 1408, "96x128", 1),
    (1537, 2048, "128x128", 1),
)
# rows inside ASM_ROUTES where the tuned table's own CK row ties or wins
ASM_KEEP_STOCK = frozenset({1600, 1664, 1728, 1792, 1856})

_QUANT_CFG_SMALL = (8, 2)  # (rows per program, num_warps), M < 737
_QUANT_CFG_LARGE = (64, 8)
_CNT_STRIDE = 32
WS_PARTIAL_FLOATS = max(
    c["S"] * -(-hi // c["BM"]) * c["BM"] * N
    for lo, hi, c in FUSED_ROUTES + SPLITK_ROUTES
)
WS_COUNTERS = 4096

_workspaces: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_verified: Dict[tuple, bool] = {}
_zero_bias: Dict[int, torch.Tensor] = {}
_table_is_asm_splitk: Dict[int, bool] = {}


@triton.jit
def _wqkv_a_fused_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    y_ptr,
    part_ptr,
    cnt_ptr,
    M,
    stride_xm,
    stride_ym,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    K_ITERS: tl.constexpr,
    TAIL: tl.constexpr,
    CNT_STRIDE: tl.constexpr,
):
    BLOCK_K: tl.constexpr = 128
    NUM_N: tl.constexpr = N // BLOCK_N
    KB: tl.constexpr = K // 128
    pid = tl.program_id(0)
    pid_k = pid % NUM_KSPLIT
    t = pid // NUM_KSPLIT
    pid_n = t % NUM_N
    pid_m = t // NUM_N

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rm < M
    rk = tl.arange(0, BLOCK_K)
    k0 = pid_k * K_ITERS
    a_ptrs = x_ptr + rm[:, None].to(tl.int64) * stride_xm + (k0 * BLOCK_K + rk)[None, :]
    offs_bn = pid_n * (BLOCK_N // 16) + tl.arange(0, BLOCK_N // 16)
    b_ptrs = (
        w_ptr
        + offs_bn[:, None] * (K * 16)
        + (k0 * BLOCK_K * 16 + tl.arange(0, BLOCK_K * 16))[None, :]
    )
    bs_ptr = ws_ptr + ((pid_n * BLOCK_N) // 128) * KB + k0

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(K_ITERS):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        b = tl.load(b_ptrs, cache_modifier=".cg")
        bsc = tl.load(bs_ptr)
        # aiter per-1x128 quant: scale = max(amax, 1e-10) / 448, q = rne_e4m3(x * (1 / scale))
        amax = tl.maximum(tl.max(tl.abs(a), axis=1), 1e-10)
        sa = amax * (1.0 / 448.0)
        inv = 1.0 / sa
        aq = (a * inv[:, None]).to(tl.float8e4nv)
        b = (
            b.reshape(1, BLOCK_N // 16, BLOCK_K // 32, 2, 16, 16)
            .permute(0, 1, 4, 2, 3, 5)
            .reshape(BLOCK_N, BLOCK_K)
            .trans(1, 0)
        )
        acc += tl.dot(aq, b) * (sa * bsc)[:, None]
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * 16
        bs_ptr += 1

    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    y_ptrs = y_ptr + rm[:, None].to(tl.int64) * stride_ym + rn[None, :]
    if NUM_KSPLIT == 1:
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None])
    else:
        MP = tl.num_programs(0) // (NUM_KSPLIT * NUM_N) * BLOCK_M  # padded M
        p_ptrs = part_ptr + (pid_k * MP + rm[:, None]).to(tl.int64) * N + rn[None, :]
        if TAIL == 1:
            # Write-through partial, every wave drains its stores, CTA barrier, then one
            # relaxed device-scope arrival; the last arriver sums the partials in split
            # order with cache-bypassing loads and resets the counter.
            tl.store(p_ptrs, acc, mask=mask_m[:, None], cache_modifier=".wt")
            tl.inline_asm_elementwise(
                "s_waitcnt vmcnt(0)", "=r", [], dtype=tl.int32, is_pure=False, pack=1
            )
            tl.debug_barrier()
            tile = pid_m * NUM_N + pid_n
            old = tl.atomic_add(
                cnt_ptr + tile * CNT_STRIDE, 1, sem="relaxed", scope="gpu"
            )
            if old == NUM_KSPLIT - 1:
                q_ptrs = part_ptr + rm[:, None].to(tl.int64) * N + rn[None, :]
                tot = tl.load(
                    q_ptrs, mask=mask_m[:, None], other=0.0, cache_modifier=".cv"
                )
                for s in range(1, NUM_KSPLIT):
                    tot += tl.load(
                        q_ptrs + s * MP * N,
                        mask=mask_m[:, None],
                        other=0.0,
                        cache_modifier=".cv",
                    )
                tl.store(y_ptrs, tot.to(y_ptr.dtype.element_ty), mask=mask_m[:, None])
                tl.atomic_xchg(
                    cnt_ptr + tile * CNT_STRIDE, 0, sem="relaxed", scope="gpu"
                )
        else:
            tl.store(p_ptrs, acc, mask=mask_m[:, None])


@triton.jit
def _wqkv_a_quant_kernel(
    x_ptr, xq_ptr, xs_ptr, M, stride_xm, K: tl.constexpr, BM: tl.constexpr
):
    """Per-1x128 fp8 quant, bit-equal to aiter's dynamic per-group quant; the scale is
    written [K / 128, M] (the transposed layout the bpreshuffle GEMMs read)."""
    pid_m = tl.program_id(0)
    g = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    mm = rm < M
    cols = g * 128 + tl.arange(0, 128)
    a = tl.load(
        x_ptr + rm[:, None].to(tl.int64) * stride_xm + cols[None, :],
        mask=mm[:, None],
        other=0.0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(a), axis=1), 1e-10)
    sa = amax * (1.0 / 448.0)
    inv = 1.0 / sa
    q = (a * inv[:, None]).to(tl.float8e4nv)
    tl.store(xq_ptr + rm[:, None].to(tl.int64) * K + cols[None, :], q, mask=mm[:, None])
    tl.store(xs_ptr + g * M + rm, sa, mask=mm)


@triton.jit
def _wqkv_a_splitk_kernel(
    a_ptr,
    as_ptr,
    w_ptr,
    ws_ptr,
    part_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    K_ITERS: tl.constexpr,
):
    """Split-K block-fp8 GEMM on the quantized operand; fp32 partials [S, MP, N]."""
    BLOCK_K: tl.constexpr = 128
    NUM_N: tl.constexpr = N // BLOCK_N
    KB: tl.constexpr = K // 128
    pid = tl.program_id(0)
    pid_k = pid % NUM_KSPLIT
    t = pid // NUM_KSPLIT
    pid_n = t % NUM_N
    pid_m = t // NUM_N
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rm < M
    rmc = rm % M
    rk = tl.arange(0, BLOCK_K)
    k0 = pid_k * K_ITERS
    a_ptrs = a_ptr + rmc[:, None] * K + (k0 * BLOCK_K + rk)[None, :]
    as_ptrs = as_ptr + k0 * M + rmc
    offs_bn = pid_n * (BLOCK_N // 16) + tl.arange(0, BLOCK_N // 16)
    b_ptrs = (
        w_ptr
        + offs_bn[:, None] * (K * 16)
        + (k0 * BLOCK_K * 16 + tl.arange(0, BLOCK_K * 16))[None, :]
    )
    bs_ptr = ws_ptr + ((pid_n * BLOCK_N) // 128) * KB + k0
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(K_ITERS):
        sa = tl.load(as_ptrs)
        bsc = tl.load(bs_ptr)
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        b = (
            b.reshape(1, BLOCK_N // 16, BLOCK_K // 32, 2, 16, 16)
            .permute(0, 1, 4, 2, 3, 5)
            .reshape(BLOCK_N, BLOCK_K)
            .trans(1, 0)
        )
        acc += tl.dot(a, b) * (sa * bsc)[:, None]
        a_ptrs += BLOCK_K
        as_ptrs += M
        b_ptrs += BLOCK_K * 16
        bs_ptr += 1
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    MP = tl.num_programs(0) // (NUM_KSPLIT * NUM_N) * BLOCK_M
    p_ptrs = part_ptr + (pid_k * MP + rm[:, None]).to(tl.int64) * N + rn[None, :]
    tl.store(p_ptrs, acc, mask=mask_m[:, None])


@triton.jit
def _wqkv_a_reduce_kernel(
    part_ptr,
    y_ptr,
    M,
    MP,
    stride_ym,
    N: tl.constexpr,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """y = sum_s part[s] in split order (deterministic)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    tot = tl.load(part_ptr + offs, mask=mask, other=0.0)
    for s in range(1, S):
        tot += tl.load(part_ptr + s * MP * N + offs, mask=mask, other=0.0)
    rm = offs // N
    rn = offs % N
    tl.store(y_ptr + rm * stride_ym + rn, tot.to(y_ptr.dtype.element_ty), mask=mask)


_VREG = re.compile(r"v\[(\d+):(\d+)\]|\bv(\d+)\b")


def _vregs(token: str) -> set:
    out = set()
    for m in _VREG.finditer(token):
        if m.group(1):
            out |= set(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            out.add(int(m.group(3)))
    return out


def _isa_hazard_free(asm: str, min_wait: int = 12) -> bool:
    """False if a VGPR source of a ``v_mfma`` is overwritten by a later VALU / load within
    fewer than ``min_wait`` wait states (``s_nop n`` counts n + 1)."""
    ins = [line.strip() for line in asm.splitlines()]
    ins = [
        line
        for line in ins
        if line and not line.startswith((".", ";")) and not line.endswith(":")
    ]
    for i, line in enumerate(ins):
        if not line.startswith("v_mfma"):
            continue
        ops = [o.strip() for o in line.split(None, 1)[1].split(",")]
        src = _vregs(ops[1]) | _vregs(ops[2])
        waits = 0
        for later in ins[i + 1 : i + 65]:
            op = later.split()[0]
            if op.startswith("s_nop"):
                waits += int(later.split()[1]) + 1
                continue
            waits += 1
            if waits >= min_wait:
                break
            if op.startswith(("v_mfma", "s_")):
                continue
            if op.startswith(("v_", "ds_read", "buffer_load", "global_load")):
                parts = later.split(None, 1)
                dst = parts[1].split(",")[0] if len(parts) > 1 else ""
                if _vregs(dst) & src:
                    return False
    return True


def _route(m: int):
    for lo, hi, cfg in FUSED_ROUTES:
        if lo <= m <= hi:
            return "fused", cfg
    for lo, hi, cfg in SPLITK_ROUTES:
        if lo <= m <= hi:
            return "splitk", cfg
    if m not in ASM_KEEP_STOCK:
        for lo, hi, tile, splits in ASM_ROUTES:
            if lo <= m <= hi:
                return "asm", (tile, splits)
    return None, None


def _workspace(device: torch.device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, torch.cuda.current_stream(device).cuda_stream)
    ws = _workspaces.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        ws = (
            torch.empty(WS_PARTIAL_FLOATS, dtype=torch.float32, device=device),
            torch.zeros(WS_COUNTERS, dtype=torch.int32, device=device),
        )
        _workspaces[key] = ws
    return ws


def quant_1x128(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """bf16 [M, 7168] -> (fp8 [M, 7168], fp32 scale [M, 56] over [56, M] storage)."""
    m = x.shape[0]
    bm, nw = _QUANT_CFG_SMALL if m < 737 else _QUANT_CFG_LARGE
    xq = torch.empty((m, K), dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty((_KB, m), dtype=torch.float32, device=x.device)
    _wqkv_a_quant_kernel[(triton.cdiv(m, bm), _KB)](
        x, xq, xs, m, x.stride(0), K=K, BM=bm, num_warps=nw
    )
    return xq, xs.t()


def _reduce(part, y, m, mp, splits):
    block = 1024
    _wqkv_a_reduce_kernel[(triton.cdiv(m * N, block),)](
        part, y, m, mp, y.stride(0), N=N, S=splits, BLOCK=block, num_warps=4
    )


def _fused(x, w, w_scale, cfg) -> Optional[torch.Tensor]:
    m = x.shape[0]
    bm, bn, splits, tail = cfg["BM"], cfg["BN"], cfg["S"], cfg["tail"]
    # Triton specializes integer args (== 1, % 16 == 0): one binary each, each verified
    spec = "one" if m == 1 else ("d16" if m % 16 == 0 else "any")
    key = ("fused", bm, bn, splits, tail, cfg["nw"], cfg["ns"], spec)
    ok = _verified.get(key)
    if ok is False or (ok is None and torch.cuda.is_current_stream_capturing()):
        return None
    ws = _workspace(x.device)
    if ws is None:
        return None
    part, cnt = ws
    num_m = triton.cdiv(m, bm)
    y = torch.empty((m, N), dtype=torch.bfloat16, device=x.device)
    compiled = _wqkv_a_fused_kernel[(num_m * (N // bn) * splits,)](
        x,
        w,
        w_scale,
        y,
        part,
        cnt,
        m,
        x.stride(0),
        y.stride(0),
        N=N,
        K=K,
        BLOCK_M=bm,
        BLOCK_N=bn,
        NUM_KSPLIT=splits,
        K_ITERS=_KB // splits,
        TAIL=tail,
        CNT_STRIDE=_CNT_STRIDE,
        num_warps=cfg["nw"],
        num_stages=cfg["ns"],
        matrix_instr_nonkdim=16,
    )
    if ok is None:
        try:
            ok = _isa_hazard_free(compiled.asm["amdgcn"])
        except Exception:
            ok = False
        _verified[key] = ok
        if not ok:
            return None  # this launch's output is discarded
    if tail == 2:
        _reduce(part, y, m, num_m * bm, splits)
    return y


def _splitk(x, w, w_scale, cfg) -> Optional[torch.Tensor]:
    m = x.shape[0]
    if _table_picks_asm_splitk(m):
        return None
    bm, bn, splits = cfg["BM"], cfg["BN"], cfg["S"]
    spec = "one" if m == 1 else ("d16" if m % 16 == 0 else "any")
    key = ("splitk", bm, bn, splits, spec)
    if key not in _verified and torch.cuda.is_current_stream_capturing():
        return None  # never JIT-compile inside a capture
    ws = _workspace(x.device)
    if ws is None:
        return None
    part = ws[0]
    num_m = triton.cdiv(m, bm)
    xq, xs = quant_1x128(x)
    y = torch.empty((m, N), dtype=torch.bfloat16, device=x.device)
    _wqkv_a_splitk_kernel[(num_m * (N // bn) * splits,)](
        xq,
        xs.t(),
        w,
        w_scale,
        part,
        m,
        N=N,
        K=K,
        BLOCK_M=bm,
        BLOCK_N=bn,
        NUM_KSPLIT=splits,
        K_ITERS=_KB // splits,
        num_warps=cfg["nw"],
        num_stages=cfg["ns"],
        waves_per_eu=cfg["wpe"],
        matrix_instr_nonkdim=cfg["nk"],
    )
    _verified[key] = True
    _reduce(part, y, m, num_m * bm, splits)
    return y


def _table_picks_asm_splitk(m: int) -> bool:
    """Whether aiter's tuned bpreshuffle table runs an asm split-K row at this M (cached)."""
    hit = _table_is_asm_splitk.get(m)
    if hit is None:
        from aiter.ops.gemm_op_a8w8 import AITER_CONFIGS, get_CKGEMM_config

        cfg = get_CKGEMM_config(
            m, N, K, AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE
        )
        hit = bool(
            cfg is not None
            and cfg.get("libtype") == "asm"
            and int(cfg.get("splitK", 0) or 0) > 1
        )
        _table_is_asm_splitk[m] = hit
    return hit


def _asm(x, w, w_scale, tile, splits) -> Optional[torch.Tensor]:
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle_asm

    idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    zero_bias = _zero_bias.get(idx)
    if zero_bias is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        zero_bias = torch.zeros(1, N, dtype=torch.float32, device=x.device)
        _zero_bias[idx] = zero_bias
    xq, xs = quant_1x128(x)
    y = torch.empty((x.shape[0], N), dtype=torch.bfloat16, device=x.device)
    name = "fp8gemm_bf16_blockscale_BpreShuffle_" + tile
    gemm_a8w8_blockscale_bpreshuffle_asm(
        xq,
        w,
        y,
        xs,
        w_scale,
        splitK=splits,
        kernelName=f"_ZN5aiter{len(name)}{name}E",
        zero_bias_buf=zero_bias,
    )
    return y


def wqkv_a_gemm(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> Optional[torch.Tensor]:
    """bf16 [M, 7168] x fp8 [2048, 7168] (preshuffled) -> bf16 [M, 2048], or None (stock)."""
    if not (
        x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.shape[1] == K
        and x.stride(1) == 1
        and tuple(weight.shape) == (N, K)
        and weight.dtype == torch.float8_e4m3fn
        and weight.is_contiguous()
        and weight_scale.dtype == torch.float32
        and tuple(weight_scale.shape) == (N // 128, _KB)
        and weight_scale.is_contiguous()
    ):
        return None
    m = x.shape[0]
    kind, cfg = _route(m)
    if kind is None:
        return None
    if kind == "fused":
        return _fused(x, weight, weight_scale, cfg)
    if not x.is_contiguous():
        return None
    if kind == "splitk":
        return _splitk(x, weight, weight_scale, cfg)
    return _asm(x, weight, weight_scale, *cfg)


def warmup_wqkv_a(device: torch.device) -> int:
    """Compile and verify every route's binaries and allocate this stream's workspace,
    outside any graph capture. Returns the number of warm-up launches."""
    w = torch.zeros((N, K), dtype=torch.float8_e4m3fn, device=device)
    ws = torch.ones((N // 128, _KB), dtype=torch.float32, device=device)
    rows = set()
    for lo, hi, _ in FUSED_ROUTES + SPLITK_ROUTES:
        rows |= {lo, hi, next(r for r in range(lo, hi + 1) if r % 16 == 0)}
        rows |= {next(r for r in range(lo, hi + 1) if r != 1 and r % 16)}
    rows |= {lo for lo, _, _, _ in ASM_ROUTES}
    n = 0
    for m in sorted(rows):
        x = torch.zeros((m, K), dtype=torch.bfloat16, device=device)
        wqkv_a_gemm(x, w, ws)
        n += 1
    return n
