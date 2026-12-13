"""MLA's v absorb (``attn_output @ w_vc``, a head at a time) for a decode-sized
batch: one program a (head, 16-column block) over every token, fp32 accumulate,
bf16 out into [tokens, heads, v_head_dim] -- what ``torch.bmm`` writes there,
without hipBLASLt's tile for a 6-row problem. Optional fused output gate matches ``bf16(y * bf16(sigmoid(gate)))``
bit-for-bit on all non-NaN results (NaN payload canonicalization may differ).

``mla_reduce_v_absorb`` takes the split-K partials of ``triton_sparse_mla_fwd``
instead of its reduced output: the log2 split merge, the v absorb and the gate in
one launch."""

from __future__ import annotations

from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl

MAX_TOKENS = 64
# Rows the merged reduce serves: the Triton split-K plan's decode / verify batches.
# On MI355X it beats reduce + absorb at 1..16 rows; at 24 and 32 rows of 30 live
# splits it loses.
REDUCE_MAX_TOKENS = 16


class MlaValueProjection(msgspec.Struct, kw_only=True):
    """A request to an attention backend to return ``latent @ weight`` (gated) in
    ``out`` instead of the latent; ``projected`` says whether it did."""

    weight: torch.Tensor  # [H, kv_lora_rank, v_head_dim] bf16, any strides
    out: torch.Tensor  # [T, H, v_head_dim] bf16, contiguous
    gate: Optional[torch.Tensor] = None  # raw [T, H * v_head_dim] bf16
    projected: bool = False


@triton.jit
def _gate_and_store(acc, GATE, Y, t, n, t_mask, h, sg_t, sy_t, sy_h, N, HAS_GATE):
    y = acc.to(tl.bfloat16)
    if HAS_GATE:
        g = tl.load(
            GATE + t[:, None] * sg_t + h * N + n[None, :],
            mask=t_mask,
            other=0.0,
        ).to(tl.float32)
        s = tl.sigmoid(g).to(tl.bfloat16)
        y = (y.to(tl.float32) * s.to(tl.float32)).to(tl.bfloat16)
    tl.store(
        Y + t[:, None] * sy_t + h * sy_h + n[None, :],
        y,
        mask=t_mask,
    )


@triton.jit
def _v_absorb_kernel(
    X,
    W,
    Y,
    GATE,
    T,
    sx_t,
    sx_h,
    sw_h,
    sw_k,
    sw_n,
    sy_t,
    sy_h,
    sg_t,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    h = tl.program_id(0)
    nb = tl.program_id(1)
    t = tl.arange(0, BLOCK_T)
    n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    t_mask = t[:, None] < T
    acc = tl.zeros((BLOCK_T, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            X + t[:, None] * sx_t + h * sx_h + k[None, :],
            mask=t_mask,
            other=0.0,
        )
        w = tl.load(W + h * sw_h + k[:, None] * sw_k + n[None, :] * sw_n)
        acc = tl.dot(x, w, acc)
    _gate_and_store(acc, GATE, Y, t, n, t_mask, h, sg_t, sy_t, sy_h, N, HAS_GATE)


@triton.jit
def _reduce_v_absorb_kernel(
    LSE,
    ACC,
    W,
    Y,
    GATE,
    sw_h,
    sw_k,
    sw_n,
    sy_t,
    sy_h,
    sg_t,
    KV_SPLITS: tl.constexpr,
    ACTIVE_SPLITS: tl.constexpr,
    ACTIVE_SPLITS_POW2: tl.constexpr,
    H_PADDED: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    h = tl.program_id(0)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    t = tl.program_id(2)
    s = tl.arange(0, ACTIVE_SPLITS_POW2)
    s_ok = s < ACTIVE_SPLITS
    row = (t.to(tl.int64) * KV_SPLITS + s) * H_PADDED + h
    # The split weights as _sparse_mla_reduce_kernel forms them.
    lse = tl.load(LSE + row, mask=s_ok, other=-3.4e38)
    lse_max = tl.max(lse, axis=0)
    w_sum = tl.sum(tl.exp2(lse - lse_max), axis=0)
    scale = tl.exp2(lse - lse_max - tl.log2(tl.maximum(w_sum, 1.0e-30)))
    # The token is row 0 of 16-row MFMA tiles whose other rows stay zero.
    r = tl.arange(0, 16)
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    for kb in tl.static_range(K // BLOCK_K):
        k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(
            ACC + row[:, None] * K + k[None, :], mask=s_ok[:, None], other=0.0
        ).to(tl.float32)
        # The reduce's bf16 output is the GEMM's operand.
        x = tl.sum(a * scale[:, None], axis=0).to(tl.bfloat16)
        x = tl.where(r[:, None] == 0, x[None, :], 0.0).to(tl.bfloat16)
        w = tl.load(W + h * sw_h + k[:, None] * sw_k + n[None, :] * sw_n)
        acc = tl.dot(x, w, acc)
    _gate_and_store(
        acc, GATE, Y, t + r, n, (r == 0)[:, None], h, sg_t, sy_t, sy_h, N, HAS_GATE
    )


@triton.jit
def _reduce_v_absorb_gemv_kernel(
    LSE,
    ACC,
    W,
    Y,
    GATE,
    sw_h,
    sw_k,
    sw_n,
    sy_t,
    sy_h,
    sg_t,
    KV_SPLITS: tl.constexpr,
    ACTIVE_SPLITS: tl.constexpr,
    ACTIVE_SPLITS_POW2: tl.constexpr,
    H_PADDED: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    h = tl.program_id(0)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    t = tl.program_id(2)
    s = tl.arange(0, ACTIVE_SPLITS_POW2)
    s_ok = s < ACTIVE_SPLITS
    row = (t.to(tl.int64) * KV_SPLITS + s) * H_PADDED + h
    lse = tl.load(LSE + row, mask=s_ok, other=-3.4e38)
    lse_max = tl.max(lse, axis=0)
    w_sum = tl.sum(tl.exp2(lse - lse_max), axis=0)
    scale = tl.exp2(lse - lse_max - tl.log2(tl.maximum(w_sum, 1.0e-30)))
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for kb in tl.static_range(K // BLOCK_K):
        k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(
            ACC + row[:, None] * K + k[None, :], mask=s_ok[:, None], other=0.0
        ).to(tl.float32)
        x = tl.sum(a * scale[:, None], axis=0).to(tl.bfloat16).to(tl.float32)
        w = tl.load(W + h * sw_h + k[:, None] * sw_k + n[None, :] * sw_n).to(tl.float32)
        acc += tl.sum(x[:, None] * w, axis=0)
    y = acc.to(tl.bfloat16)
    if HAS_GATE:
        g = tl.load(GATE + t * sg_t + h * N + n).to(tl.float32)
        sc = tl.sigmoid(g).to(tl.bfloat16)
        y = (y.to(tl.float32) * sc.to(tl.float32)).to(tl.bfloat16)
    tl.store(Y + t * sy_t + h * sy_h + n, y)


@triton.jit
def _reduce_v_absorb_mt_kernel(
    LSE,
    ACC,
    W,
    Y,
    GATE,
    T,
    sw_h,
    sw_k,
    sw_n,
    sy_t,
    sy_h,
    sg_t,
    KV_SPLITS: tl.constexpr,
    ACTIVE_SPLITS: tl.constexpr,
    ACTIVE_SPLITS_POW2: tl.constexpr,
    H_PADDED: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    h = tl.program_id(0)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    tb = tl.program_id(2)
    r = tl.arange(0, 16)
    t = tb * BLOCK_T + r
    t_ok = (r < BLOCK_T) & (t < T)
    s = tl.arange(0, ACTIVE_SPLITS_POW2)
    s_ok = s < ACTIVE_SPLITS
    row = (t[:, None].to(tl.int64) * KV_SPLITS + s[None, :]) * H_PADDED + h
    rs_ok = t_ok[:, None] & s_ok[None, :]
    lse = tl.load(LSE + row, mask=rs_ok, other=-3.4e38)
    lse_max = tl.max(lse, axis=1)
    w_sum = tl.sum(tl.exp2(lse - lse_max[:, None]), axis=1)
    log_w_sum = tl.log2(tl.maximum(w_sum, 1.0e-30))
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    t_base = t.to(tl.int64) * KV_SPLITS * H_PADDED + h
    for kb in tl.static_range(K // BLOCK_K):
        k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        x_acc = tl.zeros((16, BLOCK_K), dtype=tl.float32)
        for si in tl.static_range(ACTIVE_SPLITS):
            lse_s = tl.load(LSE + t_base + si * H_PADDED, mask=t_ok, other=-3.4e38)
            sc = tl.where(t_ok, tl.exp2(lse_s - lse_max - log_w_sum), 0.0)
            a_s = tl.load(
                ACC + (t_base + si * H_PADDED)[:, None] * K + k[None, :],
                mask=t_ok[:, None],
                other=0.0,
            ).to(tl.float32)
            x_acc += a_s * sc[:, None]
        x = x_acc.to(tl.bfloat16)
        w = tl.load(W + h * sw_h + k[:, None] * sw_k + n[None, :] * sw_n)
        acc = tl.dot(x, w, acc)
    _gate_and_store(acc, GATE, Y, t, n, t_ok[:, None], h, sg_t, sy_t, sy_h, N, HAS_GATE)


def weight_covered(w_vc: torch.Tensor, heads: int, k: int) -> bool:
    """Whether both kernels' tiles, 64 deep and 32 wide, cover a bf16 w_vc
    [heads, k, N] (any strides whose offsets fit int32)."""
    return (
        w_vc.dtype == torch.bfloat16
        and w_vc.dim() == 3
        and heads > 0
        and k > 0
        and w_vc.shape[:2] == (heads, k)
        and k % 64 == 0
        and w_vc.shape[2] > 0
        and w_vc.shape[2] % 32 == 0
        and _offsets_fit_i32(w_vc)
    )


def covered(attn_output: torch.Tensor, w_vc: torch.Tensor) -> bool:
    """Whether mla_v_absorb takes attn_output [T, H, K] and w_vc; the kernels index
    both with int32 stride products, so neither may reach 2**31 elements."""
    return (
        attn_output.dim() == 3
        and attn_output.dtype == torch.bfloat16
        and attn_output.stride(-1) == 1
        and _offsets_fit_i32(attn_output)
        and 0 < attn_output.shape[0] <= MAX_TOKENS
        and weight_covered(w_vc, *attn_output.shape[1:])
        # a unit-stride K or N axis keeps the weight loads coalesced; DeepSeek-style
        # loaders keep w_vc as a transpose, with K unit-stride
        and (w_vc.stride(1) == 1 or w_vc.stride(2) == 1)
    )


def gate_covered(
    gate: Optional[torch.Tensor], tokens: int, heads: int, v_dim: int
) -> bool:
    return (
        gate is not None
        and gate.dtype == torch.bfloat16
        and gate.dim() == 2
        and gate.shape == (tokens, heads * v_dim)
        and gate.stride(-1) == 1
        and _offsets_fit_i32(gate)
    )


def mla_v_absorb(
    attn_output: torch.Tensor,
    w_vc: torch.Tensor,
    out: torch.Tensor,
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """attn_output [T, H, K] bf16 (last dim contiguous), w_vc [H, K, N] bf16 (K or N
    unit-stride), out [T, H, N] bf16 contiguous and overlapping no input, optional
    gate [T, H * N] bf16."""
    if not covered(attn_output, w_vc):
        raise ValueError("attn_output/w_vc not covered by mla_v_absorb")
    T, H, K = attn_output.shape
    N = w_vc.shape[2]
    dev = attn_output.device
    if (
        out.dim() != 3
        or out.shape != (T, H, N)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or w_vc.device != dev
        or out.device != dev
    ):
        raise ValueError(f"out must be contiguous bf16 ({T}, {H}, {N}) on {dev}")
    has_gate = gate is not None
    if has_gate:
        if not gate_covered(gate, T, H, N) or gate.device != dev:
            raise ValueError(f"gate must be bf16 ({T}, {H * N}) on {dev}")
    if (
        _overlaps(out, attn_output)
        or _overlaps(out, w_vc)
        or (has_gate and _overlaps(out, gate))
    ):
        raise ValueError("out must not share storage with its inputs")
    block_t = max(16, triton.next_power_of_2(T))
    block_k = 512 if K % 512 == 0 else 64
    gate_arg = gate if has_gate else out
    gate_stride = gate.stride(0) if has_gate else 0
    _v_absorb_kernel[(H, N // 16)](
        attn_output,
        w_vc,
        out,
        gate_arg,
        T,
        attn_output.stride(0),
        attn_output.stride(1),
        *w_vc.stride(),
        out.stride(0),
        out.stride(1),
        gate_stride,
        K=K,
        N=N,
        BLOCK_T=block_t,
        BLOCK_N=16,
        BLOCK_K=block_k,
        HAS_GATE=has_gate,
        num_warps=2,
    )
    return out


def _byte_span(t: torch.Tensor) -> tuple[int, int]:
    """[first, past-the-last) byte addresses a view with non-negative strides reads."""
    last = sum((n - 1) * st for n, st in zip(t.shape, t.stride()))
    start = t.data_ptr()
    return start, start + (last + 1) * t.element_size()


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two views address a common byte. Address ranges, not storage
    identity: a DLPack import of an offset view has its own storage base."""
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a0, a1 = _byte_span(a)
    b0, b1 = _byte_span(b)
    return a0 < b1 and b0 < a1


def _offsets_fit_i32(t: torch.Tensor) -> bool:
    """Whether every element offset of a view fits the kernels' int32 index math."""
    return sum((n - 1) * st for n, st in zip(t.shape, t.stride())) < 2**31


def reduce_covered(
    acc_partial: torch.Tensor,
    heads: int,
    w_vc: torch.Tensor,
    out: torch.Tensor,
    lse_partial: Optional[torch.Tensor] = None,
    active_splits: Optional[int] = None,
) -> bool:
    """Coverage of mla_reduce_v_absorb: contiguous bf16 [T, splits, H_padded, K]
    partials of 1..REDUCE_MAX_TOKENS rows and ``heads`` <= H_padded query heads,
    bf16 w_vc [heads, K, N] (weight_covered), and a bf16 [T, heads, N] contiguous
    out overlapping none of them."""
    if acc_partial.dim() != 4 or w_vc.dim() != 3 or out.dim() != 3:
        return False
    T, kv_splits, h_padded, K = acc_partial.shape
    dev = acc_partial.device
    if lse_partial is not None:
        if (
            lse_partial.dim() != 3
            or lse_partial.shape != (T, kv_splits, h_padded)
            or lse_partial.dtype != torch.float32
            or not lse_partial.is_contiguous()
            or lse_partial.device != dev
        ):
            return False
    if active_splits is not None and not (1 <= active_splits <= kv_splits):
        return False
    return (
        acc_partial.dtype == out.dtype == torch.bfloat16
        and acc_partial.is_contiguous()
        and w_vc.device == dev
        and out.device == dev
        and kv_splits > 0
        and 0 < T <= REDUCE_MAX_TOKENS
        and heads <= h_padded
        and weight_covered(w_vc, heads, K)
        and out.shape == (T, heads, w_vc.shape[2])
        and out.is_contiguous()
        and not _overlaps(out, acc_partial)
        and not _overlaps(out, w_vc)
        and (lse_partial is None or not _overlaps(out, lse_partial))
    )


def _reduce_block_n(tokens: int, heads: int, n: int) -> int:
    # A token a program: the narrowest value block whose programs still fit one
    # wave of the GPU.
    blocks = [b for b in (32, 64, 128) if n % b == 0]
    for block_n in blocks:
        if heads * tokens * (n // block_n) <= 256:
            return block_n
    return blocks[-1]


def mla_reduce_v_absorb(
    lse_partial: torch.Tensor,
    acc_partial: torch.Tensor,
    active_splits: int,
    w_vc: torch.Tensor,
    out: torch.Tensor,
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``mla_v_absorb(reduce(lse_partial, acc_partial), w_vc, out, gate)`` in one
    launch; reduce is _sparse_mla_reduce_kernel's log2 merge of ``active_splits``
    splits rounded to bf16. lse_partial is [T, splits, H_padded] fp32 (log2),
    acc_partial [T, splits, H_padded, K] bf16. Caller checks reduce_covered.

    The merge and the dot sum in other orders than the unfused pair, so results
    agree to rounding, not bit for bit.
    """
    H = w_vc.shape[0] if w_vc.dim() == 3 else -1
    if not out.is_contiguous():
        raise ValueError("out must be contiguous for mla_reduce_v_absorb")
    if gate is not None and _overlaps(out, gate):
        raise ValueError("out must not share storage with its gate")
    if not reduce_covered(
        acc_partial,
        H,
        w_vc,
        out,
        lse_partial=lse_partial,
        active_splits=active_splits,
    ):
        raise ValueError("inputs not covered by mla_reduce_v_absorb")
    T, kv_splits, h_padded, K = acc_partial.shape
    H, _, N = w_vc.shape
    dev = acc_partial.device
    has_gate = gate is not None
    if has_gate:
        if not gate_covered(gate, T, H, N) or gate.device != dev:
            raise ValueError(f"gate must be bf16 ({T}, {H * N}) on {dev}")
    if T == 1 and N % 16 == 0 and K % 256 == 0:
        _reduce_v_absorb_gemv_kernel[(H, N // 16, 1)](
            lse_partial,
            acc_partial,
            w_vc,
            out,
            gate if has_gate else out,
            *w_vc.stride(),
            out.stride(0),
            out.stride(1),
            gate.stride(0) if has_gate else 0,
            KV_SPLITS=kv_splits,
            ACTIVE_SPLITS=active_splits,
            ACTIVE_SPLITS_POW2=triton.next_power_of_2(active_splits),
            H_PADDED=h_padded,
            K=K,
            N=N,
            BLOCK_N=16,
            BLOCK_K=256,
            HAS_GATE=has_gate,
            num_warps=4,
        )
        return out
    # Multi-token MFMA tiling (MI355X-measured): reuses W_vc across real token
    # rows when 1-token/CTA oversubscribes the 256 CUs (e.g. T=16).
    if T >= 12 and active_splits <= 8 and N % 32 == 0:
        if T <= 16 and K % 512 == 0:
            block_t, block_n, block_k = 4, 32, 512
        elif K % 256 == 0:
            block_t, block_n, block_k = 8, 32, 256
        else:
            block_t, block_n = 8, 32
            block_k = next(b for b in (256, 128, 64) if K % b == 0)
        _reduce_v_absorb_mt_kernel[(H, N // block_n, (T + block_t - 1) // block_t)](
            lse_partial,
            acc_partial,
            w_vc,
            out,
            gate if has_gate else out,
            T,
            *w_vc.stride(),
            out.stride(0),
            out.stride(1),
            gate.stride(0) if has_gate else 0,
            KV_SPLITS=kv_splits,
            ACTIVE_SPLITS=active_splits,
            ACTIVE_SPLITS_POW2=triton.next_power_of_2(active_splits),
            H_PADDED=h_padded,
            K=K,
            N=N,
            BLOCK_T=block_t,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            HAS_GATE=has_gate,
            num_warps=4,
        )
        return out
    block_n = _reduce_block_n(T, H, N)
    # MI355X, K=512, 1-15 rows (cold L2): one K block, its loads all in flight,
    # beats 64/128/256-wide blocks by 0.4-15 us.
    block_k = next(b for b in (512, 256, 128, 64) if K % b == 0)
    _reduce_v_absorb_kernel[(H, N // block_n, T)](
        lse_partial,
        acc_partial,
        w_vc,
        out,
        gate if has_gate else out,
        *w_vc.stride(),
        out.stride(0),
        out.stride(1),
        gate.stride(0) if has_gate else 0,
        KV_SPLITS=kv_splits,
        ACTIVE_SPLITS=active_splits,
        ACTIVE_SPLITS_POW2=triton.next_power_of_2(active_splits),
        H_PADDED=h_padded,
        K=K,
        N=N,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        HAS_GATE=has_gate,
    )
    return out
