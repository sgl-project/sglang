"""Zero-float-atomic split-vocab 2-stage histogram top-p / min-p kernels.

Implements exact, tie-preserving top-p and min-p probability renormalization
and fused Gumbel-max categorical sampling directly over dense
``(num_rows, vocab_size)`` tensors:
- ``top_p_min_p_renorm_probs`` / ``softmax_top_p_min_p_renorm`` (renorm probs)
- ``top_p_min_p_sample_from_probs`` / ``softmax_top_p_min_p_sample`` (zero
  ``[B, V]`` renorm/random-tensor materialization fused Gumbel-max sampling)

Algorithm overview (for ``vocab_size > 1024``):
1. Split each row across ``splits`` CTAs so small/medium batches still saturate
   GPU SMs, using per-split buffers (zero float atomics, zero histogram atomics)
   and fixed-order cross-split reductions for bitwise determinism across calls
   and TP ranks.
2. Stage 1 computes a 256-bin coarse IEEE-754 fp32 exponent/mantissa histogram
   per split via ``tl.histogram`` (fused with softmax in the logits path),
   then brackets the cutoff using complement mass bounds.
3. Stage 2 refines within ``[lo_b, hi_b]`` with a second 256-bin ``tl.histogram``
   and exact per-split ``above`` / ``below`` mass and ``min`` / ``max`` bits.
4. Narrow-band collection gathers at most ``MAX_CAND`` (512) candidate bit
   patterns in ``[lo2, hi2]`` and resolves the exact cutoff via ``tl.sort``.
5. Stage 5 either writes renormalized probabilities (renorm path) or evaluates
   in-register Philox Gumbel-max scores per split followed by a fixed-order
   1-CTA fold over ``splits`` (sample path, zero ``[B, V]`` writes).
6. Any adversarial row (e.g. >512 distinct values inside a single fine bin)
   cleanly falls back to an exact 11-pass 8-way bit-level binary search
   covering ``[0, max_bits + 1]`` to 0-ULP precision.

For ``vocab_size <= 1024``, a single-CTA exact register sort handles the row in
one kernel launch with zero scratch allocations.

Coverage:
- Devices: CUDA (Triton)
- Input dtypes: float32, bfloat16, float16 (last-dim contiguous, ``stride(-1) == 1``)
- Output dtype: float32 (renorm) or int32/int64 (sample)
- Shapes: arbitrary 2D ``(num_rows, vocab_size)`` with optional
  ``rows_per_request >= 1`` parameter broadcasting (no ``repeat_interleave``).
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import triton
import triton.language as tl

_SMALL_VOCAB_LIMIT = 1024
_MAX_CAND = 512
_SPLITS_PAD = 64
_SPLIT_BLOCK = 2048
_ALIGN_ELEMS = 16
_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SAMPLE_OUT_DTYPES = (torch.int32, torch.int64)
_WARMED_WARMUP_KEYS: set[tuple[int, bool, torch.dtype]] = set()


def _align(n: int) -> int:
    return ((n + _ALIGN_ELEMS - 1) // _ALIGN_ELEMS) * _ALIGN_ELEMS


def _choose_splits(num_rows: int, vocab_size: int) -> int:
    if num_rows <= 1:
        target = 64
    elif num_rows <= 4:
        target = 32
    elif num_rows <= 16:
        target = 16
    elif num_rows <= 128:
        target = 8
    else:
        target = 4
    max_useful = max(1, triton.cdiv(vocab_size, _SPLIT_BLOCK))
    return min(target, max_useful, _SPLITS_PAD)


def _validate_2d_input(tensor: torch.Tensor, name: str) -> None:
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape={tuple(tensor.shape)}")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor, got device={tensor.device}")
    if tensor.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"{name} dtype must be one of {_SUPPORTED_DTYPES}, got {tensor.dtype}"
        )
    if tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must be contiguous in the last dimension, got strides={tensor.stride()}"
        )


def _validate_rows_per_request(num_rows: int, rows_per_request: int) -> int:
    if rows_per_request < 1:
        raise ValueError(f"rows_per_request must be >= 1, got {rows_per_request}")
    if num_rows % rows_per_request != 0:
        raise ValueError(
            f"num_rows ({num_rows}) must be divisible by rows_per_request ({rows_per_request})"
        )
    return num_rows // rows_per_request


def _prepare_out(inp: torch.Tensor, out: Optional[torch.Tensor]) -> torch.Tensor:
    if out is None:
        return torch.empty(inp.shape, dtype=torch.float32, device=inp.device)
    if out.shape != inp.shape:
        raise ValueError(
            f"out shape {tuple(out.shape)} must match input shape {tuple(inp.shape)}"
        )
    if out.device != inp.device:
        raise ValueError(
            f"out device {out.device} must match input device {inp.device}"
        )
    if out.dtype != torch.float32:
        raise ValueError(f"out dtype must be torch.float32, got {out.dtype}")
    if out.stride(-1) != 1:
        raise ValueError(
            f"out must be contiguous in the last dimension, got strides={out.stride()}"
        )
    return out


def _prepare_sample_out(inp: torch.Tensor, out: Optional[torch.Tensor]) -> torch.Tensor:
    num_rows = inp.shape[0]
    if out is None:
        return torch.empty((num_rows,), dtype=torch.int32, device=inp.device)
    if out.shape != (num_rows,):
        raise ValueError(f"out shape {tuple(out.shape)} must be ({num_rows},)")
    if out.device != inp.device:
        raise ValueError(
            f"out device {out.device} must match input device {inp.device}"
        )
    if out.dtype not in _SAMPLE_OUT_DTYPES:
        raise ValueError(
            f"out dtype must be one of {_SAMPLE_OUT_DTYPES}, got {out.dtype}"
        )
    if not out.is_contiguous():
        raise ValueError(f"out must be contiguous, got strides={out.stride()}")
    return out


def _draw_seed_buf(
    device: torch.device, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    # A 1-element CUDA randint advances PyTorch's Philox state per replay inside
    # CUDA Graphs and stays synchronized across TP ranks on the default RNG.
    return torch.randint(
        0,
        1 << 62,
        (1,),
        dtype=torch.int64,
        device=device,
        generator=generator,
    )


def _prepare_param(
    param: Union[torch.Tensor, float, None],
    *,
    name: str,
    num_reqs: int,
    device: torch.device,
    default_scalar: float,
    dummy_tensor: torch.Tensor,
) -> Tuple[torch.Tensor, float, bool]:
    """Normalize an optional scalar/tensor per-request parameter.

    Returns ``(tensor_ptr_arg, scalar_value, is_tensor)``. When ``is_tensor`` is
    False, ``dummy_tensor`` is passed only to satisfy Triton pointer typing and
    is never dereferenced inside the kernel.
    """
    if param is None:
        return dummy_tensor, default_scalar, False
    if isinstance(param, torch.Tensor):
        if param.device != device:
            raise ValueError(
                f"{name} device {param.device} must match input device {device}"
            )
        flat = param.reshape(-1)
        if flat.numel() == 1:
            if flat.dtype != torch.float32 or not flat.is_contiguous():
                flat = flat.to(dtype=torch.float32).contiguous()
            # Keep single-element tensor as a 1-element stride-0 view via
            # broadcast-aware load (handled by PARAM_IS_SCALAR_TENSOR? No:
            # expanding or checking numel == 1 avoids host sync!).
            if num_reqs > 1:
                flat = flat.expand(num_reqs).contiguous()
            return flat, default_scalar, True
        if flat.numel() != num_reqs:
            raise ValueError(
                f"{name} must have 1 or {num_reqs} elements, got {flat.numel()}"
            )
        if flat.dtype != torch.float32 or not flat.is_contiguous():
            flat = flat.to(dtype=torch.float32).contiguous()
        return flat, default_scalar, True
    return dummy_tensor, float(param), False


@triton.jit
def _row_philox_seed(SeedPtr, row):
    seed64 = tl.load(SeedPtr).to(tl.uint64, bitcast=True)
    s0 = (seed64 & 0xFFFFFFFF).to(tl.uint32)
    s1 = ((seed64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    row_u = row.to(tl.uint32)
    k0 = s0 + row_u * tl.full((), 0x9E3779B1, tl.uint32)
    k1 = s1 ^ (row_u * tl.full((), 0x85EBCA6B, tl.uint32))
    return ((k1.to(tl.uint64) << 32) | k0.to(tl.uint64)).to(tl.int64, bitcast=True)


@triton.jit
def _gumbel_packed_key(row_seed, offs, p, keep):
    # Full 32-bit uniform resolution near 0 via E = -ln(1 - v) prevents
    # fp32 quantization clumping at large vocab sizes (>200k).
    r_u32 = tl.randint(row_seed, offs.to(tl.int32)).to(tl.uint32, bitcast=True)
    v = (r_u32.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    v = tl.minimum(v, 0.9999999403953552)
    e = tl.where(
        v < 1e-3,
        v * (1.0 + v * (0.5 + v * 0.33333334)),
        -tl.log(1.0 - v),
    )
    score = tl.where(keep, p / e, 0.0)
    s_bits = score.to(tl.uint32, bitcast=True)
    # High 32 bits: (s_bits + 1) in [1, 0x7f800001] (bit 63 is 0 -> non-negative int64).
    # Low 32 bits: (0xFFFFFFFF - offs) so exact ties deterministically pick the lowest index.
    hi = (s_bits + tl.full((), 1, tl.uint32)).to(tl.uint64) << 32
    lo = (tl.full((), 0xFFFFFFFF, tl.uint32) - offs.to(tl.uint32)).to(tl.uint64)
    packed = (hi | lo).to(tl.int64, bitcast=True)
    return tl.where(keep, packed, tl.full((), 0, tl.int64))


@triton.jit
def _unpack_gumbel_token(best_key):
    return tl.where(
        best_key > 0,
        (0xFFFFFFFF - (best_key & 0xFFFFFFFF)).to(tl.int64),
        tl.full((), 0, tl.int64),
    )


@triton.jit
def _probs_from_source(
    SrcPtr,
    base,
    offs,
    mask,
    t,
    safe_gm,
    inv_gs,
    FROM_LOGITS: tl.constexpr,
):
    if FROM_LOGITS:
        x = (
            tl.load(SrcPtr + base + offs, mask=mask, other=-float("inf")).to(tl.float32)
            / t
        )
        if safe_gm == float("inf"):
            p = tl.where(mask & (x == float("inf")), inv_gs, 0.0)
        else:
            valid_x = mask & (x == x) & (x > -float("inf")) & (inv_gs > 0.0)
            p = tl.where(valid_x, tl.exp(x - safe_gm) * inv_gs, 0.0)
        return tl.where((p == p) & (p > 0.0) & (p < float("inf")), p, 0.0)
    raw = tl.load(SrcPtr + base + offs, mask=mask, other=0.0).to(tl.float32)
    return tl.where(mask & (raw == raw) & (raw > 0.0) & (raw < float("inf")), raw, 0.0)


# ---------------------------------------------------------------------------
# Small-vocab (<= 1024) single-CTA exact register sort kernels
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=["src_row_stride", "out_row_stride", "vocab", "rows_per_request"]
)
def _small_vocab_renorm_kernel(
    SrcPtr,
    TempsPtr,
    TopPsPtr,
    MinPsPtr,
    OutPtr,
    temp_scalar,
    top_p_scalar,
    min_p_scalar,
    src_row_stride,
    out_row_stride,
    vocab,
    rows_per_request,
    FROM_LOGITS: tl.constexpr,
    HAS_TEMP_TENSOR: tl.constexpr,
    APPLY_TOP_P: tl.constexpr,
    HAS_TOP_P_TENSOR: tl.constexpr,
    APPLY_MIN_P: tl.constexpr,
    HAS_MIN_P_TENSOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req = row // rows_per_request
    offs = tl.arange(0, BLOCK)
    mask = offs < vocab

    if FROM_LOGITS:
        t = tl.load(TempsPtr + req).to(tl.float32) if HAS_TEMP_TENSOR else temp_scalar
        raw = tl.load(
            SrcPtr + row * src_row_stride + offs, mask=mask, other=-float("inf")
        ).to(tl.float32)
        x = raw / t
        is_pos_inf = mask & (x == float("inf"))
        has_pos_inf = tl.max(is_pos_inf.to(tl.int32), 0) > 0
        if has_pos_inf:
            cnt_inf = tl.sum(tl.where(is_pos_inf, 1.0, 0.0), 0)
            p = tl.where(is_pos_inf, 1.0 / cnt_inf, 0.0)
        else:
            valid_x = mask & (x == x) & (x > -float("inf"))
            m = tl.max(tl.where(valid_x, x, -float("inf")), 0)
            safe_m = tl.where(m == -float("inf"), 0.0, m)
            ex = tl.where(valid_x, tl.exp(x - safe_m), 0.0)
            s = tl.sum(ex, 0)
            inv_s = tl.where(s > 0.0, 1.0 / s, 0.0)
            p = ex * inv_s
    else:
        raw = tl.load(SrcPtr + row * src_row_stride + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        p = tl.where(mask & (raw == raw) & (raw > 0.0) & (raw < float("inf")), raw, 0.0)

    max_p = tl.max(p, 0)
    if max_p <= 0.0:
        tl.store(OutPtr + row * out_row_stride + offs, 0.0, mask=mask)
        return

    top_p = (
        tl.load(TopPsPtr + req).to(tl.float32)
        if (APPLY_TOP_P and HAS_TOP_P_TENSOR)
        else tl.full((), top_p_scalar, tl.float32)
    )
    min_p = (
        tl.load(MinPsPtr + req).to(tl.float32)
        if (APPLY_MIN_P and HAS_MIN_P_TENSOR)
        else min_p_scalar
    )
    min_p = tl.minimum(tl.maximum(min_p, 0.0), 1.0)
    min_thresh = max_p * min_p if APPLY_MIN_P else 0.0

    if APPLY_TOP_P:
        if top_p >= 1.0:
            cutoff = 0.0
        elif top_p <= 0.0:
            cutoff = max_p
        else:
            bits = tl.where(mask & (p > 0.0), p.to(tl.int32, bitcast=True), -1)
            sb = tl.sort(bits, descending=True)
            sv = tl.where(sb >= 0, sb.to(tl.float32, bitcast=True), 0.0)
            sv64 = sv.to(tl.float64)
            cs64 = tl.cumsum(sv64, 0)
            top_p64 = top_p.to(tl.float64)
            pre_keep = (sb >= 0) & (((cs64 - sv64) < top_p64) | (offs == 0))
            cutoff = tl.min(tl.where(pre_keep, sv, float("inf")), 0)
    else:
        cutoff = 0.0

    thresh = tl.maximum(cutoff, min_thresh)
    keep = mask & (p > 0.0) & (p >= thresh)
    kept_sum = tl.sum(tl.where(keep, p, 0.0), 0)
    inv_kept = tl.where(kept_sum > 0.0, 1.0 / kept_sum, 0.0)
    tl.store(
        OutPtr + row * out_row_stride + offs,
        tl.where(keep, p * inv_kept, 0.0),
        mask=mask,
    )


@triton.jit(do_not_specialize=["src_row_stride", "vocab", "rows_per_request"])
def _small_vocab_sample_kernel(
    SrcPtr,
    TempsPtr,
    TopPsPtr,
    MinPsPtr,
    SeedPtr,
    OutTokensPtr,
    temp_scalar,
    top_p_scalar,
    min_p_scalar,
    src_row_stride,
    vocab,
    rows_per_request,
    FROM_LOGITS: tl.constexpr,
    HAS_TEMP_TENSOR: tl.constexpr,
    APPLY_TOP_P: tl.constexpr,
    HAS_TOP_P_TENSOR: tl.constexpr,
    APPLY_MIN_P: tl.constexpr,
    HAS_MIN_P_TENSOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req = row // rows_per_request
    offs = tl.arange(0, BLOCK)
    mask = offs < vocab

    if FROM_LOGITS:
        t = tl.load(TempsPtr + req).to(tl.float32) if HAS_TEMP_TENSOR else temp_scalar
        raw = tl.load(
            SrcPtr + row * src_row_stride + offs, mask=mask, other=-float("inf")
        ).to(tl.float32)
        x = raw / t
        is_pos_inf = mask & (x == float("inf"))
        has_pos_inf = tl.max(is_pos_inf.to(tl.int32), 0) > 0
        if has_pos_inf:
            cnt_inf = tl.sum(tl.where(is_pos_inf, 1.0, 0.0), 0)
            p = tl.where(is_pos_inf, 1.0 / cnt_inf, 0.0)
        else:
            valid_x = mask & (x == x) & (x > -float("inf"))
            m = tl.max(tl.where(valid_x, x, -float("inf")), 0)
            safe_m = tl.where(m == -float("inf"), 0.0, m)
            ex = tl.where(valid_x, tl.exp(x - safe_m), 0.0)
            s = tl.sum(ex, 0)
            inv_s = tl.where(s > 0.0, 1.0 / s, 0.0)
            p = ex * inv_s
    else:
        raw = tl.load(SrcPtr + row * src_row_stride + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        p = tl.where(mask & (raw == raw) & (raw > 0.0) & (raw < float("inf")), raw, 0.0)

    max_p = tl.max(p, 0)
    if max_p <= 0.0:
        tl.store(
            OutTokensPtr + row,
            tl.full((), 0, tl.int64).to(OutTokensPtr.dtype.element_ty),
        )
        return

    top_p = (
        tl.load(TopPsPtr + req).to(tl.float32)
        if (APPLY_TOP_P and HAS_TOP_P_TENSOR)
        else tl.full((), top_p_scalar, tl.float32)
    )
    min_p = (
        tl.load(MinPsPtr + req).to(tl.float32)
        if (APPLY_MIN_P and HAS_MIN_P_TENSOR)
        else min_p_scalar
    )
    min_p = tl.minimum(tl.maximum(min_p, 0.0), 1.0)
    min_thresh = max_p * min_p if APPLY_MIN_P else 0.0

    if APPLY_TOP_P:
        if top_p >= 1.0:
            cutoff = 0.0
        elif top_p <= 0.0:
            cutoff = max_p
        else:
            bits = tl.where(mask & (p > 0.0), p.to(tl.int32, bitcast=True), -1)
            sb = tl.sort(bits, descending=True)
            sv = tl.where(sb >= 0, sb.to(tl.float32, bitcast=True), 0.0)
            sv64 = sv.to(tl.float64)
            cs64 = tl.cumsum(sv64, 0)
            top_p64 = top_p.to(tl.float64)
            pre_keep = (sb >= 0) & (((cs64 - sv64) < top_p64) | (offs == 0))
            cutoff = tl.min(tl.where(pre_keep, sv, float("inf")), 0)
    else:
        cutoff = 0.0

    thresh = tl.maximum(cutoff, min_thresh)
    keep = mask & (p > 0.0) & (p >= thresh)
    row_seed = _row_philox_seed(SeedPtr, row)
    key = _gumbel_packed_key(row_seed, offs, p, keep)
    tok = _unpack_gumbel_token(tl.max(key, 0))
    tl.store(OutTokensPtr + row, tok.to(OutTokensPtr.dtype.element_ty))


# ---------------------------------------------------------------------------
# Split-vocab Stage 1 kernels (logits path & probs path)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["vocab", "splits", "split_size_16", "rows_per_request"])
def _softmax_stats_split_kernel(
    Logits,
    Temps,
    PMax,
    PSum,
    temp_scalar,
    row_stride,
    vocab,
    rows_per_request,
    splits,
    split_size_16,
    HAS_TEMP_TENSOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    req = row // rows_per_request
    t = tl.load(Temps + req).to(tl.float32) if HAS_TEMP_TENSOR else temp_scalar
    base = row * row_stride
    start = split * (split_size_16 << 4)
    end = tl.minimum(start + (split_size_16 << 4), vocab)
    m = -float("inf")
    s = 0.0
    offs = start + tl.arange(0, BLOCK)
    while start < end:
        mask = offs < end
        x = (
            tl.load(Logits + base + offs, mask=mask, other=-float("inf")).to(tl.float32)
            / t
        )
        is_pos_inf = mask & (x == float("inf"))
        has_pos_inf = tl.max(is_pos_inf.to(tl.int32), 0) > 0
        if has_pos_inf:
            inf_cnt = tl.sum(tl.where(is_pos_inf, 1.0, 0.0), 0)
            s = tl.where(m == float("inf"), s + inf_cnt, inf_cnt)
            m = float("inf")
        elif m < float("inf"):
            valid_x = mask & (x == x) & (x > -float("inf"))
            bm = tl.max(tl.where(valid_x, x, -float("inf")), 0)
            new_m = tl.maximum(m, bm)
            safe_new_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            scale = tl.where(m == -float("inf"), 0.0, tl.exp(m - safe_new_m))
            s = s * scale + tl.sum(tl.where(valid_x, tl.exp(x - safe_new_m), 0.0), 0)
            m = new_m
        start += BLOCK
        offs += BLOCK
    tl.store(PMax + row * splits + split, m)
    tl.store(PSum + row * splits + split, s)


@triton.jit(do_not_specialize=["vocab", "splits", "split_size_16", "rows_per_request"])
def _softmax_write_chist_split_kernel(
    Logits,
    Temps,
    PMax,
    PSum,
    OutProbs,
    PHist,
    MaxPBitsOut,
    TotMassOut,
    RowSafeGMOut,
    RowInvGSOut,
    temp_scalar,
    row_stride,
    out_row_stride,
    vocab,
    rows_per_request,
    splits,
    split_size_16,
    HAS_TEMP_TENSOR: tl.constexpr,
    COMPUTE_HIST: tl.constexpr,
    WRITE_PROBS: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    req = row // rows_per_request
    t = tl.load(Temps + req).to(tl.float32) if HAS_TEMP_TENSOR else temp_scalar

    s_offs = tl.arange(0, SPLITS_PAD)
    s_mask = s_offs < splits
    pm = tl.load(PMax + row * splits + s_offs, mask=s_mask, other=-float("inf"))
    ps = tl.load(PSum + row * splits + s_offs, mask=s_mask, other=0.0)
    gm = tl.max(pm, 0)
    gm_is_inf = gm == float("inf")
    if gm_is_inf:
        gs = tl.sum(tl.where(s_mask & (pm == float("inf")), ps, 0.0), 0)
        safe_gm = 0.0
    else:
        safe_gm = tl.where(gm == -float("inf"), 0.0, gm)
        gs = tl.sum(
            tl.where(s_mask & (pm > -float("inf")), ps * tl.exp(pm - safe_gm), 0.0), 0
        )
    inv_gs = tl.where(gs > 0.0, 1.0 / gs, 0.0)
    if split == 0:
        max_p = tl.where(gs > 0.0, inv_gs, 0.0)
        tl.store(MaxPBitsOut + row, max_p.to(tl.int32, bitcast=True))
        tl.store(TotMassOut + row, tl.where(gs > 0.0, 1.0, 0.0))
        tl.store(RowSafeGMOut + row, tl.where(gm_is_inf, float("inf"), safe_gm))
        tl.store(RowInvGSOut + row, inv_gs)

    base = row * row_stride
    out_base = row * out_row_stride
    start = split * (split_size_16 << 4)
    split_start = start
    end = tl.minimum(start + (split_size_16 << 4), vocab)
    if COMPUTE_HIST:
        hist = tl.zeros((256,), dtype=tl.int32)
        n_blocks = tl.full((), 0, tl.int32)
    offs = start + tl.arange(0, BLOCK)
    while start < end:
        mask = offs < end
        x = (
            tl.load(Logits + base + offs, mask=mask, other=-float("inf")).to(tl.float32)
            / t
        )
        if gm_is_inf:
            p = tl.where(mask & (x == float("inf")), inv_gs, 0.0)
        else:
            valid_x = mask & (x == x) & (x > -float("inf")) & (gs > 0.0)
            p = tl.where(valid_x, tl.exp(x - safe_gm) * inv_gs, 0.0)
        p = tl.where((p == p) & (p > 0.0), p, 0.0)
        if WRITE_PROBS:
            tl.store(OutProbs + out_base + offs, p, mask=mask)
        if COMPUTE_HIST:
            bits = p.to(tl.int32, bitcast=True)
            b = tl.where(
                mask & (bits > 0), tl.minimum(tl.maximum(bits >> 22, 1), 255), 0
            )
            hist += tl.histogram(b, 256)
            n_blocks += 1
        start += BLOCK
        offs += BLOCK
    if COMPUTE_HIST:
        valid_len = tl.maximum(end - split_start, 0)
        pad_n = n_blocks * BLOCK - valid_len
        b_offs = tl.arange(0, 256)
        hist = tl.where(b_offs == 0, hist - pad_n, hist)
        tl.store(PHist + (row * splits + split) * 256 + b_offs, hist)


@triton.jit(do_not_specialize=["vocab", "splits", "split_size_16"])
def _probs_coarse_hist_split_kernel(
    SrcProbs,
    PMax,
    PSum,
    PHist,
    src_row_stride,
    vocab,
    splits,
    split_size_16,
    COMPUTE_HIST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    base = row * src_row_stride
    start = split * (split_size_16 << 4)
    split_start = start
    end = tl.minimum(start + (split_size_16 << 4), vocab)
    max_p = 0.0
    sum_p = 0.0
    if COMPUTE_HIST:
        hist = tl.zeros((256,), dtype=tl.int32)
        n_blocks = tl.full((), 0, tl.int32)
    offs = start + tl.arange(0, BLOCK)
    while start < end:
        mask = offs < end
        raw = tl.load(SrcProbs + base + offs, mask=mask, other=0.0).to(tl.float32)
        p = tl.where(mask & (raw == raw) & (raw > 0.0) & (raw < float("inf")), raw, 0.0)
        max_p = tl.maximum(max_p, tl.max(p, 0))
        sum_p += tl.sum(p, 0)
        if COMPUTE_HIST:
            bits = p.to(tl.int32, bitcast=True)
            b = tl.where(
                mask & (bits > 0), tl.minimum(tl.maximum(bits >> 22, 1), 255), 0
            )
            hist += tl.histogram(b, 256)
            n_blocks += 1
        start += BLOCK
        offs += BLOCK
    tl.store(PMax + row * splits + split, max_p)
    tl.store(PSum + row * splits + split, sum_p)
    if COMPUTE_HIST:
        valid_len = tl.maximum(end - split_start, 0)
        pad_n = n_blocks * BLOCK - valid_len
        b_offs = tl.arange(0, 256)
        hist = tl.where(b_offs == 0, hist - pad_n, hist)
        tl.store(PHist + (row * splits + split) * 256 + b_offs, hist)


# ---------------------------------------------------------------------------
# Shared Stage 2..5 split-vocab kernels
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["splits", "rows_per_request"])
def _top_p_bracket1_kernel(
    PHist,
    PMax,
    PSum,
    TopPs,
    MinPs,
    MaxPBitsIO,
    TotMassIO,
    RowSafeGMOut,
    RowInvGSOut,
    LoBits,
    HiBits,
    ShiftOut,
    ModeOut,
    ThreshBitsOut,
    top_p_scalar,
    min_p_scalar,
    rows_per_request,
    splits,
    STATS_MODE: tl.constexpr,
    APPLY_TOP_P: tl.constexpr,
    HAS_TOP_P_TENSOR: tl.constexpr,
    HAS_MIN_P_TENSOR: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
):
    # STATS_MODE: 0 = precomputed, 1 = reduce probs stats, 2 = reduce logits stats
    # ModeOut: 0 = refine, 1 = thresh_known_need_sum (ThreshBitsOut set), 2 = fallback
    row = tl.program_id(0).to(tl.int64)
    req = row // rows_per_request

    if STATS_MODE == 1:
        s_offs = tl.arange(0, SPLITS_PAD)
        s_mask = s_offs < splits
        pm = tl.load(PMax + row * splits + s_offs, mask=s_mask, other=0.0)
        ps = tl.load(PSum + row * splits + s_offs, mask=s_mask, other=0.0)
        max_p = tl.max(pm, 0)
        tot_mass = tl.sum(tl.where(s_mask, ps, 0.0), 0)
        max_b = max_p.to(tl.int32, bitcast=True)
        tl.store(MaxPBitsIO + row, max_b)
        tl.store(TotMassIO + row, tot_mass)
    elif STATS_MODE == 2:
        s_offs = tl.arange(0, SPLITS_PAD)
        s_mask = s_offs < splits
        pm = tl.load(PMax + row * splits + s_offs, mask=s_mask, other=-float("inf"))
        ps = tl.load(PSum + row * splits + s_offs, mask=s_mask, other=0.0)
        gm = tl.max(pm, 0)
        gm_is_inf = gm == float("inf")
        if gm_is_inf:
            gs = tl.sum(tl.where(s_mask & (pm == float("inf")), ps, 0.0), 0)
            safe_gm = 0.0
        else:
            safe_gm = tl.where(gm == -float("inf"), 0.0, gm)
            gs = tl.sum(
                tl.where(s_mask & (pm > -float("inf")), ps * tl.exp(pm - safe_gm), 0.0),
                0,
            )
        inv_gs = tl.where(gs > 0.0, 1.0 / gs, 0.0)
        max_p = tl.where(gs > 0.0, inv_gs, 0.0)
        tot_mass = tl.where(gs > 0.0, 1.0, 0.0)
        max_b = max_p.to(tl.int32, bitcast=True)
        tl.store(MaxPBitsIO + row, max_b)
        tl.store(TotMassIO + row, tot_mass)
        tl.store(RowSafeGMOut + row, tl.where(gm_is_inf, float("inf"), safe_gm))
        tl.store(RowInvGSOut + row, inv_gs)
    else:
        max_b = tl.load(MaxPBitsIO + row)
        max_p = max_b.to(tl.float32, bitcast=True)
        tot_mass = tl.load(TotMassIO + row)

    if (max_b <= 0) or (tot_mass <= 0.0):
        tl.store(ThreshBitsOut + row, 1)
        tl.store(ModeOut + row, 1)
        return

    top_p = (
        tl.load(TopPs + req).to(tl.float32)
        if (APPLY_TOP_P and HAS_TOP_P_TENSOR)
        else top_p_scalar
    )
    min_p = tl.load(MinPs + req).to(tl.float32) if HAS_MIN_P_TENSOR else min_p_scalar
    min_p = tl.minimum(tl.maximum(min_p, 0.0), 1.0)
    mp_b = tl.minimum((max_p * min_p).to(tl.int32, bitcast=True), max_b)

    if (not APPLY_TOP_P) or (top_p >= 1.0) or (top_p <= 0.0) or (tot_mass <= top_p):
        tau_b = max_b if (APPLY_TOP_P and top_p <= 0.0) else tl.full((), 0, tl.int32)
        tau_b = tl.maximum(tau_b, mp_b)
        tl.store(ThreshBitsOut + row, tau_b)
        tl.store(ModeOut + row, 1)
        return

    # Values > 2.0 (bits >= 0x40000000) fall outside the [0, 2) coarse bin range;
    # route them directly to the exact fallback search.
    if max_b >= 0x40000000:
        tl.store(ModeOut + row, 2)
        return

    b_offs = tl.arange(0, 256)
    cnt = tl.zeros((256,), dtype=tl.int32)
    for s in range(splits):
        cnt += tl.load(PHist + (row * splits + s) * 256 + b_offs)
    p_lo = (
        tl.where(b_offs <= 1, 0.0, (b_offs << 22).to(tl.float32, bitcast=True)) * 0.9999
    )
    p_hi = tl.where(
        b_offs == 0, 0.0, (((b_offs + 1) << 22) - 1).to(tl.float32, bitcast=True)
    )
    p_hi = tl.minimum(p_hi, max_p) * 1.0001
    cnt_f = cnt.to(tl.float32)
    m_lo = cnt_f * p_lo
    m_hi = cnt_f * p_hi
    pref_lo = tl.cumsum(m_lo, 0)
    pref_hi = tl.cumsum(m_hi, 0)
    tot_lo = tl.sum(m_lo, 0)
    tot_hi = tl.sum(m_hi, 0)
    # Complement bounds using total probability mass of the row.
    below_hi = pref_hi - m_hi
    below_lo = pref_lo - m_lo
    margin = tl.maximum(tot_mass * 1e-3, 1e-3)
    above_lo = tl.maximum(tot_lo - pref_lo + m_lo, tot_mass - below_hi - margin)
    above_hi = tl.minimum(tot_hi - pref_hi + m_hi, tot_mass - below_lo + margin)
    has_lo = tl.max(((above_lo >= top_p) & (cnt > 0)).to(tl.int32), 0) > 0
    b_lower = tl.where(
        has_lo, tl.max(tl.where((above_lo >= top_p) & (cnt > 0), b_offs, 0), 0), 0
    )
    has_hi = tl.max(((above_hi >= top_p) & (cnt > 0)).to(tl.int32), 0) > 0
    if not has_hi:
        tl.store(ThreshBitsOut + row, mp_b)
        tl.store(ModeOut + row, 1)
        return
    b_upper = tl.max(tl.where((above_hi >= top_p) & (cnt > 0), b_offs, 0), 0)
    b_lower = tl.minimum(b_lower, b_upper)

    lo_b = tl.where(b_lower <= 1, 0, b_lower << 22)
    hi_b = tl.minimum(((b_upper + 1) << 22) - 1, max_b)
    if mp_b > hi_b:
        tl.store(ThreshBitsOut + row, mp_b)
        tl.store(ModeOut + row, 1)
        return
    span = tl.maximum(hi_b - lo_b, 0)
    shift = tl.where(
        span < 256,
        0,
        tl.where(
            (span >> 4) < 256,
            4,
            tl.where(
                (span >> 8) < 256,
                8,
                tl.where(
                    (span >> 11) < 256,
                    11,
                    tl.where(
                        (span >> 14) < 256,
                        14,
                        tl.where(
                            (span >> 17) < 256,
                            17,
                            tl.where((span >> 20) < 256, 20, 23),
                        ),
                    ),
                ),
            ),
        ),
    )
    tl.store(LoBits + row, lo_b)
    tl.store(HiBits + row, hi_b)
    tl.store(ShiftOut + row, shift)
    tl.store(ModeOut + row, 0)


@triton.jit(do_not_specialize=["vocab", "splits", "split_size_16", "rows_per_request"])
def _top_p_fine_chist_split_kernel(
    SrcPtr,
    Temps,
    RowSafeGM,
    RowInvGS,
    LoBits,
    HiBits,
    BinShift,
    ModeIn,
    PHist,
    PAbove,
    PBelow,
    PMinB,
    PMaxB,
    temp_scalar,
    src_row_stride,
    vocab,
    rows_per_request,
    splits,
    split_size_16,
    FROM_LOGITS: tl.constexpr,
    HAS_TEMP_TENSOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    if tl.load(ModeIn + row) != 0:
        return
    req = row // rows_per_request
    t = (
        tl.load(Temps + req).to(tl.float32)
        if (FROM_LOGITS and HAS_TEMP_TENSOR)
        else temp_scalar
    )
    safe_gm = tl.load(RowSafeGM + row) if FROM_LOGITS else 0.0
    inv_gs = tl.load(RowInvGS + row) if FROM_LOGITS else 0.0
    lo_b = tl.load(LoBits + row)
    hi_b = tl.load(HiBits + row)
    shift = tl.load(BinShift + row)
    base = row * src_row_stride
    start = split * (split_size_16 << 4)
    end = tl.minimum(start + (split_size_16 << 4), vocab)
    hist = tl.zeros((256,), dtype=tl.int32)
    above_acc = 0.0
    below_acc = 0.0
    min_in = tl.full((), 0x7FFFFFFF, tl.int32)
    max_in = tl.full((), -1, tl.int32)
    in_cnt = tl.full((), 0, tl.int32)
    n_blocks = tl.full((), 0, tl.int32)
    offs = start + tl.arange(0, BLOCK)
    while start < end:
        mask = offs < end
        p = _probs_from_source(
            SrcPtr, base, offs, mask, t, safe_gm, inv_gs, FROM_LOGITS
        )
        bits = p.to(tl.int32, bitcast=True)
        above_acc += tl.sum(tl.where(mask & (bits > hi_b), p, 0.0), 0)
        below_acc += tl.sum(tl.where(mask & (bits < lo_b), p, 0.0), 0)
        in_rng = mask & (bits >= lo_b) & (bits <= hi_b)
        min_in = tl.minimum(min_in, tl.min(tl.where(in_rng, bits, 0x7FFFFFFF), 0))
        max_in = tl.maximum(max_in, tl.max(tl.where(in_rng, bits, -1), 0))
        b2 = tl.where(in_rng, tl.minimum((bits - lo_b) >> shift, 255), 0)
        hist += tl.histogram(b2, 256)
        in_cnt += tl.sum(in_rng.to(tl.int32), 0)
        n_blocks += 1
        start += BLOCK
        offs += BLOCK
    non_in = n_blocks * BLOCK - in_cnt
    b_offs = tl.arange(0, 256)
    hist = tl.where(b_offs == 0, hist - non_in, hist)
    tl.store(PHist + (row * splits + split) * 256 + b_offs, hist)
    tl.store(PAbove + row * splits + split, above_acc)
    tl.store(PBelow + row * splits + split, below_acc)
    tl.store(PMinB + row * splits + split, min_in)
    tl.store(PMaxB + row * splits + split, max_in)


@triton.jit(do_not_specialize=["splits", "rows_per_request"])
def _top_p_bracket2_kernel(
    PHist,
    PAbove,
    PBelow,
    PMinB,
    PMaxB,
    TopPs,
    MinPs,
    MaxPBitsIn,
    TotMassIn,
    LoBits,
    HiBits,
    BinShift,
    ModeIO,
    ThreshBitsOut,
    RowCntOut,
    top_p_scalar,
    min_p_scalar,
    rows_per_request,
    splits,
    HAS_TOP_P_TENSOR: tl.constexpr,
    HAS_MIN_P_TENSOR: tl.constexpr,
    MAX_CAND: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(ModeIO + row) != 0:
        return
    req = row // rows_per_request
    top_p = tl.load(TopPs + req).to(tl.float32) if HAS_TOP_P_TENSOR else top_p_scalar
    min_p = tl.load(MinPs + req).to(tl.float32) if HAS_MIN_P_TENSOR else min_p_scalar
    min_p = tl.minimum(tl.maximum(min_p, 0.0), 1.0)
    max_b = tl.load(MaxPBitsIn + row)
    max_p = max_b.to(tl.float32, bitcast=True)
    tot_mass = tl.load(TotMassIn + row)
    mp_b = tl.minimum((max_p * min_p).to(tl.int32, bitcast=True), max_b)
    lo_b = tl.load(LoBits + row)
    hi_b = tl.load(HiBits + row)
    shift = tl.load(BinShift + row)

    b_offs = tl.arange(0, 256)
    cnt = tl.zeros((256,), dtype=tl.int32)
    above0 = 0.0
    below0 = 0.0
    g_min = tl.full((), 0x7FFFFFFF, tl.int32)
    g_max = tl.full((), -1, tl.int32)
    for s in range(splits):
        cnt += tl.load(PHist + (row * splits + s) * 256 + b_offs)
        above0 += tl.load(PAbove + row * splits + s)
        below0 += tl.load(PBelow + row * splits + s)
        g_min = tl.minimum(g_min, tl.load(PMinB + row * splits + s))
        g_max = tl.maximum(g_max, tl.load(PMaxB + row * splits + s))

    rem = top_p - above0
    if (rem <= 0.0) or (g_max < g_min):
        tl.store(ModeIO + row, 2)
        return

    if g_min == g_max and g_min >= 0:
        in_cnt_tot = tl.sum(cnt, 0)
        in_mass = in_cnt_tot.to(tl.float32) * g_min.to(tl.float32, bitcast=True)
        if (lo_b > 0) and (above0 + in_mass < top_p):
            tl.store(ModeIO + row, 2)
            return
        tau_b = tl.maximum(g_min, mp_b)
        tl.store(ThreshBitsOut + row, tau_b)
        tl.store(ModeIO + row, 1)
        return

    b_lo_bits = lo_b + (b_offs << shift)
    b_hi_bits = tl.minimum(b_lo_bits + (1 << shift) - 1, hi_b)
    p_lo = b_lo_bits.to(tl.float32, bitcast=True) * 0.99999
    p_hi = b_hi_bits.to(tl.float32, bitcast=True) * 1.00001
    cnt_f = cnt.to(tl.float32)
    m_lo = cnt_f * p_lo
    m_hi = cnt_f * p_hi
    pref_lo = tl.cumsum(m_lo, 0)
    pref_hi = tl.cumsum(m_hi, 0)
    tot_lo = tl.sum(m_lo, 0)
    tot_hi = tl.sum(m_hi, 0)
    in_sum = tl.maximum(tot_mass - above0 - below0, 0.0)
    margin = tl.maximum(tot_mass * 1e-4, 1e-4)
    above_lo = tl.maximum(tot_lo - pref_lo + m_lo, in_sum - (pref_hi - m_hi) - margin)
    above_hi = tl.minimum(tot_hi - pref_hi + m_hi, in_sum - (pref_lo - m_lo) + margin)
    has_lo = tl.max(((above_lo >= rem) & (cnt > 0)).to(tl.int32), 0) > 0
    b_lower = tl.where(
        has_lo, tl.max(tl.where((above_lo >= rem) & (cnt > 0), b_offs, 0), 0), 0
    )
    has_hi = tl.max(((above_hi >= rem) & (cnt > 0)).to(tl.int32), 0) > 0
    if not has_hi:
        tl.store(ModeIO + row, 2)
        return
    b_upper = tl.max(tl.where((above_hi >= rem) & (cnt > 0), b_offs, 0), 0)
    b_lower = tl.minimum(b_lower, b_upper)

    lo2 = tl.maximum(lo_b + (b_lower << shift), g_min)
    hi2 = tl.minimum(lo_b + ((b_upper + 1) << shift) - 1, g_max)
    cand_n = tl.sum(tl.where((b_offs >= b_lower) & (b_offs <= b_upper), cnt, 0), 0)
    tl.store(LoBits + row, lo2)
    tl.store(HiBits + row, hi2)
    tl.store(RowCntOut + row, 0)
    if lo2 > hi2:
        tl.store(ModeIO + row, 2)
    elif lo2 == hi2:
        tau_b = tl.maximum(lo2, mp_b)
        tl.store(ThreshBitsOut + row, tau_b)
        tl.store(ModeIO + row, 1)
    elif mp_b > hi2:
        tl.store(ThreshBitsOut + row, mp_b)
        tl.store(ModeIO + row, 1)
    elif cand_n <= MAX_CAND:
        tl.store(ModeIO + row, 0)
    else:
        tl.store(ModeIO + row, 2)


@triton.jit(do_not_specialize=["vocab", "splits", "split_size_16", "rows_per_request"])
def _top_p_collect_split_kernel(
    SrcPtr,
    Temps,
    RowSafeGM,
    RowInvGS,
    LoBits,
    HiBits,
    ModeIn,
    ThreshBitsIn,
    PAbove,
    RowCnt,
    CandBuf,
    temp_scalar,
    src_row_stride,
    vocab,
    rows_per_request,
    splits,
    split_size_16,
    FROM_LOGITS: tl.constexpr,
    HAS_TEMP_TENSOR: tl.constexpr,
    SKIP_MODE1_SUM: tl.constexpr,
    MAX_CAND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    mode = tl.load(ModeIn + row)
    if mode == 2:
        return
    if SKIP_MODE1_SUM and mode == 1:
        return
    req = row // rows_per_request
    t = (
        tl.load(Temps + req).to(tl.float32)
        if (FROM_LOGITS and HAS_TEMP_TENSOR)
        else temp_scalar
    )
    safe_gm = tl.load(RowSafeGM + row) if FROM_LOGITS else 0.0
    inv_gs = tl.load(RowInvGS + row) if FROM_LOGITS else 0.0
    base = row * src_row_stride
    start = split * (split_size_16 << 4)
    end = tl.minimum(start + (split_size_16 << 4), vocab)
    offs = start + tl.arange(0, BLOCK)
    acc = 0.0
    if mode == 1:
        tb = tl.load(ThreshBitsIn + row)
        while start < end:
            mask = offs < end
            p = _probs_from_source(
                SrcPtr, base, offs, mask, t, safe_gm, inv_gs, FROM_LOGITS
            )
            bits = p.to(tl.int32, bitcast=True)
            acc += tl.sum(tl.where(mask & (p > 0.0) & (bits >= tb), p, 0.0), 0)
            start += BLOCK
            offs += BLOCK
        tl.store(PAbove + row * splits + split, acc)
    else:
        lo2 = tl.load(LoBits + row)
        hi2 = tl.load(HiBits + row)
        while start < end:
            mask = offs < end
            p = _probs_from_source(
                SrcPtr, base, offs, mask, t, safe_gm, inv_gs, FROM_LOGITS
            )
            bits = p.to(tl.int32, bitcast=True)
            acc += tl.sum(tl.where(mask & (bits > hi2), p, 0.0), 0)
            in_rng = mask & (bits >= lo2) & (bits <= hi2)
            n_hit = tl.sum(in_rng.to(tl.int32), 0)
            if n_hit > 0:
                base_idx = tl.atomic_add(RowCnt + row, n_hit)
                local_pos = tl.cumsum(in_rng.to(tl.int32), 0) - 1
                dst = base_idx + local_pos
                tl.store(
                    CandBuf + row * MAX_CAND + dst,
                    bits,
                    mask=in_rng & (dst < MAX_CAND),
                )
            start += BLOCK
            offs += BLOCK
        tl.store(PAbove + row * splits + split, acc)


@triton.jit(do_not_specialize=["splits", "rows_per_request"])
def _top_p_exact_cut_kernel(
    CandBuf,
    RowCnt,
    PAbove,
    LoBits,
    TopPs,
    MinPs,
    MaxPBitsIn,
    ModeIO,
    ThreshBitsIO,
    ThreshOut,
    KeptSumOut,
    top_p_scalar,
    min_p_scalar,
    rows_per_request,
    splits,
    HAS_TOP_P_TENSOR: tl.constexpr,
    HAS_MIN_P_TENSOR: tl.constexpr,
    FOR_SAMPLE: tl.constexpr,
    MAX_CAND: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    mode = tl.load(ModeIO + row)
    if mode == 2:
        return
    if FOR_SAMPLE and mode == 1:
        # ThreshBitsIO is already populated by bracket1 / bracket2; sampling does
        # not need KeptSum because Gumbel-max is scale-invariant.
        return
    above64 = tl.full((), 0.0, tl.float64)
    for s in range(splits):
        above64 += tl.load(PAbove + row * splits + s).to(tl.float64)
    if mode == 1:
        tb = tl.load(ThreshBitsIO + row)
        tl.store(ThreshOut + row, tb.to(tl.float32, bitcast=True))
        tl.store(KeptSumOut + row, above64.to(tl.float32))
        return
    req = row // rows_per_request
    top_p = (
        tl.load(TopPs + req).to(tl.float32)
        if HAS_TOP_P_TENSOR
        else tl.full((), top_p_scalar, tl.float32)
    )
    top_p64 = top_p.to(tl.float64)
    min_p = tl.load(MinPs + req).to(tl.float32) if HAS_MIN_P_TENSOR else min_p_scalar
    min_p = tl.minimum(tl.maximum(min_p, 0.0), 1.0)
    max_b = tl.load(MaxPBitsIn + row)
    max_p = max_b.to(tl.float32, bitcast=True)
    mp_b = tl.minimum((max_p * min_p).to(tl.int32, bitcast=True), max_b)
    min_thresh = mp_b.to(tl.float32, bitcast=True)
    lo2 = tl.load(LoBits + row)

    cnt = tl.load(RowCnt + row)
    if cnt <= 0 or cnt > MAX_CAND or above64 >= top_p64:
        tl.store(ModeIO + row, 2)
        return
    offs = tl.arange(0, MAX_CAND)
    c_mask = offs < cnt
    cb = tl.load(CandBuf + row * MAX_CAND + offs, mask=c_mask, other=-1)
    sb = tl.sort(cb, descending=True)
    sv = tl.where(c_mask & (sb >= 0), sb.to(tl.float32, bitcast=True), 0.0)
    sv64 = sv.to(tl.float64)
    cs64 = tl.cumsum(sv64, 0)
    tot_in64 = tl.sum(sv64, 0)
    if (lo2 > 0) and (above64 + tot_in64 < top_p64):
        tl.store(ModeIO + row, 2)
        return
    pre_keep = c_mask & (sb > 0) & ((above64 + cs64 - sv64) < top_p64)
    has_pre = tl.max(pre_keep.to(tl.int32), 0) > 0
    if not has_pre:
        tl.store(ModeIO + row, 2)
        return
    cutoff = tl.min(tl.where(pre_keep, sv, float("inf")), 0)
    thresh = tl.maximum(cutoff, min_thresh)
    if FOR_SAMPLE:
        tl.store(ThreshBitsIO + row, thresh.to(tl.int32, bitcast=True))
    else:
        kept64 = above64 + tl.sum(tl.where(c_mask & (sv >= thresh), sv64, 0.0), 0)
        tl.store(ThreshOut + row, thresh)
        tl.store(KeptSumOut + row, kept64.to(tl.float32))


@triton.jit(do_not_specialize=["vocab", "split_size_16"])
def _top_p_apply_renorm_split_kernel(
    SrcProbs,
    OutProbs,
    ModeIn,
    Thresh,
    KeptSum,
    src_row_stride,
    out_row_stride,
    vocab,
    split_size_16,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    if tl.load(ModeIn + row) == 2:
        return
    thresh = tl.load(Thresh + row)
    ks = tl.load(KeptSum + row)
    inv_ks = tl.where(ks > 0.0, 1.0 / ks, 0.0)
    src_base = row * src_row_stride
    out_base = row * out_row_stride
    start = split * (split_size_16 << 4)
    end = tl.minimum(start + (split_size_16 << 4), vocab)
    offs = start + tl.arange(0, BLOCK)
    while start < end:
        mask = offs < end
        raw = tl.load(SrcProbs + src_base + offs, mask=mask, other=0.0).to(tl.float32)
        p = tl.where(mask & (raw == raw) & (raw > 0.0) & (raw < float("inf")), raw, 0.0)
        tl.store(
            OutProbs + out_base + offs,
            tl.where((p > 0.0) & (p >= thresh), p * inv_ks, 0.0),
            mask=mask,
        )
        start += BLOCK
        offs += BLOCK


@triton.jit(do_not_specialize=["vocab", "splits", "split_size_16", "rows_per_request"])
def _top_p_gumbel_sample_split_kernel(
    SrcPtr,
    Temps,
    RowSafeGM,
    RowInvGS,
    ModeIn,
    ThreshBitsIn,
    SeedPtr,
    SplitBestOut,
    temp_scalar,
    src_row_stride,
    vocab,
    rows_per_request,
    splits,
    split_size_16,
    FROM_LOGITS: tl.constexpr,
    HAS_TEMP_TENSOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    if tl.load(ModeIn + row) == 2:
        return
    req = row // rows_per_request
    t = (
        tl.load(Temps + req).to(tl.float32)
        if (FROM_LOGITS and HAS_TEMP_TENSOR)
        else temp_scalar
    )
    safe_gm = tl.load(RowSafeGM + row) if FROM_LOGITS else 0.0
    inv_gs = tl.load(RowInvGS + row) if FROM_LOGITS else 0.0
    thresh = tl.load(ThreshBitsIn + row).to(tl.float32, bitcast=True)
    row_seed = _row_philox_seed(SeedPtr, row)

    src_base = row * src_row_stride
    start = split * (split_size_16 << 4)
    end = tl.minimum(start + (split_size_16 << 4), vocab)
    offs = start + tl.arange(0, BLOCK)
    best_key = tl.full((), 0, tl.int64)
    while start < end:
        mask = offs < end
        p = _probs_from_source(
            SrcPtr, src_base, offs, mask, t, safe_gm, inv_gs, FROM_LOGITS
        )
        keep = mask & (p > 0.0) & (p >= thresh)
        key = _gumbel_packed_key(row_seed, offs, p, keep)
        best_key = tl.maximum(best_key, tl.max(key, 0))
        start += BLOCK
        offs += BLOCK
    tl.store(SplitBestOut + row * splits + split, best_key)


@triton.jit(do_not_specialize=["splits"])
def _gumbel_reduce_splits_kernel(
    SplitBestIn,
    ModeIn,
    OutTokens,
    splits,
    SPLITS_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(ModeIn + row) == 2:
        return
    s_offs = tl.arange(0, SPLITS_PAD)
    s_mask = s_offs < splits
    keys = tl.load(SplitBestIn + row * splits + s_offs, mask=s_mask, other=0)
    best = tl.max(keys, 0)
    tok = _unpack_gumbel_token(best)
    tl.store(OutTokens + row, tok.to(OutTokens.dtype.element_ty))


@triton.jit(do_not_specialize=["vocab", "rows_per_request"])
def _top_p_fallback_from_probs_kernel(
    SrcProbs,
    OutProbs,
    TopPs,
    MinPs,
    MaxPBitsIn,
    ModeIn,
    top_p_scalar,
    min_p_scalar,
    src_row_stride,
    out_row_stride,
    vocab,
    rows_per_request,
    APPLY_TOP_P: tl.constexpr,
    HAS_TOP_P_TENSOR: tl.constexpr,
    HAS_MIN_P_TENSOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(ModeIn + row) != 2:
        return
    req = row // rows_per_request
    top_p = (
        tl.load(TopPs + req).to(tl.float32)
        if (APPLY_TOP_P and HAS_TOP_P_TENSOR)
        else tl.full((), top_p_scalar, tl.float32)
    )
    top_p64 = top_p.to(tl.float64)
    min_p = tl.load(MinPs + req).to(tl.float32) if HAS_MIN_P_TENSOR else min_p_scalar
    min_p = tl.minimum(tl.maximum(min_p, 0.0), 1.0)
    max_b = tl.load(MaxPBitsIn + row)
    max_p = max_b.to(tl.float32, bitcast=True)
    mp_b = tl.minimum((max_p * min_p).to(tl.int32, bitcast=True), max_b)
    min_thresh = mp_b.to(tl.float32, bitcast=True)
    src_base = row * src_row_stride
    out_base = row * out_row_stride

    # Invariant: sum(p >= lo_bits) >= top_p > sum(p >= hi_bits).
    # hi_bits starts at max_b + 1 (exclusive upper bound), so 11 iterations of
    # ceil(span / 8) cover 8^11 > 2^31 and converge to hi_bits == lo_bits + 1
    # (0-ULP exact) for every valid probability in [0, 1].
    # Use a runtime range(11) rather than tl.static_range(11) to avoid 11x LLVM
    # IR unrolling bloat during JIT compilation.
    lo_bits = tl.full((), 0, tl.int32)
    hi_bits = max_b + 1
    if APPLY_TOP_P and top_p < 1.0:
        if top_p <= 0.0:
            lo_bits = max_b
        else:
            for _ in range(11):
                if hi_bits > lo_bits + 1:
                    step = (hi_bits - lo_bits + 7) // 8
                    q1 = tl.minimum(lo_bits + step * 1, hi_bits)
                    q2 = tl.minimum(lo_bits + step * 2, hi_bits)
                    q3 = tl.minimum(lo_bits + step * 3, hi_bits)
                    q4 = tl.minimum(lo_bits + step * 4, hi_bits)
                    q5 = tl.minimum(lo_bits + step * 5, hi_bits)
                    q6 = tl.minimum(lo_bits + step * 6, hi_bits)
                    q7 = tl.minimum(lo_bits + step * 7, hi_bits)
                    s1 = tl.full((), 0.0, tl.float64)
                    s2 = tl.full((), 0.0, tl.float64)
                    s3 = tl.full((), 0.0, tl.float64)
                    s4 = tl.full((), 0.0, tl.float64)
                    s5 = tl.full((), 0.0, tl.float64)
                    s6 = tl.full((), 0.0, tl.float64)
                    s7 = tl.full((), 0.0, tl.float64)
                    for start in range(0, vocab, BLOCK):
                        offs = start + tl.arange(0, BLOCK)
                        mask = offs < vocab
                        raw = tl.load(
                            SrcProbs + src_base + offs, mask=mask, other=0.0
                        ).to(tl.float32)
                        p = tl.where(
                            mask & (raw == raw) & (raw > 0.0) & (raw < float("inf")),
                            raw,
                            0.0,
                        )
                        bits = p.to(tl.int32, bitcast=True)
                        p64 = p.to(tl.float64)
                        s1 += tl.sum(tl.where(bits >= q1, p64, 0.0), 0)
                        s2 += tl.sum(tl.where(bits >= q2, p64, 0.0), 0)
                        s3 += tl.sum(tl.where(bits >= q3, p64, 0.0), 0)
                        s4 += tl.sum(tl.where(bits >= q4, p64, 0.0), 0)
                        s5 += tl.sum(tl.where(bits >= q5, p64, 0.0), 0)
                        s6 += tl.sum(tl.where(bits >= q6, p64, 0.0), 0)
                        s7 += tl.sum(tl.where(bits >= q7, p64, 0.0), 0)
                    best = tl.full((), 0, tl.int32)
                    best = tl.where(s1 >= top_p64, 1, best)
                    best = tl.where(s2 >= top_p64, 2, best)
                    best = tl.where(s3 >= top_p64, 3, best)
                    best = tl.where(s4 >= top_p64, 4, best)
                    best = tl.where(s5 >= top_p64, 5, best)
                    best = tl.where(s6 >= top_p64, 6, best)
                    best = tl.where(s7 >= top_p64, 7, best)
                    new_lo = tl.minimum(lo_bits + best * step, hi_bits)
                    new_hi = tl.where(
                        best == 7, hi_bits, tl.minimum(new_lo + step, hi_bits)
                    )
                    lo_bits = new_lo
                    hi_bits = new_hi

    thresh = tl.maximum(lo_bits.to(tl.float32, bitcast=True), min_thresh)
    kept64 = tl.full((), 0.0, tl.float64)
    for start in range(0, vocab, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < vocab
        raw = tl.load(SrcProbs + src_base + offs, mask=mask, other=0.0).to(tl.float32)
        p = tl.where(mask & (raw == raw) & (raw > 0.0) & (raw < float("inf")), raw, 0.0)
        kept64 += tl.sum(tl.where((p > 0.0) & (p >= thresh), p.to(tl.float64), 0.0), 0)
    kept = kept64.to(tl.float32)
    inv_kept = tl.where(kept > 0.0, 1.0 / kept, 0.0)
    for start in range(0, vocab, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < vocab
        raw = tl.load(SrcProbs + src_base + offs, mask=mask, other=0.0).to(tl.float32)
        p = tl.where(mask & (raw == raw) & (raw > 0.0) & (raw < float("inf")), raw, 0.0)
        tl.store(
            OutProbs + out_base + offs,
            tl.where((p > 0.0) & (p >= thresh), p * inv_kept, 0.0),
            mask=mask,
        )


@triton.jit(do_not_specialize=["vocab", "rows_per_request"])
def _top_p_fallback_sample_kernel(
    SrcPtr,
    Temps,
    RowSafeGM,
    RowInvGS,
    TopPs,
    MinPs,
    MaxPBitsIn,
    ModeIn,
    SeedPtr,
    OutTokens,
    temp_scalar,
    top_p_scalar,
    min_p_scalar,
    src_row_stride,
    vocab,
    rows_per_request,
    FROM_LOGITS: tl.constexpr,
    HAS_TEMP_TENSOR: tl.constexpr,
    APPLY_TOP_P: tl.constexpr,
    HAS_TOP_P_TENSOR: tl.constexpr,
    HAS_MIN_P_TENSOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(ModeIn + row) != 2:
        return
    req = row // rows_per_request
    t = (
        tl.load(Temps + req).to(tl.float32)
        if (FROM_LOGITS and HAS_TEMP_TENSOR)
        else temp_scalar
    )
    safe_gm = tl.load(RowSafeGM + row) if FROM_LOGITS else 0.0
    inv_gs = tl.load(RowInvGS + row) if FROM_LOGITS else 0.0
    top_p = (
        tl.load(TopPs + req).to(tl.float32)
        if (APPLY_TOP_P and HAS_TOP_P_TENSOR)
        else tl.full((), top_p_scalar, tl.float32)
    )
    top_p64 = top_p.to(tl.float64)
    min_p = tl.load(MinPs + req).to(tl.float32) if HAS_MIN_P_TENSOR else min_p_scalar
    min_p = tl.minimum(tl.maximum(min_p, 0.0), 1.0)
    max_b = tl.load(MaxPBitsIn + row)
    max_p = max_b.to(tl.float32, bitcast=True)
    mp_b = tl.minimum((max_p * min_p).to(tl.int32, bitcast=True), max_b)
    min_thresh = mp_b.to(tl.float32, bitcast=True)
    src_base = row * src_row_stride

    lo_bits = tl.full((), 0, tl.int32)
    hi_bits = max_b + 1
    if APPLY_TOP_P and top_p < 1.0:
        if top_p <= 0.0:
            lo_bits = max_b
        else:
            for _ in range(11):
                if hi_bits > lo_bits + 1:
                    step = (hi_bits - lo_bits + 7) // 8
                    q1 = tl.minimum(lo_bits + step * 1, hi_bits)
                    q2 = tl.minimum(lo_bits + step * 2, hi_bits)
                    q3 = tl.minimum(lo_bits + step * 3, hi_bits)
                    q4 = tl.minimum(lo_bits + step * 4, hi_bits)
                    q5 = tl.minimum(lo_bits + step * 5, hi_bits)
                    q6 = tl.minimum(lo_bits + step * 6, hi_bits)
                    q7 = tl.minimum(lo_bits + step * 7, hi_bits)
                    s1 = tl.full((), 0.0, tl.float64)
                    s2 = tl.full((), 0.0, tl.float64)
                    s3 = tl.full((), 0.0, tl.float64)
                    s4 = tl.full((), 0.0, tl.float64)
                    s5 = tl.full((), 0.0, tl.float64)
                    s6 = tl.full((), 0.0, tl.float64)
                    s7 = tl.full((), 0.0, tl.float64)
                    for start in range(0, vocab, BLOCK):
                        offs = start + tl.arange(0, BLOCK)
                        mask = offs < vocab
                        p = _probs_from_source(
                            SrcPtr,
                            src_base,
                            offs,
                            mask,
                            t,
                            safe_gm,
                            inv_gs,
                            FROM_LOGITS,
                        )
                        bits = p.to(tl.int32, bitcast=True)
                        p64 = p.to(tl.float64)
                        s1 += tl.sum(tl.where(bits >= q1, p64, 0.0), 0)
                        s2 += tl.sum(tl.where(bits >= q2, p64, 0.0), 0)
                        s3 += tl.sum(tl.where(bits >= q3, p64, 0.0), 0)
                        s4 += tl.sum(tl.where(bits >= q4, p64, 0.0), 0)
                        s5 += tl.sum(tl.where(bits >= q5, p64, 0.0), 0)
                        s6 += tl.sum(tl.where(bits >= q6, p64, 0.0), 0)
                        s7 += tl.sum(tl.where(bits >= q7, p64, 0.0), 0)
                    best = tl.full((), 0, tl.int32)
                    best = tl.where(s1 >= top_p64, 1, best)
                    best = tl.where(s2 >= top_p64, 2, best)
                    best = tl.where(s3 >= top_p64, 3, best)
                    best = tl.where(s4 >= top_p64, 4, best)
                    best = tl.where(s5 >= top_p64, 5, best)
                    best = tl.where(s6 >= top_p64, 6, best)
                    best = tl.where(s7 >= top_p64, 7, best)
                    new_lo = tl.minimum(lo_bits + best * step, hi_bits)
                    new_hi = tl.where(
                        best == 7, hi_bits, tl.minimum(new_lo + step, hi_bits)
                    )
                    lo_bits = new_lo
                    hi_bits = new_hi

    thresh = tl.maximum(lo_bits.to(tl.float32, bitcast=True), min_thresh)
    row_seed = _row_philox_seed(SeedPtr, row)
    best_key = tl.full((), 0, tl.int64)
    for start in range(0, vocab, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < vocab
        p = _probs_from_source(
            SrcPtr, src_base, offs, mask, t, safe_gm, inv_gs, FROM_LOGITS
        )
        keep = mask & (p > 0.0) & (p >= thresh)
        key = _gumbel_packed_key(row_seed, offs, p, keep)
        best_key = tl.maximum(best_key, tl.max(key, 0))
    tok = _unpack_gumbel_token(best_key)
    tl.store(OutTokens + row, tok.to(OutTokens.dtype.element_ty))


# ---------------------------------------------------------------------------
# Packed scratch allocator (2 allocations total, 64-byte aligned views)
# ---------------------------------------------------------------------------


def _alloc_split_scratch(
    num_rows: int,
    splits: int,
    *,
    need_top_p: bool,
    device: torch.device,
    for_sample: bool = False,
):
    rs = _align(num_rows * splits)
    r = _align(num_rows)
    split_best = (
        torch.empty((num_rows, splits), dtype=torch.int64, device=device)
        if for_sample
        else None
    )
    if need_top_p:
        # float32: pmax, psum, pabove, pbelow, tot_mass, thresh, ksum, row_safe_gm, row_inv_gs
        f32_total = 4 * rs + 5 * r
        f32 = torch.empty((f32_total,), dtype=torch.float32, device=device)
        off = 0
        pmax = f32[off : off + num_rows * splits].view(num_rows, splits)
        off += rs
        psum = f32[off : off + num_rows * splits].view(num_rows, splits)
        off += rs
        pabove = f32[off : off + num_rows * splits].view(num_rows, splits)
        off += rs
        pbelow = f32[off : off + num_rows * splits].view(num_rows, splits)
        off += rs
        tot_mass = f32[off : off + num_rows]
        off += r
        thresh = f32[off : off + num_rows]
        off += r
        ksum = f32[off : off + num_rows]
        off += r
        row_safe_gm = f32[off : off + num_rows]
        off += r
        row_inv_gs = f32[off : off + num_rows]

        # int32: phist, pminb, pmaxb, cbuf, maxpb, lo_b, hi_b, shift, mode, tb_out, rcnt
        rsh = _align(num_rows * splits * 256)
        rc = _align(num_rows * _MAX_CAND)
        i32_total = rsh + 2 * rs + rc + 7 * r
        i32 = torch.empty((i32_total,), dtype=torch.int32, device=device)
        off = 0
        phist = i32[off : off + num_rows * splits * 256].view(num_rows, splits, 256)
        off += rsh
        pminb = i32[off : off + num_rows * splits].view(num_rows, splits)
        off += rs
        pmaxb = i32[off : off + num_rows * splits].view(num_rows, splits)
        off += rs
        cbuf = i32[off : off + num_rows * _MAX_CAND].view(num_rows, _MAX_CAND)
        off += rc
        maxpb = i32[off : off + num_rows]
        off += r
        lo_b = i32[off : off + num_rows]
        off += r
        hi_b = i32[off : off + num_rows]
        off += r
        shift = i32[off : off + num_rows]
        off += r
        mode = i32[off : off + num_rows]
        off += r
        tb_out = i32[off : off + num_rows]
        off += r
        rcnt = i32[off : off + num_rows]
        return (
            pmax,
            psum,
            pabove,
            pbelow,
            tot_mass,
            thresh,
            ksum,
            phist,
            pminb,
            pmaxb,
            cbuf,
            maxpb,
            lo_b,
            hi_b,
            shift,
            mode,
            tb_out,
            rcnt,
            row_safe_gm,
            row_inv_gs,
            split_best,
        )

    # min_p-only / no-top_p path: skips fine histogram, bracket2, and fallback.
    f32_total = 3 * rs + 5 * r
    f32 = torch.empty((f32_total,), dtype=torch.float32, device=device)
    off = 0
    pmax = f32[off : off + num_rows * splits].view(num_rows, splits)
    off += rs
    psum = f32[off : off + num_rows * splits].view(num_rows, splits)
    off += rs
    pabove = f32[off : off + num_rows * splits].view(num_rows, splits)
    off += rs
    tot_mass = f32[off : off + num_rows]
    off += r
    thresh = f32[off : off + num_rows]
    off += r
    ksum = f32[off : off + num_rows]
    off += r
    row_safe_gm = f32[off : off + num_rows]
    off += r
    row_inv_gs = f32[off : off + num_rows]

    i32_total = 3 * r
    i32 = torch.empty((i32_total,), dtype=torch.int32, device=device)
    off = 0
    maxpb = i32[off : off + num_rows]
    off += r
    mode = i32[off : off + num_rows]
    off += r
    tb_out = i32[off : off + num_rows]
    return (
        pmax,
        psum,
        pabove,
        None,
        tot_mass,
        thresh,
        ksum,
        maxpb,
        None,
        None,
        maxpb,
        maxpb,
        maxpb,
        maxpb,
        maxpb,
        mode,
        tb_out,
        maxpb,
        row_safe_gm,
        row_inv_gs,
        split_best,
    )


def _run_shared_stages(
    *,
    src_probs: torch.Tensor,
    out_probs: torch.Tensor,
    top_ps_t: torch.Tensor,
    top_p_s: float,
    has_top_p_t: bool,
    min_ps_t: torch.Tensor,
    min_p_s: float,
    has_min_p_t: bool,
    apply_top_p: bool,
    apply_min_p: bool,
    reduce_probs_stats: bool,
    rows_per_request: int,
    splits: int,
    split_size_16: int,
    scratch,
) -> None:
    num_rows, vocab = src_probs.shape
    (
        pmax,
        psum,
        pabove,
        pbelow,
        tot_mass,
        thresh,
        ksum,
        phist,
        pminb,
        pmaxb,
        cbuf,
        maxpb,
        lo_b,
        hi_b,
        shift,
        mode,
        tb_out,
        rcnt,
        row_safe_gm,
        row_inv_gs,
        _,
    ) = scratch
    src_stride = src_probs.stride(0)
    out_stride = out_probs.stride(0)

    _top_p_bracket1_kernel[(num_rows,)](
        phist,
        pmax,
        psum,
        top_ps_t,
        min_ps_t,
        maxpb,
        tot_mass,
        row_safe_gm,
        row_inv_gs,
        lo_b,
        hi_b,
        shift,
        mode,
        tb_out,
        top_p_s,
        min_p_s,
        rows_per_request,
        splits,
        STATS_MODE=1 if reduce_probs_stats else 0,
        APPLY_TOP_P=apply_top_p,
        HAS_TOP_P_TENSOR=has_top_p_t,
        HAS_MIN_P_TENSOR=has_min_p_t,
        SPLITS_PAD=_SPLITS_PAD,
        num_warps=4,
    )
    if apply_top_p:
        _top_p_fine_chist_split_kernel[(num_rows, splits)](
            src_probs,
            tot_mass,
            row_safe_gm,
            row_inv_gs,
            lo_b,
            hi_b,
            shift,
            mode,
            phist,
            pabove,
            pbelow,
            pminb,
            pmaxb,
            1.0,
            src_stride,
            vocab,
            rows_per_request,
            splits,
            split_size_16,
            FROM_LOGITS=False,
            HAS_TEMP_TENSOR=False,
            BLOCK=_SPLIT_BLOCK,
            num_warps=8,
        )
        _top_p_bracket2_kernel[(num_rows,)](
            phist,
            pabove,
            pbelow,
            pminb,
            pmaxb,
            top_ps_t,
            min_ps_t,
            maxpb,
            tot_mass,
            lo_b,
            hi_b,
            shift,
            mode,
            tb_out,
            rcnt,
            top_p_s,
            min_p_s,
            rows_per_request,
            splits,
            HAS_TOP_P_TENSOR=has_top_p_t,
            HAS_MIN_P_TENSOR=has_min_p_t,
            MAX_CAND=_MAX_CAND,
            num_warps=4,
        )
    _top_p_collect_split_kernel[(num_rows, splits)](
        src_probs,
        tot_mass,
        row_safe_gm,
        row_inv_gs,
        lo_b,
        hi_b,
        mode,
        tb_out,
        pabove,
        rcnt,
        cbuf,
        1.0,
        src_stride,
        vocab,
        rows_per_request,
        splits,
        split_size_16,
        FROM_LOGITS=False,
        HAS_TEMP_TENSOR=False,
        SKIP_MODE1_SUM=False,
        MAX_CAND=_MAX_CAND,
        BLOCK=_SPLIT_BLOCK,
        num_warps=8,
    )
    _top_p_exact_cut_kernel[(num_rows,)](
        cbuf,
        rcnt,
        pabove,
        lo_b,
        top_ps_t,
        min_ps_t,
        maxpb,
        mode,
        tb_out,
        thresh,
        ksum,
        top_p_s,
        min_p_s,
        rows_per_request,
        splits,
        HAS_TOP_P_TENSOR=has_top_p_t,
        HAS_MIN_P_TENSOR=has_min_p_t,
        FOR_SAMPLE=False,
        MAX_CAND=_MAX_CAND,
        num_warps=4,
    )
    _top_p_apply_renorm_split_kernel[(num_rows, splits)](
        src_probs,
        out_probs,
        mode,
        thresh,
        ksum,
        src_stride,
        out_stride,
        vocab,
        split_size_16,
        BLOCK=_SPLIT_BLOCK,
        num_warps=8,
    )
    if apply_top_p:
        _top_p_fallback_from_probs_kernel[(num_rows,)](
            src_probs,
            out_probs,
            top_ps_t,
            min_ps_t,
            maxpb,
            mode,
            top_p_s,
            min_p_s,
            src_stride,
            out_stride,
            vocab,
            rows_per_request,
            APPLY_TOP_P=apply_top_p,
            HAS_TOP_P_TENSOR=has_top_p_t,
            HAS_MIN_P_TENSOR=has_min_p_t,
            BLOCK=4096,
            num_warps=8,
        )


def _run_shared_sample_stages(
    *,
    src: torch.Tensor,
    out_tokens: torch.Tensor,
    temps_t: torch.Tensor,
    temp_s: float,
    has_temp_t: bool,
    top_ps_t: torch.Tensor,
    top_p_s: float,
    has_top_p_t: bool,
    min_ps_t: torch.Tensor,
    min_p_s: float,
    has_min_p_t: bool,
    seed_buf: torch.Tensor,
    from_logits: bool,
    apply_top_p: bool,
    apply_min_p: bool,
    stats_mode: int,
    rows_per_request: int,
    splits: int,
    split_size_16: int,
    scratch,
) -> None:
    num_rows, vocab = src.shape
    (
        pmax,
        psum,
        pabove,
        pbelow,
        tot_mass,
        thresh,
        ksum,
        phist,
        pminb,
        pmaxb,
        cbuf,
        maxpb,
        lo_b,
        hi_b,
        shift,
        mode,
        tb_out,
        rcnt,
        row_safe_gm,
        row_inv_gs,
        split_best,
    ) = scratch
    src_stride = src.stride(0)

    _top_p_bracket1_kernel[(num_rows,)](
        phist,
        pmax,
        psum,
        top_ps_t,
        min_ps_t,
        maxpb,
        tot_mass,
        row_safe_gm,
        row_inv_gs,
        lo_b,
        hi_b,
        shift,
        mode,
        tb_out,
        top_p_s,
        min_p_s,
        rows_per_request,
        splits,
        STATS_MODE=stats_mode,
        APPLY_TOP_P=apply_top_p,
        HAS_TOP_P_TENSOR=has_top_p_t,
        HAS_MIN_P_TENSOR=has_min_p_t,
        SPLITS_PAD=_SPLITS_PAD,
        num_warps=4,
    )
    if apply_top_p:
        _top_p_fine_chist_split_kernel[(num_rows, splits)](
            src,
            temps_t,
            row_safe_gm,
            row_inv_gs,
            lo_b,
            hi_b,
            shift,
            mode,
            phist,
            pabove,
            pbelow,
            pminb,
            pmaxb,
            temp_s,
            src_stride,
            vocab,
            rows_per_request,
            splits,
            split_size_16,
            FROM_LOGITS=from_logits,
            HAS_TEMP_TENSOR=has_temp_t,
            BLOCK=_SPLIT_BLOCK,
            num_warps=8,
        )
        _top_p_bracket2_kernel[(num_rows,)](
            phist,
            pabove,
            pbelow,
            pminb,
            pmaxb,
            top_ps_t,
            min_ps_t,
            maxpb,
            tot_mass,
            lo_b,
            hi_b,
            shift,
            mode,
            tb_out,
            rcnt,
            top_p_s,
            min_p_s,
            rows_per_request,
            splits,
            HAS_TOP_P_TENSOR=has_top_p_t,
            HAS_MIN_P_TENSOR=has_min_p_t,
            MAX_CAND=_MAX_CAND,
            num_warps=4,
        )
        _top_p_collect_split_kernel[(num_rows, splits)](
            src,
            temps_t,
            row_safe_gm,
            row_inv_gs,
            lo_b,
            hi_b,
            mode,
            tb_out,
            pabove,
            rcnt,
            cbuf,
            temp_s,
            src_stride,
            vocab,
            rows_per_request,
            splits,
            split_size_16,
            FROM_LOGITS=from_logits,
            HAS_TEMP_TENSOR=has_temp_t,
            SKIP_MODE1_SUM=True,
            MAX_CAND=_MAX_CAND,
            BLOCK=_SPLIT_BLOCK,
            num_warps=8,
        )
        _top_p_exact_cut_kernel[(num_rows,)](
            cbuf,
            rcnt,
            pabove,
            lo_b,
            top_ps_t,
            min_ps_t,
            maxpb,
            mode,
            tb_out,
            thresh,
            ksum,
            top_p_s,
            min_p_s,
            rows_per_request,
            splits,
            HAS_TOP_P_TENSOR=has_top_p_t,
            HAS_MIN_P_TENSOR=has_min_p_t,
            FOR_SAMPLE=True,
            MAX_CAND=_MAX_CAND,
            num_warps=4,
        )
    _top_p_gumbel_sample_split_kernel[(num_rows, splits)](
        src,
        temps_t,
        row_safe_gm,
        row_inv_gs,
        mode,
        tb_out,
        seed_buf,
        split_best,
        temp_s,
        src_stride,
        vocab,
        rows_per_request,
        splits,
        split_size_16,
        FROM_LOGITS=from_logits,
        HAS_TEMP_TENSOR=has_temp_t,
        BLOCK=_SPLIT_BLOCK,
        num_warps=8,
    )
    _gumbel_reduce_splits_kernel[(num_rows,)](
        split_best,
        mode,
        out_tokens,
        splits,
        SPLITS_PAD=_SPLITS_PAD,
        num_warps=2,
    )
    if apply_top_p:
        _top_p_fallback_sample_kernel[(num_rows,)](
            src,
            temps_t,
            row_safe_gm,
            row_inv_gs,
            top_ps_t,
            min_ps_t,
            maxpb,
            mode,
            seed_buf,
            out_tokens,
            temp_s,
            top_p_s,
            min_p_s,
            src_stride,
            vocab,
            rows_per_request,
            FROM_LOGITS=from_logits,
            HAS_TEMP_TENSOR=has_temp_t,
            APPLY_TOP_P=apply_top_p,
            HAS_TOP_P_TENSOR=has_top_p_t,
            HAS_MIN_P_TENSOR=has_min_p_t,
            BLOCK=4096,
            num_warps=8,
        )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def top_p_min_p_renorm_probs(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float, None] = None,
    min_p: Union[torch.Tensor, float, None] = None,
    *,
    out: Optional[torch.Tensor] = None,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Apply exact top-p and/or min-p thresholding and renormalize each row.

    Args:
        probs: 2D CUDA probability tensor of shape ``(num_rows, vocab_size)``
            with dtype ``float32``, ``bfloat16``, or ``float16`` and
            ``stride(-1) == 1``.
        top_p: Optional scalar float or per-request 1D/2D CUDA tensor in
            ``[0, 1]``. ``None`` disables top-p filtering.
        min_p: Optional scalar float or per-request 1D/2D CUDA tensor in
            ``[0, 1]``. ``None`` disables min-p filtering.
        out: Optional pre-allocated float32 output tensor of shape
            ``(num_rows, vocab_size)`` (may alias ``probs`` when float32).
        rows_per_request: Consecutive rows sharing one request parameter entry.

    Returns:
        Float32 tensor of shape ``(num_rows, vocab_size)`` with renormalized
        probabilities.
    """
    _validate_2d_input(probs, "probs")
    num_rows, vocab = probs.shape
    num_reqs = _validate_rows_per_request(num_rows, rows_per_request)
    out_probs = _prepare_out(probs, out)
    if num_rows == 0 or vocab == 0:
        return out_probs

    apply_top_p = top_p is not None
    apply_min_p = min_p is not None
    if not apply_top_p and not apply_min_p:
        if out_probs is not probs:
            out_probs.copy_(probs)
        return out_probs

    top_ps_t, top_p_s, has_top_p_t = _prepare_param(
        top_p,
        name="top_p",
        num_reqs=num_reqs,
        device=probs.device,
        default_scalar=1.0,
        dummy_tensor=out_probs,
    )
    min_ps_t, min_p_s, has_min_p_t = _prepare_param(
        min_p,
        name="min_p",
        num_reqs=num_reqs,
        device=probs.device,
        default_scalar=0.0,
        dummy_tensor=out_probs,
    )

    if vocab <= _SMALL_VOCAB_LIMIT:
        block = triton.next_power_of_2(max(vocab, 16))
        _small_vocab_renorm_kernel[(num_rows,)](
            probs,
            out_probs,
            top_ps_t,
            min_ps_t,
            out_probs,
            1.0,
            top_p_s,
            min_p_s,
            probs.stride(0),
            out_probs.stride(0),
            vocab,
            rows_per_request,
            FROM_LOGITS=False,
            HAS_TEMP_TENSOR=False,
            APPLY_TOP_P=apply_top_p,
            HAS_TOP_P_TENSOR=has_top_p_t,
            APPLY_MIN_P=apply_min_p,
            HAS_MIN_P_TENSOR=has_min_p_t,
            BLOCK=block,
            num_warps=4 if block <= 512 else 8,
        )
        return out_probs

    splits = _choose_splits(num_rows, vocab)
    split_size_16 = triton.cdiv(triton.cdiv(vocab, splits), 16)
    scratch = _alloc_split_scratch(
        num_rows, splits, need_top_p=apply_top_p, device=probs.device
    )
    pmax, psum, _, _, _, _, _, phist = scratch[:8]
    _probs_coarse_hist_split_kernel[(num_rows, splits)](
        probs,
        pmax,
        psum,
        phist,
        probs.stride(0),
        vocab,
        splits,
        split_size_16,
        COMPUTE_HIST=apply_top_p,
        BLOCK=_SPLIT_BLOCK,
        num_warps=8,
    )
    _run_shared_stages(
        src_probs=probs,
        out_probs=out_probs,
        top_ps_t=top_ps_t,
        top_p_s=top_p_s,
        has_top_p_t=has_top_p_t,
        min_ps_t=min_ps_t,
        min_p_s=min_p_s,
        has_min_p_t=has_min_p_t,
        apply_top_p=apply_top_p,
        apply_min_p=apply_min_p,
        reduce_probs_stats=True,
        rows_per_request=rows_per_request,
        splits=splits,
        split_size_16=split_size_16,
        scratch=scratch,
    )
    return out_probs


def softmax_top_p_min_p_renorm(
    logits: torch.Tensor,
    temperatures: Union[torch.Tensor, float, None] = None,
    top_p: Union[torch.Tensor, float, None] = None,
    min_p: Union[torch.Tensor, float, None] = None,
    *,
    out: Optional[torch.Tensor] = None,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Fused temperature softmax + exact top-p / min-p renormalization.

    Computes ``renorm(softmax(logits / temperatures), top_p, min_p)`` in fp32
    using a split-vocab 2-stage zero-atomic histogram pipeline that saturates
    GPU SMs at small and medium batch sizes while staying bitwise deterministic.

    Args:
        logits: 2D CUDA tensor of shape ``(num_rows, vocab_size)`` with dtype
            ``float32``, ``bfloat16``, or ``float16`` and ``stride(-1) == 1``.
        temperatures: Optional scalar float or per-request 1D/2D CUDA tensor
            (defaults to ``1.0``).
        top_p: Optional scalar float or per-request 1D/2D CUDA tensor in
            ``[0, 1]``. ``None`` disables top-p filtering.
        min_p: Optional scalar float or per-request 1D/2D CUDA tensor in
            ``[0, 1]``. ``None`` disables min-p filtering.
        out: Optional pre-allocated float32 output tensor of shape
            ``(num_rows, vocab_size)`` (may alias ``logits`` when float32).
        rows_per_request: Consecutive rows sharing one request parameter entry.

    Returns:
        Float32 tensor of shape ``(num_rows, vocab_size)`` with renormalized
        probabilities.
    """
    _validate_2d_input(logits, "logits")
    num_rows, vocab = logits.shape
    num_reqs = _validate_rows_per_request(num_rows, rows_per_request)
    out_probs = _prepare_out(logits, out)
    if num_rows == 0 or vocab == 0:
        return out_probs

    apply_top_p = top_p is not None
    apply_min_p = min_p is not None
    temps_t, temp_s, has_temp_t = _prepare_param(
        temperatures,
        name="temperatures",
        num_reqs=num_reqs,
        device=logits.device,
        default_scalar=1.0,
        dummy_tensor=out_probs,
    )
    top_ps_t, top_p_s, has_top_p_t = _prepare_param(
        top_p,
        name="top_p",
        num_reqs=num_reqs,
        device=logits.device,
        default_scalar=1.0,
        dummy_tensor=out_probs,
    )
    min_ps_t, min_p_s, has_min_p_t = _prepare_param(
        min_p,
        name="min_p",
        num_reqs=num_reqs,
        device=logits.device,
        default_scalar=0.0,
        dummy_tensor=out_probs,
    )

    if vocab <= _SMALL_VOCAB_LIMIT:
        block = triton.next_power_of_2(max(vocab, 16))
        _small_vocab_renorm_kernel[(num_rows,)](
            logits,
            temps_t,
            top_ps_t,
            min_ps_t,
            out_probs,
            temp_s,
            top_p_s,
            min_p_s,
            logits.stride(0),
            out_probs.stride(0),
            vocab,
            rows_per_request,
            FROM_LOGITS=True,
            HAS_TEMP_TENSOR=has_temp_t,
            APPLY_TOP_P=apply_top_p,
            HAS_TOP_P_TENSOR=has_top_p_t,
            APPLY_MIN_P=apply_min_p,
            HAS_MIN_P_TENSOR=has_min_p_t,
            BLOCK=block,
            num_warps=4 if block <= 512 else 8,
        )
        return out_probs

    splits = _choose_splits(num_rows, vocab)
    split_size_16 = triton.cdiv(triton.cdiv(vocab, splits), 16)
    scratch = _alloc_split_scratch(
        num_rows, splits, need_top_p=apply_top_p, device=logits.device
    )
    pmax, psum, _, _, tot_mass, _, _, phist = scratch[:8]
    maxpb = scratch[11]
    row_safe_gm = scratch[18]
    row_inv_gs = scratch[19]

    _softmax_stats_split_kernel[(num_rows, splits)](
        logits,
        temps_t,
        pmax,
        psum,
        temp_s,
        logits.stride(0),
        vocab,
        rows_per_request,
        splits,
        split_size_16,
        HAS_TEMP_TENSOR=has_temp_t,
        BLOCK=_SPLIT_BLOCK,
        num_warps=8,
    )
    _softmax_write_chist_split_kernel[(num_rows, splits)](
        logits,
        temps_t,
        pmax,
        psum,
        out_probs,
        phist,
        maxpb,
        tot_mass,
        row_safe_gm,
        row_inv_gs,
        temp_s,
        logits.stride(0),
        out_probs.stride(0),
        vocab,
        rows_per_request,
        splits,
        split_size_16,
        HAS_TEMP_TENSOR=has_temp_t,
        COMPUTE_HIST=apply_top_p,
        WRITE_PROBS=True,
        SPLITS_PAD=_SPLITS_PAD,
        BLOCK=_SPLIT_BLOCK,
        num_warps=8,
    )
    if not apply_top_p and not apply_min_p:
        return out_probs

    _run_shared_stages(
        src_probs=out_probs,
        out_probs=out_probs,
        top_ps_t=top_ps_t,
        top_p_s=top_p_s,
        has_top_p_t=has_top_p_t,
        min_ps_t=min_ps_t,
        min_p_s=min_p_s,
        has_min_p_t=has_min_p_t,
        apply_top_p=apply_top_p,
        apply_min_p=apply_min_p,
        reduce_probs_stats=False,
        rows_per_request=rows_per_request,
        splits=splits,
        split_size_16=split_size_16,
        scratch=scratch,
    )
    return out_probs


def top_p_min_p_sample_from_probs(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float, None] = None,
    min_p: Union[torch.Tensor, float, None] = None,
    *,
    out: Optional[torch.Tensor] = None,
    rows_per_request: int = 1,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Fused exact top-p / min-p filtering and Gumbel-max categorical sampling from probs.

    Performs in-register Philox Gumbel-max sampling per vocab split followed by a
    1-CTA fixed-order reduction, eliminating ``[B, V]`` renormalized-probability
    and random-tensor allocations.

    Args:
        probs: 2D CUDA probability tensor of shape ``(num_rows, vocab_size)``
            with dtype ``float32``, ``bfloat16``, or ``float16`` and
            ``stride(-1) == 1``.
        top_p: Optional scalar float or per-request 1D/2D CUDA tensor in ``[0, 1]``.
        min_p: Optional scalar float or per-request 1D/2D CUDA tensor in ``[0, 1]``.
        out: Optional pre-allocated ``int32`` or ``int64`` output tensor of shape
            ``(num_rows,)``.
        rows_per_request: Consecutive rows sharing one request parameter entry.
        generator: Optional CUDA ``torch.Generator`` (defaults to PyTorch's
            current CUDA generator, which is TP-rank synchronized and CUDA Graph
            capture/replay safe).

    Returns:
        1D CUDA tensor of shape ``(num_rows,)`` with sampled token IDs
        (default ``torch.int32``).
    """
    _validate_2d_input(probs, "probs")
    num_rows, vocab = probs.shape
    num_reqs = _validate_rows_per_request(num_rows, rows_per_request)
    out_tokens = _prepare_sample_out(probs, out)
    if num_rows == 0:
        return out_tokens
    if vocab == 0:
        out_tokens.zero_()
        return out_tokens

    apply_top_p = top_p is not None
    apply_min_p = min_p is not None
    seed_buf = _draw_seed_buf(probs.device, generator=generator)

    if vocab <= _SMALL_VOCAB_LIMIT:
        dummy_f32 = (
            probs
            if probs.dtype == torch.float32
            else torch.empty((1,), dtype=torch.float32, device=probs.device)
        )
        top_ps_t, top_p_s, has_top_p_t = _prepare_param(
            top_p,
            name="top_p",
            num_reqs=num_reqs,
            device=probs.device,
            default_scalar=1.0,
            dummy_tensor=dummy_f32,
        )
        min_ps_t, min_p_s, has_min_p_t = _prepare_param(
            min_p,
            name="min_p",
            num_reqs=num_reqs,
            device=probs.device,
            default_scalar=0.0,
            dummy_tensor=dummy_f32,
        )
        block = triton.next_power_of_2(max(vocab, 16))
        _small_vocab_sample_kernel[(num_rows,)](
            probs,
            dummy_f32,
            top_ps_t,
            min_ps_t,
            seed_buf,
            out_tokens,
            1.0,
            top_p_s,
            min_p_s,
            probs.stride(0),
            vocab,
            rows_per_request,
            FROM_LOGITS=False,
            HAS_TEMP_TENSOR=False,
            APPLY_TOP_P=apply_top_p,
            HAS_TOP_P_TENSOR=has_top_p_t,
            APPLY_MIN_P=apply_min_p,
            HAS_MIN_P_TENSOR=has_min_p_t,
            BLOCK=block,
            num_warps=4 if block <= 512 else 8,
        )
        return out_tokens

    splits = _choose_splits(num_rows, vocab)
    split_size_16 = triton.cdiv(triton.cdiv(vocab, splits), 16)
    scratch = _alloc_split_scratch(
        num_rows, splits, need_top_p=apply_top_p, device=probs.device, for_sample=True
    )
    pmax, psum, _, _, tot_mass, _, _, phist = scratch[:8]
    top_ps_t, top_p_s, has_top_p_t = _prepare_param(
        top_p,
        name="top_p",
        num_reqs=num_reqs,
        device=probs.device,
        default_scalar=1.0,
        dummy_tensor=tot_mass,
    )
    min_ps_t, min_p_s, has_min_p_t = _prepare_param(
        min_p,
        name="min_p",
        num_reqs=num_reqs,
        device=probs.device,
        default_scalar=0.0,
        dummy_tensor=tot_mass,
    )
    _probs_coarse_hist_split_kernel[(num_rows, splits)](
        probs,
        pmax,
        psum,
        phist,
        probs.stride(0),
        vocab,
        splits,
        split_size_16,
        COMPUTE_HIST=apply_top_p,
        BLOCK=_SPLIT_BLOCK,
        num_warps=8,
    )
    _run_shared_sample_stages(
        src=probs,
        out_tokens=out_tokens,
        temps_t=tot_mass,
        temp_s=1.0,
        has_temp_t=False,
        top_ps_t=top_ps_t,
        top_p_s=top_p_s,
        has_top_p_t=has_top_p_t,
        min_ps_t=min_ps_t,
        min_p_s=min_p_s,
        has_min_p_t=has_min_p_t,
        seed_buf=seed_buf,
        from_logits=False,
        apply_top_p=apply_top_p,
        apply_min_p=apply_min_p,
        stats_mode=1,
        rows_per_request=rows_per_request,
        splits=splits,
        split_size_16=split_size_16,
        scratch=scratch,
    )
    return out_tokens


def softmax_top_p_min_p_sample(
    logits: torch.Tensor,
    temperatures: Union[torch.Tensor, float, None] = None,
    top_p: Union[torch.Tensor, float, None] = None,
    min_p: Union[torch.Tensor, float, None] = None,
    *,
    out: Optional[torch.Tensor] = None,
    rows_per_request: int = 1,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Fused temperature softmax + exact top-p/min-p filtering + Gumbel-max sampling.

    Reads ``logits`` directly across every split-vocab stage without allocating or
    writing any ``[B, V]`` probability or random tensor, and returns sampled token
    IDs ``(num_rows,)``.

    Args:
        logits: 2D CUDA tensor of shape ``(num_rows, vocab_size)`` with dtype
            ``float32``, ``bfloat16``, or ``float16`` and ``stride(-1) == 1``.
        temperatures: Optional scalar float or per-request 1D/2D CUDA tensor
            (defaults to ``1.0``).
        top_p: Optional scalar float or per-request 1D/2D CUDA tensor in ``[0, 1]``.
        min_p: Optional scalar float or per-request 1D/2D CUDA tensor in ``[0, 1]``.
        out: Optional pre-allocated ``int32`` or ``int64`` output tensor of shape
            ``(num_rows,)``.
        rows_per_request: Consecutive rows sharing one request parameter entry.
        generator: Optional CUDA ``torch.Generator`` (defaults to PyTorch's
            current CUDA generator, which is TP-rank synchronized and CUDA Graph
            capture/replay safe).

    Returns:
        1D CUDA tensor of shape ``(num_rows,)`` with sampled token IDs
        (default ``torch.int32``).
    """
    _validate_2d_input(logits, "logits")
    num_rows, vocab = logits.shape
    num_reqs = _validate_rows_per_request(num_rows, rows_per_request)
    out_tokens = _prepare_sample_out(logits, out)
    if num_rows == 0:
        return out_tokens
    if vocab == 0:
        out_tokens.zero_()
        return out_tokens

    apply_top_p = top_p is not None
    apply_min_p = min_p is not None
    seed_buf = _draw_seed_buf(logits.device, generator=generator)

    if vocab <= _SMALL_VOCAB_LIMIT:
        dummy_f32 = (
            logits
            if logits.dtype == torch.float32
            else torch.empty((1,), dtype=torch.float32, device=logits.device)
        )
        temps_t, temp_s, has_temp_t = _prepare_param(
            temperatures,
            name="temperatures",
            num_reqs=num_reqs,
            device=logits.device,
            default_scalar=1.0,
            dummy_tensor=dummy_f32,
        )
        top_ps_t, top_p_s, has_top_p_t = _prepare_param(
            top_p,
            name="top_p",
            num_reqs=num_reqs,
            device=logits.device,
            default_scalar=1.0,
            dummy_tensor=dummy_f32,
        )
        min_ps_t, min_p_s, has_min_p_t = _prepare_param(
            min_p,
            name="min_p",
            num_reqs=num_reqs,
            device=logits.device,
            default_scalar=0.0,
            dummy_tensor=dummy_f32,
        )
        block = triton.next_power_of_2(max(vocab, 16))
        _small_vocab_sample_kernel[(num_rows,)](
            logits,
            temps_t,
            top_ps_t,
            min_ps_t,
            seed_buf,
            out_tokens,
            temp_s,
            top_p_s,
            min_p_s,
            logits.stride(0),
            vocab,
            rows_per_request,
            FROM_LOGITS=True,
            HAS_TEMP_TENSOR=has_temp_t,
            APPLY_TOP_P=apply_top_p,
            HAS_TOP_P_TENSOR=has_top_p_t,
            APPLY_MIN_P=apply_min_p,
            HAS_MIN_P_TENSOR=has_min_p_t,
            BLOCK=block,
            num_warps=4 if block <= 512 else 8,
        )
        return out_tokens

    splits = _choose_splits(num_rows, vocab)
    split_size_16 = triton.cdiv(triton.cdiv(vocab, splits), 16)
    scratch = _alloc_split_scratch(
        num_rows, splits, need_top_p=apply_top_p, device=logits.device, for_sample=True
    )
    pmax, psum, _, _, tot_mass, _, _, phist = scratch[:8]
    maxpb = scratch[11]
    row_safe_gm = scratch[18]
    row_inv_gs = scratch[19]

    temps_t, temp_s, has_temp_t = _prepare_param(
        temperatures,
        name="temperatures",
        num_reqs=num_reqs,
        device=logits.device,
        default_scalar=1.0,
        dummy_tensor=tot_mass,
    )
    top_ps_t, top_p_s, has_top_p_t = _prepare_param(
        top_p,
        name="top_p",
        num_reqs=num_reqs,
        device=logits.device,
        default_scalar=1.0,
        dummy_tensor=tot_mass,
    )
    min_ps_t, min_p_s, has_min_p_t = _prepare_param(
        min_p,
        name="min_p",
        num_reqs=num_reqs,
        device=logits.device,
        default_scalar=0.0,
        dummy_tensor=tot_mass,
    )

    _softmax_stats_split_kernel[(num_rows, splits)](
        logits,
        temps_t,
        pmax,
        psum,
        temp_s,
        logits.stride(0),
        vocab,
        rows_per_request,
        splits,
        split_size_16,
        HAS_TEMP_TENSOR=has_temp_t,
        BLOCK=_SPLIT_BLOCK,
        num_warps=8,
    )
    if apply_top_p:
        _softmax_write_chist_split_kernel[(num_rows, splits)](
            logits,
            temps_t,
            pmax,
            psum,
            tot_mass,
            phist,
            maxpb,
            tot_mass,
            row_safe_gm,
            row_inv_gs,
            temp_s,
            logits.stride(0),
            0,
            vocab,
            rows_per_request,
            splits,
            split_size_16,
            HAS_TEMP_TENSOR=has_temp_t,
            COMPUTE_HIST=True,
            WRITE_PROBS=False,
            SPLITS_PAD=_SPLITS_PAD,
            BLOCK=_SPLIT_BLOCK,
            num_warps=8,
        )
        stats_mode = 0
    else:
        # min_p-only or pure softmax sampling skips Stage 1b entirely: bracket1
        # reduces (pmax, psum) into (row_safe_gm, row_inv_gs, thresh) directly.
        stats_mode = 2

    _run_shared_sample_stages(
        src=logits,
        out_tokens=out_tokens,
        temps_t=temps_t,
        temp_s=temp_s,
        has_temp_t=has_temp_t,
        top_ps_t=top_ps_t,
        top_p_s=top_p_s,
        has_top_p_t=has_top_p_t,
        min_ps_t=min_ps_t,
        min_p_s=min_p_s,
        has_min_p_t=has_min_p_t,
        seed_buf=seed_buf,
        from_logits=True,
        apply_top_p=apply_top_p,
        apply_min_p=apply_min_p,
        stats_mode=stats_mode,
        rows_per_request=rows_per_request,
        splits=splits,
        split_size_16=split_size_16,
        scratch=scratch,
    )
    return out_tokens


def warmup_split_vocab_top_p(
    device: Union[torch.device, str, int],
    vocab_size: int,
    dtypes: Tuple[torch.dtype, ...] = (torch.float32, torch.bfloat16),
) -> None:
    """Pre-compile all split-vocab Triton kernels on tiny synthetic inputs.

    Idempotent per ``(device_index, vocab_size % 16 == 0, dtype)``. Exercises
    normal rows and an adversarial Mode-2 cluster row across renorm and fused
    Gumbel-max sample entry points so serving and CUDA Graph capture incur zero
    cold Triton JIT compilations.
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    dev = torch.device("cuda", dev_idx)
    if vocab_size <= _SMALL_VOCAB_LIMIT:
        return

    stride_mod16 = vocab_size % 16 == 0
    dummy_vocab = 4096 if stride_mod16 else 4097
    pending_dtypes = [
        dt for dt in dtypes if (dev_idx, stride_mod16, dt) not in _WARMED_WARMUP_KEYS
    ]
    if not pending_dtypes:
        return

    temps = torch.ones((2, 1), dtype=torch.float32, device=dev)
    top_ps = torch.tensor([0.95, 0.5], dtype=torch.float32, device=dev)
    min_ps = torch.tensor([0.05, 0.05], dtype=torch.float32, device=dev)
    out_probs = torch.empty((2, dummy_vocab), dtype=torch.float32, device=dev)
    out_tokens = torch.empty((2,), dtype=torch.int32, device=dev)

    # Row 0: peaked normal distribution.
    # Row 1: dense near-tie cluster (> _MAX_CAND entries in one fine bin) to
    # exercise the Mode-2 fallback kernels at warmup time.
    base_logits = torch.full((2, dummy_vocab), -20.0, dtype=torch.float32, device=dev)
    base_logits[0, :32] = torch.linspace(8.0, 0.5, 32, device=dev)
    base_logits[1, 0] = 0.05
    base_logits[1, 1:701] = 0.0
    base_logits[1, 701:1401] = -1e-4
    base_logits[1, 1401:2101] = -2e-4

    base_probs = torch.softmax(base_logits, dim=-1)
    # Force Row 1 into Mode-2 fallback on probs path via max_b >= 0x40000000 as well.
    base_probs[1, 0] = 3.0

    for dt in pending_dtypes:
        logits = base_logits.to(dt)
        probs = base_probs.to(dt)
        # Renorm kernels (logits & probs, top_p / min_p / both)
        softmax_top_p_min_p_renorm(logits, temps, top_ps, None, out=out_probs)
        softmax_top_p_min_p_renorm(logits, temps, top_ps, min_ps, out=out_probs)
        softmax_top_p_min_p_renorm(logits, temps, None, min_ps, out=out_probs)
        top_p_min_p_renorm_probs(probs, top_ps, None, out=out_probs)
        top_p_min_p_renorm_probs(probs, top_ps, min_ps, out=out_probs)
        top_p_min_p_renorm_probs(probs, None, min_ps, out=out_probs)
        # Fused Gumbel-max sample kernels (logits & probs, top_p / min_p / both)
        softmax_top_p_min_p_sample(logits, temps, top_ps, None, out=out_tokens)
        softmax_top_p_min_p_sample(logits, temps, top_ps, min_ps, out=out_tokens)
        softmax_top_p_min_p_sample(logits, temps, None, min_ps, out=out_tokens)
        top_p_min_p_sample_from_probs(probs, top_ps, None, out=out_tokens)
        top_p_min_p_sample_from_probs(probs, top_ps, min_ps, out=out_tokens)
        top_p_min_p_sample_from_probs(probs, None, min_ps, out=out_tokens)
        _WARMED_WARMUP_KEYS.add((dev_idx, stride_mod16, dt))


__all__ = [
    "softmax_top_p_min_p_renorm",
    "softmax_top_p_min_p_sample",
    "top_p_min_p_renorm_probs",
    "top_p_min_p_sample_from_probs",
    "warmup_split_vocab_top_p",
]
