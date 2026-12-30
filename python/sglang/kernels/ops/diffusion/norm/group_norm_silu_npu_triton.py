# SPDX-License-Identifier: Apache-2.0
"""Two-stage parallel-split 2D-tiled NCHW GroupNorm(+SiLU) Triton kernel for Ascend NPU.

Uses a 2D ``(channels_per_group, BLOCK_P)`` tile with ``axis=1`` vector
reductions (avoiding 1D scalar-reduction bandwidth drops on Ascend) and splits
the spatial plane across ``S`` parallel programs per ``(batch, group)``:

- Pass 1 (``grid=(S, B * G)``): accumulates partial ``(sum_x, sum_x2)`` across
  ``S`` contiguous spatial chunks per group into a tiny ``[B * G, S]`` fp32
  buffer.
- Pass 2 (``grid=(S, B * G)``): combines the ``S`` partials in-register (no
  third finalize kernel launch) and writes normalized (+ optional SiLU) outputs,
  supporting race-free ``inplace=True`` because Pass 1 finishes before Pass 2
  begins and Pass 2 chunks are disjoint.

Uses ``int64`` pointer offsets, per-generation UB budgets (halved for fp32),
and batch-chunking when ``S * B * G > 65535``. Callers must keep this kernel
behind a quality gate because fp32 fused reduction and sigmoid arithmetic are
not bitwise-identical to eager aten ops.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

try:
    import torch_npu
except ImportError:
    torch_npu = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Plain NPU tensor formats safe for raw Triton pointer access (ND / NCHW / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_NPU_IS_950_CACHE: dict[int, bool] = {}
_MAX_NPU_GRID = 65535
_MAX_CG_PAD = 64


def _is_plain_npu_format(x: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return int(torch_npu.get_npu_format(x)) in _PLAIN_NPU_FORMATS


def kl_npu_is_ascend_950(device: torch.device) -> bool:
    """Return True when ``device`` is an Ascend 950 (A5) series NPU."""
    idx = device.index if device.index is not None else 0
    cached = _NPU_IS_950_CACHE.get(idx)
    if cached is not None:
        return cached
    is_950 = "950" in torch.npu.get_device_name(idx)
    _NPU_IS_950_CACHE[idx] = is_950
    return is_950


def _pick_block_p(cg_pad: int, device: torch.device, dtype: torch.dtype) -> int:
    # Ascend 950 (A5) provides 248 KB UB (32K elems BF16/FP16); Ascend 910B (A2)
    # provides 192 KB UB (8K elems BF16/FP16). Halve budget for FP32.
    ub = 32768 if kl_npu_is_ascend_950(device) else 8192
    if dtype == torch.float32:
        ub //= 2
    bp = max(64, min(2048, ub // cg_pad))
    return 1 << (bp.bit_length() - 1)


def _default_num_splits(device: torch.device, hw: int, bp: int) -> int:
    # Ascend 950PR peaks at S=8 (256 programs across 56 vector cores);
    # Ascend 910B4 needs S=16 (512 programs) to beat CANN aclnnGroupNorm.
    target = 8 if kl_npu_is_ascend_950(device) else 16
    max_useful = max(1, triton.cdiv(hw, bp))
    s = min(target, max_useful)
    # Power-of-two S so tl.arange(0, S) is valid in Pass 2.
    return 1 << (s.bit_length() - 1)


@triton.jit
def _npu_gn_2stage_pass1_kernel(
    x_ptr,
    p_sum_ptr,
    p_sq_ptr,
    hw,
    chunk_p,
    b_offset,
    C: tl.constexpr,
    G: tl.constexpr,
    CG: tl.constexpr,
    CG_PAD: tl.constexpr,
    S: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    CG_MASK: tl.constexpr = CG != CG_PAD
    z64 = tl.full((), 0, tl.int64)
    pid_s = tl.program_id(0)
    pid_bg = tl.program_id(1)
    b = b_offset + pid_bg // G
    g = pid_bg % G
    c_base = g * CG
    c_offs = tl.arange(0, CG_PAD)
    hw64 = z64 + hw
    base = (z64 + b) * C * hw64 + (z64 + c_base) * hw64

    p_start = pid_s * chunk_p
    p_end = tl.minimum(p_start + chunk_p, hw)

    sum_x = tl.zeros((CG_PAD,), dtype=tl.float32)
    sum_x2 = tl.zeros((CG_PAD,), dtype=tl.float32)
    for p0 in range(p_start, p_end, BLOCK_P):
        p = p0 + tl.arange(0, BLOCK_P)
        if CG_MASK:
            m = (c_offs[:, None] < CG) & (p[None, :] < p_end)
        else:
            m = p[None, :] < p_end
        offs = base + (z64 + c_offs[:, None]) * hw64 + p[None, :]
        xv = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        sum_x += tl.sum(xv, axis=1)
        sum_x2 += tl.sum(xv * xv, axis=1)

    out_idx = (z64 + pid_bg) * S + pid_s
    tl.store(p_sum_ptr + out_idx, tl.sum(sum_x, axis=0))
    tl.store(p_sq_ptr + out_idx, tl.sum(sum_x2, axis=0))


@triton.jit
def _npu_gn_2stage_pass2_kernel(
    x_ptr,
    p_sum_ptr,
    p_sq_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    hw,
    chunk_p,
    b_offset,
    EPS: tl.constexpr,
    C: tl.constexpr,
    G: tl.constexpr,
    CG: tl.constexpr,
    CG_PAD: tl.constexpr,
    S: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
):
    CG_MASK: tl.constexpr = CG != CG_PAD
    z64 = tl.full((), 0, tl.int64)
    pid_s = tl.program_id(0)
    pid_bg = tl.program_id(1)
    b = b_offset + pid_bg // G
    g = pid_bg % G
    c_base = g * CG
    c_offs = tl.arange(0, CG_PAD)
    hw64 = z64 + hw
    base = (z64 + b) * C * hw64 + (z64 + c_base) * hw64

    s_offs = (z64 + pid_bg) * S + tl.arange(0, S)
    tot_sum = tl.sum(tl.load(p_sum_ptr + s_offs), axis=0)
    tot_sq = tl.sum(tl.load(p_sq_ptr + s_offs), axis=0)

    n_el = (CG * hw).to(tl.float32)
    mean = tot_sum / n_el
    var = tl.maximum(tot_sq / n_el - mean * mean, 0.0)
    inv_std = tl.rsqrt(var + EPS)

    if HAS_WEIGHT:
        if CG_MASK:
            w = tl.load(w_ptr + c_base + c_offs, mask=c_offs < CG, other=0.0).to(
                tl.float32
            )
        else:
            w = tl.load(w_ptr + c_base + c_offs).to(tl.float32)
        scale = inv_std * w
    else:
        scale = tl.full((CG_PAD,), inv_std, dtype=tl.float32)

    if HAS_BIAS:
        if CG_MASK:
            bv = tl.load(b_ptr + c_base + c_offs, mask=c_offs < CG, other=0.0).to(
                tl.float32
            )
        else:
            bv = tl.load(b_ptr + c_base + c_offs).to(tl.float32)
        shift = bv - mean * scale
    else:
        shift = -mean * scale

    p_start = pid_s * chunk_p
    p_end = tl.minimum(p_start + chunk_p, hw)
    for p0 in range(p_start, p_end, BLOCK_P):
        p = p0 + tl.arange(0, BLOCK_P)
        if CG_MASK:
            m = (c_offs[:, None] < CG) & (p[None, :] < p_end)
        else:
            m = p[None, :] < p_end
        offs = base + (z64 + c_offs[:, None]) * hw64 + p[None, :]
        xv = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        yv = xv * scale[:, None] + shift[:, None]
        if APPLY_SILU:
            yv = yv * tl.sigmoid(yv)
        tl.store(out_ptr + offs, yv.to(out_ptr.dtype.element_ty), mask=m)


def can_use_group_norm_silu_npu(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    *,
    min_hw: int | None = None,
) -> bool:
    """Fast runtime eligibility predicate for 2-stage NCHW GroupNorm(+SiLU) on NPU."""
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("npu")
        or x.ndim != 4
        or x.numel() <= 0
        or x.dtype not in _SUPPORTED_DTYPES
        or x.device.type != "npu"
        or num_groups <= 0
        or x.shape[1] % num_groups != 0
        or not _is_plain_npu_format(x)
    ):
        return False
    cg = x.shape[1] // num_groups
    if cg <= 0 or triton.next_power_of_2(cg) > _MAX_CG_PAD:
        return False
    hw = x.shape[2] * x.shape[3]
    if min_hw is None:
        # Gate below the crossover where CANN aclnnGroupNorm+SiLU is faster
        # than launching two Triton passes: 256^2 on Ascend 950PR, 512^2 on 910B.
        min_hw = 65536 if kl_npu_is_ascend_950(x.device) else 262144
    if hw < min_hw:
        return False
    if weight is not None and (weight.device != x.device or weight.dtype != x.dtype):
        return False
    if bias is not None and (bias.device != x.device or bias.dtype != x.dtype):
        return False
    return True


def group_norm_silu_npu(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float = 1e-6,
    *,
    apply_silu: bool = True,
    inplace: bool = False,
    num_splits: int | None = None,
) -> torch.Tensor:
    """Fused 2-stage NCHW ``GroupNorm(+SiLU)`` on Ascend NPU."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got {x.ndim}D")
    b, c, h, w = x.shape
    if c <= 0 or x.numel() <= 0:
        raise ValueError(f"Expected non-empty tensor with C > 0, got shape {x.shape}")
    if num_groups <= 0 or c % num_groups != 0:
        raise ValueError(
            f"Expected num_groups > 0 dividing C={c}, got num_groups={num_groups}"
        )
    cg = c // num_groups
    cg_pad = triton.next_power_of_2(cg)
    if cg_pad > _MAX_CG_PAD:
        raise ValueError(
            f"channels_per_group={cg} exceeds maximum supported {_MAX_CG_PAD}"
        )
    if weight is not None:
        if weight.device != x.device:
            raise ValueError(f"Expected weight on {x.device}, got {weight.device}")
        if weight.numel() != c:
            raise ValueError(f"Expected weight with {c} elements, got {weight.numel()}")
    if bias is not None:
        if bias.device != x.device:
            raise ValueError(f"Expected bias on {x.device}, got {bias.device}")
        if bias.numel() != c:
            raise ValueError(f"Expected bias with {c} elements, got {bias.numel()}")

    hw = h * w
    bp = _pick_block_p(cg_pad, x.device, x.dtype)
    if num_splits is None:
        s = _default_num_splits(x.device, hw, bp)
    else:
        if num_splits <= 0 or (num_splits & (num_splits - 1)) != 0:
            raise ValueError(f"Expected power-of-two num_splits > 0, got {num_splits}")
        s = num_splits

    x_c = x if x.is_contiguous() else x.contiguous()
    out = x_c if (inplace and x_c.data_ptr() == x.data_ptr()) else torch.empty_like(x_c)
    w_1d = weight.reshape(-1).contiguous() if weight is not None else x_c
    b_1d = bias.reshape(-1).contiguous() if bias is not None else x_c

    chunk_p = triton.cdiv(hw, s)
    chunk_p = triton.cdiv(chunk_p, bp) * bp

    # Keep total programs S * chunk_b * G <= 65535 by chunking along batch if needed.
    max_bg = max(num_groups, _MAX_NPU_GRID // max(1, s))
    max_b_chunk = max(1, max_bg // num_groups)
    p_sum = torch.empty(
        (min(b, max_b_chunk) * num_groups, s), dtype=torch.float32, device=x.device
    )
    p_sq = torch.empty_like(p_sum)

    for b0 in range(0, b, max_b_chunk):
        b_cnt = min(b - b0, max_b_chunk)
        bg_cnt = b_cnt * num_groups
        _npu_gn_2stage_pass1_kernel[(s, bg_cnt)](
            x_c,
            p_sum,
            p_sq,
            hw,
            chunk_p,
            b0,
            C=c,
            G=num_groups,
            CG=cg,
            CG_PAD=cg_pad,
            S=s,
            BLOCK_P=bp,
        )
        _npu_gn_2stage_pass2_kernel[(s, bg_cnt)](
            x_c,
            p_sum,
            p_sq,
            w_1d,
            b_1d,
            out,
            hw,
            chunk_p,
            b0,
            EPS=float(eps),
            C=c,
            G=num_groups,
            CG=cg,
            CG_PAD=cg_pad,
            S=s,
            BLOCK_P=bp,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            APPLY_SILU=apply_silu,
        )

    return out


__all__ = [
    "can_use_group_norm_silu_npu",
    "group_norm_silu_npu",
    "kl_npu_is_ascend_950",
]
