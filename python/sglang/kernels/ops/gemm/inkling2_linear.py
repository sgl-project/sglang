import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.gemm.sm12x_bf16_gemv import b12x_bf16_gemv
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.utils import is_hip

_is_hip = is_hip()
# gfx950's 160 KB LDS fits every stage count the router reaches, so when every
# visible GPU is gfx950 the launch keeps its stages without reading device metadata.
_all_gfx95 = _is_hip and all(
    "gfx95" in torch.cuda.get_device_properties(i).gcnArchName
    for i in range(torch.cuda.device_count())
)


@triton.jit
def _linear_k_groups(
    X,
    W,
    B,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SX: tl.constexpr,
    SW: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    total = tl.full((BM, BN), 0, tl.float32)
    for group in range(tl.cdiv(K, 1024)):
        partial = tl.full((BM, BN), 0, tl.float32)
        for tile in range(1024 // BK):
            k = group * 1024 + tile * BK + ks
            x = tl.load(
                X + rows[:, None] * SX + k[None, :],
                (rows[:, None] < M) & (k[None, :] < K),
                other=0,
            )
            w = tl.load(
                W + cols[None, :] * SW + k[:, None],
                (cols[None, :] < N) & (k[:, None] < K),
                other=0,
            )
            partial = tl.dot(x, w, partial)
        if group == 0:
            total = partial
        else:
            total = total + partial
    if HAS_BIAS:
        total = total + tl.load(B + cols, cols < N, other=0)[None, :]
    tl.store(
        Y + rows[:, None] * N + cols[None, :],
        total,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _linear_k_group_partials(
    X,
    W,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SX: tl.constexpr,
    SW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr = 16,
    X2=None,
    W2=None,
    USE_PDL: tl.constexpr = False,
):
    """With X2 and W2, groups past the first cdiv(K, 1024) compute X2 @ W2.T
    into the next (groups, M, N) block of P."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    group = tl.program_id(2)
    if X2 is not None:
        GROUPS: tl.constexpr = (K + 1023) // 1024
        if group >= GROUPS:
            X = X2
            W = W2
            P += GROUPS * M * N
            group -= GROUPS
    ks = tl.arange(0, BLOCK_K)
    partial = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for tile in range(1024 // BLOCK_K):
        k = group * 1024 + tile * BLOCK_K + ks
        x = tl.load(
            X + rows[:, None] * SX + k[None, :],
            (rows[:, None] < M) & (k[None, :] < K),
            other=0,
        )
        w = tl.load(
            W + cols[None, :] * SW + k[:, None],
            (cols[None, :] < N) & (k[:, None] < K),
            other=0,
        )
        partial = tl.dot(x, w, partial)
    tl.store(
        P + (group * M + rows[:, None]) * N + cols[None, :],
        partial,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _linear_k_group_sum(
    P,
    B,
    Y,
    M,
    N: tl.constexpr,
    GROUPS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
    mask = offsets < M * N
    total = tl.load(P + offsets, mask, other=0)
    for group in tl.static_range(1, GROUPS):
        total = total + tl.load(P + group * M * N + offsets, mask, other=0)
    if HAS_BIAS:
        total = total + tl.load(B + offsets % N, mask, other=0)
    tl.store(Y + offsets, total, mask)


def _k_group_blocks(m, n):
    return (
        (16, 16)
        if n < 32 or m <= 16
        else (16, 32)
        if m <= 32
        else (32, 32)
        if m <= 64
        else (64, 32)
        if m <= 128
        else (64, 64)
        if m <= 256 or n < 256
        else (64, 128)
    )


@functools.cache
def lds_layout(device: int) -> tuple[int, bool]:
    """(LDS bytes, whether Triton's stream pipeliner stages global loads through
    registers rather than async copies straight into LDS)."""
    props = triton.runtime.driver.active.utils.get_device_properties(device)
    return props["max_shared_mem"], props["arch"].startswith("gfx94")


def fit_num_stages(num_stages: int, stage_bytes: int, device: torch.device) -> int:
    """num_stages, lowered on ROCm until the pipelined operand tiles (stage_bytes per
    stage) fit in device's LDS. gfx942 keeps num_stages - 1 copies in its 64 KB (at
    least one: a single stage still holds a tile); gfx950 keeps num_stages copies in
    its 160 KB. The stage count does not change the accumulation order, so results
    stay bitwise identical. Raises if even one stage does not fit."""
    if not _is_hip:
        return num_stages
    limit, via_registers = lds_layout(device.index)

    def lds_bytes(stages):
        return max(1, stages - via_registers) * stage_bytes

    while num_stages > 1 and lds_bytes(num_stages) > limit:
        num_stages -= 1
    if lds_bytes(num_stages) > limit:
        raise ValueError(
            f"A {stage_bytes}-byte operand stage does not fit the {limit}-byte LDS "
            f"of {device}; use a smaller tile"
        )
    return num_stages


@functools.cache
def _k_group_partials_stages(
    block_m, block_n, block_k, element_size, device, num_stages=3
):
    return fit_num_stages(
        min(num_stages, 2) if block_n == 128 else num_stages,
        (block_m + block_n) * block_k * element_size,
        device,
    )


def _launch_k_group_partials(
    x, weight, partials, grid_groups, x2=None, weight2=None, block_k=256, num_stages=3
):
    m, n, k = x.shape[0], weight.shape[0], weight.shape[1]
    block_m, block_n = _k_group_blocks(m, n)
    wide = block_n == 128
    _linear_k_group_partials[
        (triton.cdiv(m, block_m), triton.cdiv(n, block_n), grid_groups)
    ](
        x,
        weight,
        partials,
        m,
        n,
        k,
        x.stride(0),
        weight.stride(0),
        block_n,
        block_k,
        block_m,
        x2,
        weight2,
        num_warps=8 if wide else 4,
        num_stages=(
            _k_group_partials_stages(
                block_m, block_n, block_k, x.element_size(), x.device, num_stages
            )
            if _is_hip and not _all_gfx95
            else min(num_stages, 2)
            if wide
            else num_stages
        ),
        enable_fp_fusion=False,
        **({"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}),
    )
    return partials


def _is_sm100() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


def _sm100_backend():
    from sglang.kernels.ops.gemm import inkling2_linear_sm100

    return inkling2_linear_sm100


def can_use_sm100_direct_k_groups(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not x.is_cuda or not _is_sm100():
        return False
    return _sm100_backend().can_use_sm100_direct_k_groups(x, weight)


def linear_k_groups_sm100(flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _sm100_backend().linear_k_groups_sm100(flat, weight)


def linear_k_group_partials(flat, weight, block_k=256, num_stages=3):
    """Per-1024-wide-K-group partial products of _linear_k_groups, shape (groups, m, n)."""
    if block_k == 256 and num_stages == 3 and flat.is_cuda and _is_sm100():
        backend = _sm100_backend()
        if backend.can_use_sm100_k_group_partials(flat, weight):
            return backend.linear_k_group_partials_sm100(flat, weight)
    groups = triton.cdiv(weight.shape[1], 1024)
    partials = torch.empty(
        (groups, flat.shape[0], weight.shape[0]),
        device=flat.device,
        dtype=torch.float32,
    )
    return _launch_k_group_partials(
        flat, weight, partials, groups, block_k=block_k, num_stages=num_stages
    )


def linear_k_group_partials_pair(x, weight, x2, weight2):
    """linear_k_group_partials of (x, weight) and (x2, weight2) in one launch,
    shape (2, groups, m, n); bitwise equal to the two separate calls."""
    assert x2.shape == x.shape and x2.stride() == x.stride()
    assert weight2.shape == weight.shape and weight2.stride() == weight.stride()
    groups = triton.cdiv(weight.shape[1], 1024)
    partials = torch.empty(
        (2, groups, x.shape[0], weight.shape[0]), device=x.device, dtype=torch.float32
    )
    return _launch_k_group_partials(x, weight, partials, 2 * groups, x2, weight2)


def _linear_k_groups_split(flat, weight, bias, out):
    m, n = flat.shape[0], weight.shape[0]
    partials = linear_k_group_partials(flat, weight)
    groups = partials.shape[0]
    _linear_k_group_sum[(triton.cdiv(m * n, 256),)](
        partials,
        bias,
        out,
        m,
        n,
        groups,
        bias is not None,
        enable_fp_fusion=False,
        **({"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}),
    )


def _k_group_tiles(x: torch.Tensor, weight: torch.Tensor) -> int:
    rows = x.numel() // x.shape[-1] if x.shape[-1] else 0
    return triton.cdiv(rows, 16) * triton.cdiv(weight.shape[0], 32)


def uses_k_groups(
    x: torch.Tensor, weight: torch.Tensor, *, partials: bool = False
) -> bool:
    # gfx950's 160 KB LDS fits the split-K partials path only up to 128 rows; with
    # partials (the caller sums them) ROCm also takes the 1-, 2- and 4-output weights.
    # The row limit ties a row's sum to its batch: off under deterministic inference.
    return (
        x.is_cuda
        and torch.cuda.get_device_capability(x.device)[0] in (9, 10)
        and (
            not _is_hip
            or (
                x.numel() <= 128 * x.shape[-1]
                and _k_group_tiles(x, weight) < 256
                and not is_batch_invariant_mode_enabled()
            )
        )
        and x.dtype == weight.dtype == torch.bfloat16
        and x.stride(-1) == weight.stride(-1) == 1
        and weight.shape[1] >= 2560
        and (weight.shape[0] not in (1, 2, 4) or (partials and _is_hip))
    )


def _uses_sm120_gemv(x, weight, bias, out_dtype) -> bool:
    # cuBLAS on SM120 leaves its GEMV for a 16x16 WMMA tile kernel at 2+ rows
    # (2304->32 BF16: 15 us on RTX PRO 6000); b12x's SIMT GEMV stays under 5.5 us
    # up to 16 rows. At 17-32 rows it takes 0.54-0.66x cuBLAS's time on 2304->32
    # but 0.89-1.60x on 2304->128 (RTX PRO 6000, RTX 5090).
    max_rows = 32 if weight.shape[0] <= 32 else 16
    return (
        bias is None
        and x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and out_dtype in (torch.bfloat16, torch.float32)
        and weight.shape[0] <= 1024 <= weight.shape[1] == x.shape[-1]
        and 0 < x.numel() // x.shape[-1] <= max_rows
        and current_arch().is_sm(12)
        and not is_batch_invariant_mode_enabled()
    )


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    out_dtype = out_dtype or x.dtype
    if _uses_sm120_gemv(x, weight, bias, out_dtype):
        flat = x.reshape(-1, x.shape[-1])
        out = torch.empty(
            (flat.shape[0], weight.shape[0]), device=x.device, dtype=out_dtype
        )
        b12x_bf16_gemv(x=flat, weight=weight, out=out)
        return out.view(*x.shape[:-1], weight.shape[0])
    if uses_k_groups(x, weight):
        flat = x.reshape(-1, x.shape[-1])
        if bias is None and out_dtype == torch.float32 and flat.is_cuda and _is_sm100():
            backend = _sm100_backend()
            if backend.can_use_sm100_direct_k_groups(
                flat, weight, min_tokens=backend._SM100_LINEAR_DIRECT_MIN_TOKENS
            ):
                out = backend.linear_k_groups_sm100(flat, weight)
                return out.view(*x.shape[:-1], weight.shape[0])
        out = torch.empty(
            (flat.shape[0], weight.shape[0]), device=x.device, dtype=out_dtype
        )
        tiles = triton.cdiv(flat.shape[0], 16) * triton.cdiv(weight.shape[0], 32)
        if flat.shape[0] and tiles < 256:
            _linear_k_groups_split(flat, weight, bias, out)
        elif flat.shape[0]:
            block_n, block_k = (16, 128) if weight.shape[0] <= 16 else (128, 64)
            _linear_k_groups[
                (triton.cdiv(flat.shape[0], 64), triton.cdiv(weight.shape[0], block_n))
            ](
                flat,
                weight,
                bias,
                out,
                flat.shape[0],
                weight.shape[0],
                weight.shape[1],
                flat.stride(0),
                weight.stride(0),
                bias is not None,
                64,
                block_n,
                block_k,
                num_warps=4,
                num_stages=4,
                enable_fp_fusion=False,
            )
        return out.view(*x.shape[:-1], weight.shape[0])
    if out_dtype == torch.float32 and x.is_cuda and x.dtype != torch.float32:
        flat = x.reshape(-1, x.shape[-1])
        out = (
            torch.mm(flat, weight.T, out_dtype=torch.float32)
            if bias is None
            else torch.addmm(bias, flat, weight.T, out_dtype=torch.float32)
        )
        return out.view(*x.shape[:-1], weight.shape[0])
    return F.linear(x, weight, bias).to(out_dtype)
