# SPDX-License-Identifier: Apache-2.0
"""Cast-after-weight RMSNorm for the Gemma diffusion text encoders.

``Gemma2RMSNorm`` / ``Gemma3RMSNorm`` scale the normalised activation by
``1 + weight`` and round to BF16 once, after the weight multiply;
``Gemma4UnifiedRMSNorm`` scales by ``weight`` (or by nothing when the norm has
no weight) the same way.  The eager chain is 9-10 kernels per call
(``float`` -> ``pow`` -> ``mean`` -> ``+ eps`` -> ``rsqrt`` -> ``mul`` ->
``weight`` -> ``mul`` -> cast).  This kernel reproduces ATen's ordered FP32
mean and the single final BF16 rounding in one launch.

Only BF16 contiguous inputs with a multiple-of-128 last dimension and at least
16 rows are eligible; the 32-lane ordered reduction is verified against the
live eager chain per signature by the caller's ``BitExactFusionGate``.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32, round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.kernels.ops.diffusion.common.platform import is_cuda
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _fold_halves(values, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # Match shfl_down: first half + second half, largest offset first.
    lo, hi = tl.split(tl.permute(tl.reshape(values, (ROWS, 2, WIDTH)), (0, 2, 1)))
    return lo + hi


@triton.jit
def _ordered_mean_from_partials(acc, ROWS: tl.constexpr, DIM: tl.constexpr):
    even, odd = tl.split(tl.reshape(acc, (ROWS, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    total = ((a + b) + c) + d
    total = _fold_halves(total, ROWS, 16)
    total = _fold_halves(total, ROWS, 8)
    total = _fold_halves(total, ROWS, 4)
    total = _fold_halves(total, ROWS, 2)
    total = _fold_halves(total, ROWS, 1)
    return mul_rn_f32(tl.reshape(total, (ROWS,)), 1.0 / DIM)


@triton.jit
def _gemma_rmsnorm_kernel(
    X,
    W,
    Out,
    M,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    ONE_PLUS: tl.constexpr,
    HAS_W: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    lanes = tl.arange(0, 32)
    parts = tl.arange(0, 4)
    acc = tl.full((ROWS, 32, 4), 0, tl.float32)
    # ATen vectorizes the already-rounded FP32 squares, four per lane.
    for chunk in tl.static_range(DIM // 128):
        cols = chunk * 128 + lanes[:, None] * 4 + parts[None, :]
        x = tl.load(
            X + rows[:, None, None] * DIM + cols[None, :, :], row_mask[:, None, None], 0
        ).to(tl.float32)
        acc = acc + mul_rn_f32(x, x)
    mean = _ordered_mean_from_partials(acc, ROWS, DIM)
    rstd = cuda_rsqrtf(mean + EPS)
    cols = tl.arange(0, BLOCK)
    cmask = row_mask[:, None] & (cols[None, :] < DIM)
    x = tl.load(X + rows[:, None] * DIM + cols[None, :], cmask, 0).to(tl.float32)
    normalized = mul_rn_f32(x, rstd[:, None])
    if HAS_W:
        weight = tl.load(W + cols, cols < DIM, 0).to(tl.float32)
        if ONE_PLUS:
            weight = 1.0 + weight
        normalized = mul_rn_f32(normalized, weight[None, :])
    # Gemma rounds to BF16 only after the weight multiply; round_bf16_to_fp32
    # performs the RNE round and the store truncation below is then exact.
    out = round_bf16_to_fp32(normalized)
    tl.store(Out + rows[:, None] * DIM + cols[None, :], out.to(tl.bfloat16), cmask)


def can_use_gemma_rmsnorm_bitexact(
    x: torch.Tensor, weight: torch.Tensor | None, one_plus: bool
) -> bool:
    if not (
        is_cuda()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.is_contiguous()
        and x.numel() < 2**31
        and 128 <= x.shape[-1] <= 4096
        and x.shape[-1] % 128 == 0
        and 16 <= x.numel() // x.shape[-1]
    ):
        return False
    if weight is None:
        return not one_plus
    return (
        weight.is_cuda
        and weight.device == x.device
        and weight.dtype in (torch.float32, torch.bfloat16)
        and weight.shape == (x.shape[-1],)
        and weight.is_contiguous()
    )


def _fake_gemma_rmsnorm(x, weight, eps, one_plus):
    return torch.empty_like(x)


@register_custom_op(
    op_name="gemma_rmsnorm_bitexact",
    mutates_args=[],
    fake_impl=_fake_gemma_rmsnorm,
)
@replay_launches
def gemma_rmsnorm_bitexact(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    one_plus: bool,
) -> torch.Tensor:
    """Gemma RMSNorm (``1 + weight`` or ``weight``) with one final BF16 cast."""
    if not can_use_gemma_rmsnorm_bitexact(x, weight, one_plus):
        raise ValueError("Unsupported Gemma RMSNorm inputs")
    with torch.cuda.device(x.device):
        dim = x.shape[-1]
        rows = x.numel() // dim
        rows_per_cta = 2 if dim >= 4096 else 4
        out = torch.empty_like(x)
        _gemma_rmsnorm_kernel[(triton.cdiv(rows, rows_per_cta),)](
            x,
            weight,
            out,
            rows,
            dim,
            rows_per_cta,
            triton.next_power_of_2(dim),
            eps,
            one_plus,
            weight is not None,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
