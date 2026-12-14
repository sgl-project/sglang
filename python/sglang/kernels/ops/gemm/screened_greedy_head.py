"""Greedy BF16 LM-head screening, adapted from github.com/bbopen/exact-lm-head.

The INT8 matrix proposes candidates. A row can win only if its score interval
overlaps the largest lower bound after rounding the endpoints to BF16.
"""

import torch
import triton
import triton.language as tl

# Bounds keep all products, residuals and sum-of-squares intermediates normal
# or zero, even when BF16 coefficients nearly cancel. Zero itself is valid.
_MIN = 2.0**-40
_MAX = 2.0**32
_WIDTH = 2048
_MAX_CANDIDATES = 256


@triton.jit
def _screen(
    Q,
    X,
    Scale,
    Radius,
    Upper,
    BlockLower,
    N: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    MIN: tl.constexpr,
    MAX: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, D)
    x = tl.load(X + col).to(tl.float32)
    xabs = tl.abs(x)
    valid = tl.min(((xabs == 0) | ((xabs >= MIN) & (xabs <= MAX))).to(tl.int32), 0)
    xnorm = tl.sqrt(tl.sum(x * x, 0)) * 1.001
    q = tl.load(Q + row[:, None] * D + col[None, :], row[:, None] < N, 0)
    scale = tl.load(Scale + row, row < N, 0)
    radius = tl.load(Radius + row, row < N, 0) * xnorm
    center = tl.sum(q.to(tl.float32) * x[None, :], 1) * scale
    lower = (center - radius).to(tl.bfloat16).to(tl.float32)
    upper = (center + radius).to(tl.bfloat16).to(tl.float32)
    tl.store(Upper + row, tl.where(valid != 0, upper, float("inf")), row < N)
    lower = tl.where((row < N) & (valid != 0), lower, -float("inf"))
    tl.store(BlockLower + tl.program_id(0), tl.max(lower, 0))


class ScreenedGreedyHead:
    def __init__(self, weight, codes, scales, radii):
        self.weight = weight
        self.codes = codes
        self.scales = scales
        self.radii = radii

    @classmethod
    @torch.no_grad()
    def prepare(cls, weight):
        if (
            weight.ndim != 2
            or weight.shape[0] == 0
            or weight.shape[1] != _WIDTH
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
        ):
            return None
        n, d = weight.shape
        codes = torch.empty_like(weight, dtype=torch.int8)
        scales = torch.empty(n, device=weight.device, dtype=torch.float32)
        radii = torch.empty_like(scales)
        valid = torch.ones((), device=weight.device, dtype=torch.bool)
        # gamma_d <= 2*d*2^-23 bounds absolute FP32 dot error times
        # sum(abs(w*x)), even with rounding toward zero. Allow this error for
        # both reductions, evaluating center +/- radius, and metadata rounding.
        roundoff = 8 * d * 2.0**-23
        for start in range(0, n, 2048):
            rows = slice(start, start + 2048)
            w = weight[rows].float()
            a = w.abs()
            valid &= ((a == 0) | ((a >= _MIN) & (a <= _MAX))).all()
            scale = a.amax(dim=1) / 127
            scale = torch.where(scale == 0, 1.0, scale)
            q = (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
            codes[rows] = q
            scales[rows] = scale
            # Both q * scale and the BF16 source are exactly representable in FP64.
            residual = w.double() - q.double() * scale.double()[:, None]
            norm = torch.linalg.vector_norm(w.double(), dim=1)
            radii[rows] = (
                1.01 * torch.linalg.vector_norm(residual, dim=1) + roundoff * norm
            )
        if not valid.item():
            return None
        return cls(weight, codes, scales, radii)

    @torch.no_grad()
    def try_token(self, hidden):
        if (
            hidden.shape != (1, _WIDTH)
            or hidden.device != self.weight.device
            or hidden.dtype != torch.bfloat16
            or not hidden.is_contiguous()
            or torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        ):
            return None
        n, d = self.weight.shape
        rows_per_block = 8
        upper = torch.empty_like(self.radii)
        block_lower = upper.new_empty(triton.cdiv(n, rows_per_block))
        _screen[(block_lower.numel(),)](
            self.codes,
            hidden,
            self.scales,
            self.radii,
            upper,
            block_lower,
            n,
            d,
            rows_per_block,
            _MIN,
            _MAX,
        )
        threshold = block_lower.amax()
        ids = torch.nonzero((upper >= threshold) & (threshold != -torch.inf)).flatten()
        if ids.numel() == 0 or ids.numel() > _MAX_CANDIDATES:
            return None
        if ids.numel() == 1:
            return int(ids.item())
        # cuBLAS and a candidate-only reduction can associate the same terms
        # differently. Enclose every possible full-FP32 sum, then use the
        # native BF16 output dtype and first-index tie rule.
        products = self.weight.index_select(0, ids).double() * hidden.double()
        center = products.sum(dim=1)
        error = (4 * d * 2.0**-23) * products.abs().sum(dim=1)
        lo = (center - error).float().bfloat16().float()
        hi = (center + error).float().bfloat16().float()
        best = lo.argmax()
        token = ids[best]
        wins = (ids == token) | (hi < lo[best]) | ((hi == lo[best]) & (ids > token))
        token = int(torch.where(wins.all(), token, -1).item())
        return token if token >= 0 else None
