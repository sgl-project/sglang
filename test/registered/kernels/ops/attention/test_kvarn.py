# SPDX-License-Identifier: Apache-2.0
"""Reference balancing adapted from jtabet, SGLang #31967."""

import unittest

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.kvarn.hadamard import build_hadamard
from sglang.kernels.ops.attention.kvarn.quant import _encode, _read
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_DEFAULT_ITERATIONS = 8
_CLIP_STD_MIN = 1e-3
_CLIP_STD_MAX = 1e3
_LOG_S_MIN = -0.3
_LOG_S_MAX = 10.0


def _imbalance(tile: torch.Tensor) -> torch.Tensor:
    """Sum of column-std spread and row-std spread.

    Lower is better; a perfectly balanced tile has ``imbalance == 2``.
    """
    sc = tile.std(dim=-2)  # along rows ⇒ per-column std
    sr = tile.std(dim=-1)  # along cols ⇒ per-row std
    return sc.amax(dim=-1) / sc.amin(dim=-1).clamp_min(1e-8) + sr.amax(
        dim=-1
    ) / sr.amin(dim=-1).clamp_min(1e-8)


def variance_normalize_batched(
    tiles: torch.Tensor,
    iterations: int = _DEFAULT_ITERATIONS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched version: tiles is [N, R, C].

    Returns:
        balanced [N, R, C] fp32
        s_col    [N, 1, C] fp32
        s_row    [N, R, 1] fp32
    """
    m = tiles.float()
    N, R, C = m.shape
    dev = m.device

    log_s_col = torch.zeros(N, 1, C, device=dev)
    log_s_row = torch.zeros(N, R, 1, device=dev)

    cur = m / log_s_col.exp() / log_s_row.exp()
    imb_best = _imbalance(cur)  # [N]
    sc_best = log_s_col.exp().clone()
    sr_best = log_s_row.exp().clone()

    for _ in range(iterations):
        col_std = cur.std(dim=1, keepdim=True).clamp(_CLIP_STD_MIN, _CLIP_STD_MAX)
        log_s_col = (log_s_col + col_std.log()).clip(_LOG_S_MIN, _LOG_S_MAX)
        cur = m / log_s_col.exp() / log_s_row.exp()

        row_std = cur.std(dim=2, keepdim=True).clamp(_CLIP_STD_MIN, _CLIP_STD_MAX)
        log_s_row = (log_s_row + row_std.log()).clip(_LOG_S_MIN, _LOG_S_MAX)
        cur = m / log_s_col.exp() / log_s_row.exp()

        imb = _imbalance(cur)  # [N]
        better = imb <= imb_best
        if better.any():
            mask = better.view(N, 1, 1).to(log_s_col.dtype)
            sc_best = mask * log_s_col.exp() + (1 - mask) * sc_best
            sr_best = mask * log_s_row.exp() + (1 - mask) * sr_best
            imb_best = torch.where(better, imb, imb_best)

    balanced = m / sc_best / sr_best
    return balanced, sc_best, sr_best


@triton.jit
def codec(
    X, P, M, Y, G: tl.constexpr, D: tl.constexpr, K: tl.constexpr, B: tl.constexpr
):
    t = tl.program_id(0).to(tl.int64)
    a = t * G * D + tl.arange(0, G)[:, None] * D + tl.arange(0, D)[None, :]
    _encode(tl.load(X + a), P, M, t, G, D, K, B)


@triton.jit
def read(P, M, Y, G: tl.constexpr, D: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    a = t * G * D + tl.arange(0, G)[:, None] * D + tl.arange(0, D)[None, :]
    tl.store(Y + a, _read(P, M, t, G, D, K, B))


class TestKVarNCodec(CustomTestCase):
    def test_hadamard(self):
        for d in (64, 128, 256):
            h = build_hadamard(d, torch.device("cuda"))
            torch.testing.assert_close(
                h @ h.T, torch.eye(d, device="cuda"), atol=1e-5, rtol=0
            )
        with self.assertRaises(ValueError):
            build_hadamard(96, torch.device("cuda"))

    def test_codec(self):
        torch.manual_seed(19)
        for K, B in [(True, 4), (False, 4), (False, 2)]:
            for G, D in [(g, d) for g in (64, 128) for d in (64, 128, 256)]:
                x = torch.randn((6, G, D), device="cuda") * 3
                x[0] = 0
                y = torch.empty_like(x)
                p = torch.empty(6, G, D * B // 8, device="cuda", dtype=torch.uint8)
                m = torch.empty(
                    6, 2 * D + G if K else 2 * G + D, device="cuda", dtype=torch.float16
                )
                codec[(6,)](x, p, m, y, G, D, K, B, num_warps=8)
                read[(6,)](p, m, y, G, D, K, B)
                a, c, r = variance_normalize_batched(x.transpose(1, 2) if K else x)
                lo = a.amin(2, True)
                s = ((a.amax(2, True) - lo) / (2**B - 1)).clamp_min(1e-10)
                z = (
                    ((a - lo) / s).round() * (s * r).half().float()
                    + (lo * r).half().float()
                ) * c.half().float()
                if K:
                    z = z.transpose(1, 2)

                self.assertTrue(m.isfinite().all())
                self.assertEqual(y[0].count_nonzero().item(), 0)
                self.assertLess(((y - z).norm() / z.norm()).item(), 0.02)
                self.assertLess(
                    ((y - x).norm() / x.norm()).item(), 0.13 if B == 4 else 0.58
                )
                a, b, c = m.float().split([D, D, G] if K else [G, G, D], 1)
                codes = torch.stack(
                    [(p >> i) & (2**B - 1) for i in range(0, 8, B)], -1
                ).flatten(2)
                if K:
                    decoded = (codes * a[:, None] + b[:, None]) * c[:, :, None]
                else:
                    decoded = (codes * a[:, :, None] + b[:, :, None]) * c[:, None]
                torch.testing.assert_close(y, decoded)


if __name__ == "__main__":
    unittest.main(verbosity=2)
