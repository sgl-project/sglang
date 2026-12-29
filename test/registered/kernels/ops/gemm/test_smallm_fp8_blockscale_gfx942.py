# Adapted from the unit test of https://github.com/sgl-project/sglang/pull/59216:
# the helpers, the walk over SHAPES and the fallback case.
"""The gfx942 fused quant + FP8 block-scale GEMM against the pair it stands in for,
aiter's 1x128 activation quant + the CK bpreshuffle GEMM: the same bits, NaN and
Inf included (a signaling NaN only against AITER d02f9d058 and later).
"""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx942 as B
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import fp8_utils
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

# exponent ranges of the 128-wide groups' magnitudes: all alike, spiky, and
# straddling the quant's 1e-10 amax floor
RANGES = ((0, 0), (-10, 10), (-40, -28))
QNAN, NEG_QNAN, SNAN, INF, NEG_INF, BIG = 0x7FC0, 0xFFC0, 0x7F81, 0x7F80, 0xFF80, 0x4500
# (row, column, bf16 bits) written over a finite x; row -1 is the last row
NON_FINITE = (
    (),
    ((0, 5, QNAN),),
    ((0, 5, NEG_QNAN), (-1, 200, QNAN)),
    # the amax must not lose the maximum next to a NaN
    ((0, 2, BIG), (0, 3, QNAN)),
    tuple((0, c, QNAN) for c in range(128)),
    ((0, 5, INF),),
    ((0, 5, NEG_INF),),
    ((0, 5, INF), (0, 70, NEG_INF)),
    ((0, 5, INF), (0, 300, INF)),
    ((-1, 129, INF), (0, 1, QNAN)),
    tuple((0, c, INF) for c in range(128)),
)
SIGNALING_NAN = (
    ((0, 5, SNAN),),
    # the amax must not restart at the NaN and lose the maximum before it
    ((0, 2, BIG), (0, 3, SNAN)),
    ((-1, 17, BIG), (-1, 19, SNAN)),
    ((0, 5, INF), (0, 6, SNAN)),
)


def _x(m, k, lo=0, hi=0):
    """bf16 rows whose every 128-wide group has its own magnitude 2^lo .. 2^hi."""
    x = torch.randn(m, k // 128, 128, device="cuda")
    x = x * torch.exp2(torch.randint(lo, hi + 1, (m, k // 128, 1), device="cuda"))
    if hi < 0:
        x[:, 0] = 0  # an all-zero group takes the floor itself
    return x.view(m, k).bfloat16()


def _put(x, cells):
    """Write (row, column, bf16 bits) cells into x."""
    bits = x.view(torch.int16)
    for row, col, value in cells:
        bits[row, col] = value - (value >> 15 << 16)
    return x


def _w(n, k, nan_at=()):
    """(plain weight, the same preshuffled as Fp8LinearMethod does at load, scale)."""
    from aiter.ops.shuffle import shuffle_weight

    # every e4m3fnuz bit pattern but NaN (0x80): magnitudes of 2^-10 .. 240, so
    # the products of a block summed in another order round differently
    plain = torch.randint(0, 256, (n, k), device="cuda", dtype=torch.uint8)
    plain[plain == 0x80] = 0
    for row, col in nan_at:
        plain[row, col] = 0x80
    plain = plain.view(torch.float8_e4m3fnuz)
    ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2 + 1e-3
    return plain, shuffle_weight(plain, (16, 16)), ws


def _linear(x, wq, ws, bpreshuffled=True, **kwargs):
    return fp8_utils.aiter_w8a8_block_fp8_linear(
        x, wq, [128, 128], ws, bpreshuffled=bpreshuffled, **kwargs
    )


def _ck_gemm(xq, wq, x_scale, w_scale, dtype):
    """aiter's CK bpreshuffle GEMM, whatever kernel its tuned table names: the asm
    one it picks for some (M, N, K) rounds differently."""
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle_ck

    out = torch.empty(xq.shape[0], wq.shape[0], dtype=dtype, device=xq.device)
    return gemm_a8w8_blockscale_bpreshuffle_ck(xq, wq, x_scale, w_scale, out)


def _default(x, wq, ws, **kwargs):
    """The public entry with the kernel switched off, on the CK GEMM."""
    with (
        envs.SGLANG_ROCM_SMALLM_FP8_BS.override(False),
        patch.object(fp8_utils, "gemm_a8w8_blockscale_bpreshuffle", _ck_gemm),
    ):
        return _linear(x, wq, ws, **kwargs)


def _pair_skips_signaling_nan():
    """Whether the pair's amax skips a signaling NaN like a quiet one: AITER quiets
    it first since d02f9d058; before, the amax restarts there and loses BIG."""
    _, wq, ws = _w(2048, 2048)
    x = _x(1, 2048)
    quiet = _default(_put(x.clone(), ((0, 2, BIG), (0, 3, QNAN))), wq, ws)
    signaling = _default(_put(x.clone(), ((0, 2, BIG), (0, 3, SNAN))), wq, ws)
    return torch.equal(quiet.view(torch.int16), signaling.view(torch.int16))


@unittest.skipUnless(fp8_utils._use_aiter_gfx942, "gfx942 with AITER only")
class TestSmallMFp8BlockscaleGfx942(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def assertSameBits(self, out, ref, msg=None):
        self.assertIsNotNone(out, msg)
        self.assertEqual(out.dtype, ref.dtype, msg)
        same = torch.equal(out.view(torch.int16), ref.view(torch.int16))
        self.assertTrue(same, msg)

    def test_bit_identical_to_default(self):
        """Every M a shape is served at: aiter picks its GEMM instance by M, and
        the kernel its x layout and block rows.
        Red if the kernel differs from the pair by a bit at any (shape, M) of SHAPES,
        or try_smallm_fp8_bs_linear serves a shape above its max M."""
        for (n, k), (max_m, *_) in B.SHAPES.items():
            _, wq, ws = _w(n, k)
            for m in range(1, max_m + 2):
                for lo, hi in RANGES:
                    x = _x(m, k, lo, hi)
                    out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                    if m > max_m:
                        self.assertIsNone(out, f"{n=} {k=} {m=}")
                    else:
                        self.assertSameBits(
                            out, _default(x, wq, ws), f"{n=} {k=} {m=} {lo=}"
                        )

    def _check_cells(self, cases):
        for (n, k), m in (
            ((2048, 2048), 3),
            ((4096, 2048), 8),
            ((6144, 1536), 16),
            ((2624, 6144), 24),
        ):
            _, wq, ws = _w(n, k, nan_at=((0, 7), (17, 130), (n - 1, k - 1)))
            for case, cells in enumerate(cases):
                x = _put(_x(m, k), cells)
                out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                self.assertSameBits(out, _default(x, wq, ws), f"{n=} {m=} {case=}")

    def test_non_finite(self):
        """The pair quantizes a NaN in x to -240 under a scale that skips it, turns
        a group holding an Inf into Inf and NaN outputs, and writes every NaN, a
        NaN weight's too, as 0x7fc0; the kernel must do the same.
        Red if the kernel's amax counts a NaN or skips an Inf,
        or a NaN comes out with other bits than 0x7fc0."""
        self._check_cells(NON_FINITE)

    def test_signaling_nan(self):
        """The kernel skips a signaling NaN in the amax as it skips a quiet one.
        Red if its amax restarts at a signaling NaN, losing the maximum before it."""
        if not _pair_skips_signaling_nan():
            self.skipTest("this AITER restarts the quant's amax at a signaling NaN")
        self._check_cells(SIGNALING_NAN)

    def test_row_stride(self):
        """Rows 64 elements apart: the kernel reads x by its row stride.
        Red if it steps from row to row by K instead."""
        n, k = 2048, 2048
        _, wq, ws = _w(n, k)
        for m in (4, 8, 16, 24):
            wide = torch.zeros(m, k + 64, device="cuda", dtype=torch.bfloat16)
            wide[:, :k] = _x(m, k)
            out = B.try_smallm_fp8_bs_linear(wide[:, :k], wq, ws)
            self.assertSameBits(out, _default(wide[:, :k].contiguous(), wq, ws), m)

    def test_rejects_what_it_does_not_cover(self):
        """An input the kernel does not implement returns None, for the default path:
        too many rows, another shape or dtype, a strided or unaligned operand.
        Red if try_smallm_fp8_bs_linear drops one of its checks or its switch."""
        n, k = 2048, 2048
        _, wq, ws = _w(n, k)
        x = _x(4, k)
        wide = torch.randn(4, 2 * k, device="cuda").bfloat16()
        wide_w = torch.zeros(n, 2 * k, device="cuda", dtype=wq.dtype)
        for bad_x, bad_w, bad_ws in (
            (_x(B.SHAPES[n, k][0] + 1, k), wq, ws),
            (x.half(), wq, ws),
            # every other element; x, then its rows, 8 bytes off 16-byte alignment
            (wide[:, ::2], wq, ws),
            (wide[:, 4 : k + 4], wq, ws),
            (wide[:, : k + 4].contiguous()[:, :k], wq, ws),
            (x, wq.view(torch.float8_e4m3fn), ws),
            (x, wq.t(), ws),
            # a weight of another K, and one 8 bytes off 16-byte alignment
            (x, wide_w, ws),
            (x, wide_w.view(-1)[8 : 8 + n * k].view(n, k), ws),
            (x, wq, ws.double()),
            (x, wq, ws.t().contiguous().t()),
            (x, wq, ws[:-1]),
            (x, wq[:1024], ws[:8]),
        ):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(bad_x, bad_w, bad_ws))
        with envs.SGLANG_ROCM_SMALLM_FP8_BS.override(False):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(x, wq, ws))

    def test_graph_replay(self):
        """A CUDA graph that captured the kernel runs it again on replay,
        on the data then in the captured input.
        Red if a replay launches nothing and leaves the capture-time result."""
        n, k = 2624, 6144
        _, wq, ws = _w(n, k)
        x = _x(8, k)
        self.assertIsNotNone(B.try_smallm_fp8_bs_linear(x, wq, ws))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = B.try_smallm_fp8_bs_linear(x, wq, ws)
        # new data in the captured input: a replay that launches nothing leaves
        # the result of the capture-time run
        x.copy_(_x(8, k))
        graph.replay()
        self.assertSameBits(out, _default(x, wq, ws))


if __name__ == "__main__":
    unittest.main()
