# Adapted from the unit test of https://github.com/sgl-project/sglang/pull/59216:
# the helpers, the walk over SHAPES, the fallback and hook-condition cases.
"""The gfx942 fused quant + FP8 block-scale GEMM against the pair it stands in for,
aiter's 1x128 activation quant + the CK bpreshuffle GEMM: the same bits, NaN and
Inf included (a signaling NaN only against AITER d02f9d058 and later).
"""

import subprocess
import unittest
from unittest import mock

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


def _default(x, wq, ws, **kwargs):
    """The public entry with the kernel switched off."""
    with envs.SGLANG_ROCM_SMALLM_FP8_BS.override(False):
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
        the kernel its x layout and block rows."""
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

    def test_minimax_decode_steps_it_serves(self):
        """With a DSpark block of 7, MiniMax-M3.1-Flash at TP4 decodes 8 rows a
        request and its draft 7: up to how many requests each layer is served, and
        no further. A row's max M changed, o_proj's too, moves that silently."""
        for (n, k), rows, requests in (
            ((2560, 6144), 8, 3),  # fused_qkv_index_proj
            ((6144, 2048), 8, 2),  # o_proj
            ((1536, 6144), 8, 6),  # shared expert gate_up_proj
            ((6144, 768), 8, 4),  # shared expert down_proj
            ((6144, 3072), 8, 2),  # dense MLP down_proj
            ((2304, 6144), 7, 4),  # draft qkv_proj
        ):
            _, wq, ws = _w(n, k)
            served = B.try_smallm_fp8_bs_linear(_x(rows * requests, k), wq, ws)
            self.assertIsNotNone(served, f"{n=} {k=} {requests=}")
            beyond = B.try_smallm_fp8_bs_linear(_x(rows * (requests + 1), k), wq, ws)
            self.assertIsNone(beyond, f"{n=} {k=} {requests=}")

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
        NaN weight's too, as 0x7fc0; the kernel must do the same."""
        self._check_cells(NON_FINITE)

    def test_signaling_nan(self):
        """The kernel skips a signaling NaN in the amax as it skips a quiet one."""
        if not _pair_skips_signaling_nan():
            self.skipTest("this AITER restarts the quant's amax at a signaling NaN")
        self._check_cells(SIGNALING_NAN)

    def test_row_stride(self):
        # rows 64 elements apart: the kernel reads x by its row stride
        n, k = 2048, 2048
        _, wq, ws = _w(n, k)
        for m in (4, 8, 16, 24):
            wide = torch.zeros(m, k + 64, device="cuda", dtype=torch.bfloat16)
            wide[:, :k] = _x(m, k)
            out = B.try_smallm_fp8_bs_linear(wide[:, :k], wq, ws)
            self.assertSameBits(out, _default(wide[:, :k].contiguous(), wq, ws), m)

    def test_rejects_what_it_does_not_cover(self):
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

    def test_stands_in_only_for_the_ck_bpreshuffle_pair(self):
        """The public entry serves the pair's calls from the kernel and no other:
        a bias, a weight not preshuffled at load and the Triton GEMM keep theirs."""
        n, k = 4096, 2048
        plain, wq, ws = _w(n, k)
        x = _x(4, k)
        bias = torch.randn(n, device="cuda").bfloat16()
        with_bias = _default(x, wq, ws, bias=bias)
        kernel, ck, triton = (torch.full_like(with_bias, v) for v in (7.0, 5.0, 3.0))
        with (
            mock.patch.object(B, "try_smallm_fp8_bs_linear", return_value=kernel),
            mock.patch.object(fp8_utils, "ck_gemm_a8w8_blockscale", return_value=ck),
            mock.patch.object(
                fp8_utils, "triton_gemm_a8w8_blockscale", return_value=triton
            ),
        ):
            self.assertSameBits(_linear(x, wq, ws), kernel)
            self.assertSameBits(_linear(x, wq, ws, bias=bias), with_bias)
            self.assertSameBits(_linear(x, plain, ws, bpreshuffled=False), ck)
            with envs.SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK.override(False):
                self.assertSameBits(_linear(x, wq, ws), triton)

    def test_build_failure_keeps_the_default_path(self):
        _, wq, ws = _w(2048, 2048)
        x = _x(4, 2048)
        ref = _default(x, wq, ws)
        failure = subprocess.CalledProcessError(1, "hipcc", stderr="k.hip:7: error: E")
        with (
            mock.patch.object(B, "_mod", None),
            mock.patch.object(B, "_fns", {}),
            mock.patch.object(
                B,
                "build_hip_module",
                # off for the process: a second build attempt would raise
                side_effect=[failure, AssertionError("built again")],
            ),
            self.assertLogs(B.logger, "WARNING") as logs,
        ):
            self.assertSameBits(_linear(x, wq, ws), ref)
            self.assertSameBits(_linear(x, wq, ws), ref)
        self.assertIn("k.hip:7: error: E", logs.output[0])

    def test_graph_replay(self):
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
