import os
import unittest
from unittest import mock

import torch
from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx942 as B
from sglang.kernels.ops.gemm.smallm_fp8_blockscale_gfx942 import prebuilt as P
from sglang.srt.layers.quantization import fp8_utils
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

OFF = {"SGLANG_ROCM_SMALLM_FP8_BS": "0"}


def _x(m, k, kind):
    if kind == "randn":
        return torch.randn(m, k, device="cuda").bfloat16()
    # every 128-wide group gets its own magnitude, 2^-10 .. 2^10
    e = torch.randint(-10, 11, (m, k // 128, 1), device="cuda").float()
    x = torch.randn(m, k // 128, 128, device="cuda") * torch.exp2(e)
    return x.view(m, k).bfloat16()


def _w(n, k):
    from aiter.ops.shuffle import shuffle_weight

    wq = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fnuz)
    ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2 + 1e-3
    return shuffle_weight(wq, (16, 16)), ws


def _ck_gemm(xq, wq, x_scale, w_scale, dtype):
    """aiter's CK bpreshuffle GEMM, whatever kernel its tuned table names: the asm
    one it picks for some M of 4096 x 4096 rounds differently."""
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle_ck

    out = torch.empty(xq.shape[0], wq.shape[0], dtype=dtype, device=xq.device)
    return gemm_a8w8_blockscale_bpreshuffle_ck(xq, wq, x_scale, w_scale, out)


def _linear(x, wq, ws, xs=None):
    return fp8_utils.aiter_w8a8_block_fp8_linear(
        x, wq, [128, 128], ws, input_scale=xs, bpreshuffled=True
    )


def _default(x, wq, ws, xs=None):
    with mock.patch.dict(os.environ, OFF):
        return _linear(x, wq, ws, xs)


def _taken(nk):
    """The row counts the tables give a kernel for a bf16 input."""
    ms = set()
    for table in (P.SHAPES, P.SHAPES_TWO_STEP, P.SHAPES_TILED):
        ms |= {m for row in table.get(nk, ()) for m in range(row[0], row[1] + 1)}
    return ms


def _edges(nk):
    """Both ends of every range in the tables, and the row counts next to them."""
    ends = {1, 257}
    for table in (
        P.SHAPES,
        P.SHAPES_TWO_STEP,
        P.SHAPES_TILED,
        P.SHAPES_TILED_QUANTIZED,
    ):
        ends |= {m for row in table.get(nk, ()) for m in row[:2]}
    return sorted({m + d for m in ends for d in (-1, 0, 1)} - {0})


@unittest.skipUnless(
    torch.version.hip
    and fp8_utils._use_aiter_gfx942
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"),
    "gfx942 (MI300X / MI325X) with AITER only",
)
class TestSmallMFp8PrebuiltGfx942(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        ck = mock.patch.object(fp8_utils, "gemm_a8w8_blockscale_bpreshuffle", _ck_gemm)
        ck.start()
        self.addCleanup(ck.stop)

    def test_tables_do_not_overlap(self):
        shapes = {*P.SHAPES, *P.SHAPES_TILED, *P.SHAPES_TILED_QUANTIZED}
        self.assertFalse(shapes & {*B.SHAPES})

    def test_bit_identical_to_default(self):
        for n, k in (*P.SHAPES, *P.SHAPES_TILED):
            wq, ws = _w(n, k)
            taken = _taken((n, k))
            for m in _edges((n, k)):
                for kind in ("randn", "range"):
                    x, tag = _x(m, k, kind), f"{n=} {k=} {m=} {kind}"
                    out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                    self.assertEqual(out is not None, m in taken, tag)
                    ref = _default(x, wq, ws)
                    self.assertTrue(torch.equal(_linear(x, wq, ws), ref), tag)
                    if out is not None:
                        self.assertTrue(torch.equal(out, ref), tag)

    def test_quantized_input_bit_identical(self):
        for (n, k), tiles in P.SHAPES_TILED_QUANTIZED.items():
            wq, ws = _w(n, k)
            for m in _edges((n, k)):
                for kind in ("randn", "range"):
                    q, s = P._per1x128_quant()(_x(m, k, kind))
                    xs = torch.as_strided(s.t().flatten(), s.shape, (1, m))
                    tag = f"{n=} {k=} {m=} {kind}"
                    out = B.try_smallm_fp8_bs_linear(q, wq, ws, xs)
                    self.assertEqual(out is not None, m <= tiles[-1].max_m, tag)
                    ref = _default(q, wq, ws, xs)
                    self.assertTrue(torch.equal(_linear(q, wq, ws, xs), ref), tag)
                    if out is not None:
                        self.assertTrue(torch.equal(out, ref), tag)
                    # the scale as the quant writes it, one row per token
                    out = B.try_smallm_fp8_bs_linear(q, wq, ws, s.clone())
                    if out is not None:
                        self.assertTrue(torch.equal(out, ref), tag)

    def test_quantized_input_on_template_shapes(self):
        # the shapes of B.SHAPES are served from a bf16 input only
        for n, k in B.SHAPES:
            wq, ws = _w(n, k)
            for m in (1, 4, 16):
                q, s = P._per1x128_quant()(_x(m, k, "range"))
                xs = torch.as_strided(s.t().flatten(), s.shape, (1, m))
                tag = f"{n=} {k=} {m=}"
                self.assertIsNone(B.try_smallm_fp8_bs_linear(q, wq, ws, xs), tag)
                ref = _default(q, wq, ws, xs)
                self.assertTrue(torch.equal(_linear(q, wq, ws, xs), ref), tag)

    def test_one_row_of_a_wider_tensor(self):
        # a direct call with a contiguous row whose row stride is not K
        wq, ws = _w(3072, 1536)
        x = _x(1, 2176, "randn")[:, :1536]
        self.assertEqual(x.stride(0), 2176)
        out = B.try_smallm_fp8_bs_linear(x, wq, ws)
        self.assertIsNotNone(out)
        self.assertTrue(torch.equal(out, _default(x.clone(), wq, ws)))

    def test_graph_replay(self):
        for n, k, ms in (
            (4096, 4096, (8, 70, 110)),
            (7168, 2048, (4, 40, 200)),
            (2560, 4096, (4, 40, 200)),
        ):
            wq, ws = _w(n, k)
            for m in ms:
                x = _x(m, k, "randn")
                B.try_smallm_fp8_bs_linear(x, wq, ws)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                x.copy_(_x(m, k, "range"))
                graph.replay()
                self.assertTrue(torch.equal(out, _default(x, wq, ws)), f"{n=} {m=}")

    def test_fallback(self):
        n, k = 4096, 4096
        wq, ws = _w(n, k)
        x = _x(8, k, "randn")
        self.assertIsNotNone(B.try_smallm_fp8_bs_linear(x, wq, ws))
        unaligned = torch.randn(8, k + 8, device="cuda").bfloat16()[:, 8:]
        for bad_x, bad_w, bad_ws in (
            (x.half(), wq, ws),
            (unaligned, wq, ws),
            (x, wq.view(torch.float8_e4m3fn), ws),
            (x, wq, ws.t()),
            (x, wq[:, : k // 2].contiguous(), ws),
            (x.cpu(), wq, ws),
            (x, wq.cpu(), ws),
            (x, wq, ws.cpu()),
            (x, wq[:1024], ws[:7]),
            (x[:0], wq, ws),
        ):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(bad_x, bad_w, bad_ws))
        with mock.patch.dict(os.environ, OFF):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(x, wq, ws))
        n, k = 4096, 256
        wq, ws = _w(n, k)
        q, s = P._per1x128_quant()(_x(4, k, "randn"))
        for bad_q, bad_s in (
            (q, s.half()),
            (q, s[:, :1]),
            (q.view(torch.uint8), s),
            (q.cpu(), s),
            (q, s.cpu()),
        ):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(bad_q, wq, ws, bad_s))

    def test_only_preshuffled_weight(self):
        wq, ws = _w(4096, 4096)
        x = _x(8, 4096, "randn")
        with (
            mock.patch.object(
                B, "try_smallm_fp8_bs_linear", wraps=B.try_smallm_fp8_bs_linear
            ) as hook,
            mock.patch.object(fp8_utils, "ck_gemm_a8w8_blockscale") as ck,
        ):
            _linear(x, wq, ws)
            self.assertEqual(hook.call_count, 1)
            fp8_utils.aiter_w8a8_block_fp8_linear(x, wq, [128, 128], ws)
            self.assertEqual(hook.call_count, 1)
            self.assertEqual(ck.call_count, 1)


if __name__ == "__main__":
    unittest.main()
