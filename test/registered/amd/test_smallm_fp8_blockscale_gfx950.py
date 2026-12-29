import os
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx950 as B
from sglang.srt.layers.quantization import fp8_utils
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

SHAPES = [(5120, 4096), (4608, 4096), (4096, 2048), (2560, 4096), (4096, 1024)]
MS = (1, 3, 4, 8, 9, 16, 17, 24, 32)


def _x(m, k):
    # per-group magnitudes differ so every 128-wide group gets its own scale
    g = torch.rand(m, k // 128, 1, device="cuda") * 8
    return (torch.randn(m, k // 128, 128, device="cuda") * g).view(m, k).bfloat16()


def _w(w):
    from aiter.ops.shuffle import shuffle_weight

    wq = shuffle_weight(w.to(torch.float8_e4m3fn), (16, 16))
    wq.is_shuffled = True
    return wq


@unittest.skipUnless(
    torch.version.hip
    and fp8_utils._use_aiter_bpreshuffle_gfx95
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    "gfx950 (MI35x) with AITER bpreshuffle only",
)
class TestSmallMFp8BlockscaleGfx950(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_matches_aiter(self):
        from aiter import gemm_a8w8_blockscale_bpreshuffle as gemm

        materialize = fp8_utils.materialize_bpreshuffle_fp8_scale
        q = fp8_utils.aiter_per1x128_quant

        for n, k in SHAPES:
            wq = _w(torch.randn(n, k, device="cuda") * 0.5)
            ws = torch.rand(n // 128, k // 128, device="cuda") * 1e-2 + 1e-3
            for m in MS:
                x = _x(m, k)
                xq, xs = q(x, quant_dtype=torch.float8_e4m3fn, transpose_scale=False)
                ref = gemm(xq, wq, materialize(xs), ws, dtype=torch.bfloat16)
                out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    def test_quant_bit_exact(self):
        # one-hot weights, unit scales: out[m, n] = bf16(q[m, k] * xs[m, k // 128])
        q = fp8_utils.aiter_per1x128_quant
        for n, k in SHAPES:
            col = torch.arange(n, device="cuda") % k
            wq = _w(torch.nn.functional.one_hot(col, k).float())
            ws = torch.ones(n // 128, k // 128, device="cuda")
            for m in MS:
                x = _x(m, k)
                xq, xs = q(x, quant_dtype=torch.float8_e4m3fn, transpose_scale=False)
                ref = (xq.float() * xs.repeat_interleave(128, 1))[:, col].bfloat16()
                out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                self.assertTrue(torch.equal(out, ref), f"{n=} {m=}")

    def test_fallback(self):
        wq = _w(torch.zeros(4096, 2048, device="cuda"))
        ws = torch.ones(32, 16, device="cuda")
        x = _x(4, 2048)
        unaligned = torch.randn(4, 2052, device="cuda").bfloat16()[:, :2048]
        for bad_x, bad_w in (
            (_x(33, 2048), wq),
            (x.half(), wq),
            (unaligned, wq),
            (x, wq.view(torch.uint8).view(wq.dtype)),
        ):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(bad_x, bad_w, ws))
        with mock.patch.dict(os.environ, {"SGLANG_ROCM_SMALLM_FP8_BS": "0"}):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(x, wq, ws))

    def test_graph_replay(self):
        wq = _w(torch.randn(5120, 4096, device="cuda") * 0.5)
        ws = torch.rand(40, 32, device="cuda") * 1e-2
        x = _x(4, 4096)
        eager = B.try_smallm_fp8_bs_linear(x, wq, ws)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = B.try_smallm_fp8_bs_linear(x, wq, ws)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, eager))

    def test_splitk_matches_aiter(self):
        from aiter import gemm_a8w8_blockscale_bpreshuffle as gemm

        q = fp8_utils.aiter_per1x128_quant
        materialize = fp8_utils.materialize_bpreshuffle_fp8_scale
        for (n, k), rows in B.SPLITK_SHAPES.items():
            wq = _w(torch.randn(n, k, device="cuda") * 0.5)
            ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2 + 1e-3
            max_m = max(r[0] for r in rows)
            ms = {1, 3, 4, 16, 17, 32, 33, 64, max_m // 2 + 1, max_m}
            for m in sorted(m for m in ms if m <= max_m):
                x = _x(m, k)
                xq, xs = q(x, quant_dtype=torch.float8_e4m3fn, transpose_scale=False)
                ref = gemm(xq, wq, materialize(xs), ws, dtype=torch.bfloat16)
                # bf16 input (quantized in the kernel), producer-quantized input with
                # a row-major and a column-major (bpreshuffle) scale
                for out in (
                    B.try_splitk_fp8_bs_linear(x, wq, ws),
                    B.try_splitk_fp8_bs_linear(xq, wq, ws, x_scale=xs),
                    B.try_splitk_fp8_bs_linear(xq, wq, ws, x_scale=materialize(xs)),
                ):
                    self.assertIsNotNone(out, f"{n=} {k=} {m=}")
                    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    def test_splitk_fallback(self):
        n, k = 16384, 2048
        wq = _w(torch.zeros(n, k, device="cuda"))
        ws = torch.ones(n // 128, k // 128, device="cuda")
        x = _x(4, k)
        xq, xs = fp8_utils.aiter_per1x128_quant(x, quant_dtype=torch.float8_e4m3fn)
        self.assertIsNone(B.try_splitk_fp8_bs_linear(_x(33, k), wq, ws))  # M > 32
        self.assertIsNone(B.try_splitk_fp8_bs_linear(xq, wq, ws))  # fp8 needs a scale
        self.assertIsNone(B.try_splitk_fp8_bs_linear(xq, wq, ws, x_scale=xs[:, :1]))
        with mock.patch.dict(os.environ, {"SGLANG_ROCM_SMALLM_FP8_BS": "0"}):
            self.assertIsNone(B.try_splitk_fp8_bs_linear(x, wq, ws))
        # N not a multiple of 128 (fused_qkv_a): its own M cap
        n, k = 2624, 6144
        wq = _w(torch.zeros(n, k, device="cuda"))
        ws = torch.ones((n + 127) // 128, k // 128, device="cuda")
        self.assertIsNotNone(B.try_splitk_fp8_bs_linear(_x(4, k), wq, ws))
        self.assertIsNone(B.try_splitk_fp8_bs_linear(_x(33, k), wq, ws))

    def test_splitk_graph_replay(self):
        # every shape twice in one graph, replayed many times: the cross-block split-K
        # (bs3) kernels share a per-shape workspace and must re-arm their tile counters
        ops = []
        for (n, k), rows in B.SPLITK_SHAPES.items():
            wq = _w(torch.randn(n, k, device="cuda") * 0.5)
            ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2
            for m in (1, min(4, rows[0][0])):
                x = _x(m, k)
                ops.append((n, k, x, wq, ws, B.try_splitk_fp8_bs_linear(x, wq, ws)))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = [
                [B.try_splitk_fp8_bs_linear(x, wq, ws) for _ in range(2)]
                for _, _, x, wq, ws, _ in ops
            ]
        for _ in range(20):
            g.replay()
            torch.cuda.synchronize()
            for (n, k, x, _, _, eager), pair in zip(ops, outs):
                for out in pair:
                    self.assertTrue(
                        torch.equal(out, eager), f"{n=} {k=} m={x.shape[0]}"
                    )


if __name__ == "__main__":
    unittest.main()
