import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx950 as B
from sglang.srt.layers.quantization import fp8_utils
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

MS = (1, 3, 8, 12, 13, 16, 17, 32, 33, 48, 49, 64)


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

        for (n, k), rules in B.SHAPES.items():
            max_m = rules[-1][0]
            wq = _w(torch.randn(n, k, device="cuda") * 0.5)
            ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2 + 1e-3
            for m in (*[m for m in MS if m <= max_m], max_m + 1):
                x = _x(m, k)
                out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                if m > max_m:
                    self.assertIsNone(out, f"{n=} {k=} {m=}")
                    continue
                xq, xs = q(x, quant_dtype=torch.float8_e4m3fn, transpose_scale=False)
                ref = gemm(xq, wq, materialize(xs), ws, dtype=torch.bfloat16)
                torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    def test_quant_bit_exact(self):
        # one-hot weights, unit scales: out[m, n] = bf16(q[m, k] * xs[m, k // 128])
        q = fp8_utils.aiter_per1x128_quant
        for (n, k), rules in B.SHAPES.items():
            max_m = rules[-1][0]
            col = torch.arange(n, device="cuda") % k
            wq = _w(torch.nn.functional.one_hot(col, k).float())
            ws = torch.ones((n + 127) // 128, k // 128, device="cuda")
            for m in (m for m in MS if m <= max_m):
                x = _x(m, k)
                xq, xs = q(x, quant_dtype=torch.float8_e4m3fn, transpose_scale=False)
                ref = (xq.float() * xs.repeat_interleave(128, 1))[:, col].bfloat16()
                out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                self.assertTrue(torch.equal(out, ref), f"{n=} {k=} {m=}")

    def test_row_stride(self):
        n, k = 2624, 6144
        wq = _w(torch.randn(n, k, device="cuda") * 0.5)
        ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2 + 1e-3
        for m in (4, 8, 12):
            wide = torch.zeros(m, k + 64, device="cuda", dtype=torch.bfloat16)
            wide[:, :k] = _x(m, k)
            out = B.try_smallm_fp8_bs_linear(wide[:, :k], wq, ws)
            self.assertIsNotNone(out)
            ref = B.try_smallm_fp8_bs_linear(wide[:, :k].contiguous(), wq, ws)
            self.assertTrue(torch.equal(out, ref), f"{m=}")

    def test_fallback(self):
        wq = _w(torch.zeros(4096, 2048, device="cuda"))
        e5 = wq.view(torch.float8_e5m2)
        e5.is_shuffled = True
        wide_w = _w(torch.zeros(4096, 4096, device="cuda"))
        w3d = wq.unsqueeze(-1)
        w3d.is_shuffled = True
        cpu_w = wq.cpu()
        cpu_w.is_shuffled = True
        ws = torch.ones(32, 16, device="cuda")
        x = _x(4, 2048)
        unaligned = torch.randn(4, 2052, device="cuda").bfloat16()[:, :2048]
        for bad_x, bad_w, bad_ws in (
            (_x(0, 2048), wq, ws),
            (_x(33, 2048), wq, ws),
            (x.unsqueeze(0), wq, ws),
            (x.cpu(), cpu_w, ws.cpu()),
            (x, cpu_w, ws),
            (x.half(), wq, ws),
            (unaligned, wq, ws),
            (x, wq.view(torch.uint8).view(wq.dtype), ws),
            (x, e5, ws),
            (x, wide_w, ws),
            (x, w3d, ws),
            (x, wq, ws.double()),
            (x, wq, ws[:-1]),
        ):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(bad_x, bad_w, bad_ws))
        with mock.patch.dict(os.environ, {"SGLANG_ROCM_SMALLM_FP8_BS": "0"}):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(x, wq, ws))
        self.assertTrue(B.prefers_bf16_input(4, 4096, 2048))
        gfx942 = SimpleNamespace(hip=SimpleNamespace(gcn_arch="gfx942"))
        with mock.patch.object(B, "current_arch", return_value=gfx942):
            self.assertFalse(B.prefers_bf16_input(4, 4096, 2048))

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


if __name__ == "__main__":
    unittest.main()
