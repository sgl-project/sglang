import os
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm import bf16_smallm_gfx942 as B
from sglang.srt.layers.quantization import unquant
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd")


def _x(m, k, kind):
    if kind == "randn":
        return torch.randn(m, k, device="cuda").bfloat16()
    # per-element magnitudes 2^-10 .. 2^10
    e = torch.randint(-10, 11, (m, k), device="cuda").float()
    return (torch.randn(m, k, device="cuda") * torch.exp2(e)).bfloat16()


def _layer(w):
    layer = torch.nn.Module()
    layer.register_parameter("weight", torch.nn.Parameter(w, requires_grad=False))
    return layer


@unittest.skipUnless(
    torch.version.hip
    and unquant._use_aiter
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"),
    "gfx942 (MI300X / MI325X) with AITER only",
)
class TestBf16SmallMGfx942(CustomTestCase):
    @staticmethod
    def _reordered(on):
        return mock.patch.object(
            B.envs.SGLANG_ROCM_BF16_SMALLM_GFX942_REORDERED, "get", return_value=on
        )

    def setUp(self):
        torch.manual_seed(0)
        env = mock.patch.dict(os.environ, {"SGLANG_ROCM_BF16_SMALLM_GFX942": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_default_on_mi300x_only(self):
        self.addCleanup(B._is_mi300x.cache_clear)
        switch = "SGLANG_ROCM_BF16_SMALLM_GFX942"
        for (n, k), fast in B.REORDERED.items():
            w = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
            layer, x = _layer(w), _x(1, k, "randn")
            method = unquant.UnquantizedLinearMethod()
            for card, value, on in (
                ("AMD Instinct MI300X", None, True),
                ("AMD Instinct MI300X VF", None, True),
                ("AMD Instinct MI325X", None, False),
                ("AMD Instinct MI325X", "1", True),
                ("AMD Instinct MI300X", "0", False),
            ):
                env = (
                    {}
                    if value is None
                    else {switch: value, f"{switch}_REORDERED": value}
                )
                B._is_mi300x.cache_clear()
                with (
                    mock.patch.dict(os.environ, env),
                    mock.patch.object(torch.cuda, "get_device_name", return_value=card),
                    mock.patch.object(B.HipKernel, "launch", autospec=True) as launch,
                ):
                    if value is None:
                        os.environ.pop(switch, None)
                        os.environ.pop(f"{switch}_REORDERED", None)
                    method.process_weights_after_loading(layer)
                    method.apply(layer, x)
                    self.assertEqual(launch.call_count, int(on), (n, k, card, value))
                    if on:
                        kernel = launch.call_args.args[0]
                        self.assertIs(kernel, B._fns[(x.device.index, fast[0])])

    def test_bit_identical_to_default(self):
        for (n, k), table in B.SHAPES.items():
            w = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
            for m in range(1, len(table) + 2):
                for kind in ("randn", "range"):
                    x = _x(m, k, kind)
                    with self._reordered(False):
                        out = B.try_bf16_smallm_linear(x, w)
                    if m > len(table):
                        self.assertIsNone(out, f"{n=} {k=} {m=}")
                        continue
                    self.assertTrue(
                        torch.equal(out, F.linear(x, w)), f"{n=} {k=} {m=} {kind}"
                    )

    def test_reordered_error_not_larger(self):
        for (n, k), fast in B.REORDERED.items():
            table = B.SHAPES.get((n, k), fast)
            w = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
            if (n, k) not in B.SHAPES:
                with self._reordered(False):
                    self.assertIsNone(B.try_bf16_smallm_linear(_x(1, k, "randn"), w))
            for m in range(1, len(table) + 2):
                for kind in ("randn", "range"):
                    x = _x(m, k, kind)
                    with self._reordered(True):
                        out = B.try_bf16_smallm_linear(x, w)
                    if m > len(table):
                        self.assertIsNone(out, f"{n=} {k=} {m=}")
                        continue
                    ref = F.linear(x, w)
                    if m > len(fast):
                        self.assertTrue(torch.equal(out, ref), f"{n=} {k=} {m=}")
                        continue
                    exact = x.double() @ w.double().t()
                    for err, slack in (
                        (lambda y: (y.double() - exact).norm(), 1.000001),
                        (lambda y: (y.double() - exact).abs().mean(), 1.000001),
                        (lambda y: (y.double() - exact).abs().max(), 1.0),
                    ):
                        self.assertLessEqual(
                            err(out), err(ref) * slack, f"{n=} {k=} {m=} {kind}"
                        )

    def test_layer_takes_kernel(self):
        layer = _layer((torch.randn(4096, 2048, device="cuda") * 0.02).bfloat16())
        method = unquant.UnquantizedLinearMethod()
        method.process_weights_after_loading(layer)
        x = _x(4, 2048, "randn")
        with mock.patch.object(
            B, "try_bf16_smallm_linear", wraps=B.try_bf16_smallm_linear
        ) as hook:
            out = method.apply(layer, x)
            self.assertEqual(hook.call_count, 1)
            method.apply(layer, _x(10, 2048, "randn"))
            other = _layer(torch.zeros(4096, 512, device="cuda").bfloat16())
            method.process_weights_after_loading(other)
            method.apply(other, _x(1, 512, "randn"))
            self.assertEqual(hook.call_count, 1)
        self.assertTrue(torch.equal(out, F.linear(x, layer.weight)))

    def test_graph_on_side_stream(self):
        w = (torch.randn(4096, 2048, device="cuda") * 0.02).bfloat16()
        stream = torch.cuda.Stream()
        for m in (1, 6, 9):
            x = _x(m, 2048, "randn")
            graph = torch.cuda.CUDAGraph()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                ref = B.try_bf16_smallm_linear(x, w)
                with torch.cuda.graph(graph, stream=stream):
                    out = B.try_bf16_smallm_linear(x, w)
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, ref), m)

    def test_fallback(self):
        w = (torch.randn(4096, 2048, device="cuda") * 0.02).bfloat16()
        x = _x(4, 2048, "randn")
        unaligned = torch.randn(4, 2048 + 8, device="cuda").bfloat16()[:, 8:]
        for bad_x, bad_w in (
            (x.half(), w.half()),
            (unaligned, w),
            (torch.randn(4, 4096, device="cuda").bfloat16()[:, ::2], w),
            (x.view(1, 4, 2048), w),
            (_x(4, 4096, "randn"), torch.zeros(4096, 4096, device="cuda").bfloat16()),
            (x, w.t().contiguous().t()),
            (x.cpu(), w),
            (x, w.cpu()),
            (x.cpu(), w.cpu()),
        ):
            self.assertIsNone(B.try_bf16_smallm_linear(bad_x, bad_w))
        with mock.patch.object(
            B.envs.SGLANG_ROCM_BF16_SMALLM_GFX942, "get", return_value=False
        ):
            self.assertIsNone(B.try_bf16_smallm_linear(x, w))


if __name__ == "__main__":
    unittest.main()
