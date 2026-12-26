import types
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.gemm import lmhead_gfx942 as L
from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.layers import logits_processor
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")


def _x(m, k, kind):
    if kind == "randn":
        return torch.randn(m, k, device="cuda").bfloat16()
    e = torch.randint(-10, 11, (m, k), device="cuda").float()
    return (torch.randn(m, k, device="cuda") * torch.exp2(e)).bfloat16()


def _w(n, k):
    return (torch.randn(n, k, device="cuda") * 0.02).bfloat16()


def _lm_head(w):
    head = torch.nn.Module()
    head.register_parameter("weight", torch.nn.Parameter(w, requires_grad=False))
    head.quant_method = None
    return head


def _compute(head, x, out=None):
    owner = types.SimpleNamespace(
        use_fp32_lm_head=False,
        use_fp32_lm_head_output=False,
        rl_on_policy_target=None,
    )
    return logits_processor.LogitsProcessor._compute_lm_head(owner, x, head, out=out)


@unittest.skipUnless(
    torch.version.hip
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"),
    "gfx942 (MI300X / MI325X) only",
)
class TestLmHeadGfx942(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_bit_identical_to_default(self):
        for (n, k), table in L.SHAPES.items():
            w = _w(n, k)
            for m in sorted({*range(1, 18), *table, max(table) + 1}):
                for kind in ("randn", "range"):
                    x = _x(m, k, kind)
                    ref = torch.matmul(x, w.T)
                    out = L.try_lmhead_linear(x, w)
                    if m not in table:
                        self.assertIsNone(out, f"{n=} {k=} {m=}")
                        continue
                    self.assertTrue(torch.equal(out, ref), f"{n=} {k=} {m=} {kind}")
                    buf = torch.empty_like(ref)
                    self.assertIs(L.try_lmhead_linear(x, w, buf), buf)
                    self.assertTrue(torch.equal(buf, ref), f"{n=} {k=} {m=} {kind}")
            del w
            torch.cuda.empty_cache()

    def test_lm_head_takes_kernel(self):
        head = _lm_head(_w(38720, 4096))
        x = _x(4, 4096, "randn")
        ref = torch.matmul(x, head.weight.T)
        buf = torch.empty_like(ref)
        with mock.patch.object(
            L, "try_lmhead_linear", wraps=L.try_lmhead_linear
        ) as hook:
            self.assertTrue(torch.equal(_compute(head, x), ref))
            self.assertIs(_compute(head, x, buf), buf)
            self.assertEqual(hook.call_count, 2)
        self.assertTrue(torch.equal(buf, ref))
        self.assertIsNotNone(L.try_lmhead_linear(x, head.weight))
        with mock.patch.object(
            L.envs.SGLANG_ROCM_LMHEAD_GFX942, "get", return_value=False
        ):
            self.assertTrue(torch.equal(_compute(head, x), ref))

    def test_batch_invariant_mode(self):
        for (n, k), table in L.SHAPES.items():
            head = _lm_head(_w(n, k))
            x = _x(max(table) + 1, k, "randn")
            with set_batch_invariant_mode(True):
                full = _compute(head, x)
                for m in table:
                    self.assertIsNone(L.try_lmhead_linear(x[:m], head.weight))
                    buf = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
                    for got in (_compute(head, x[:m]), _compute(head, x[:m], buf)):
                        self.assertTrue(torch.equal(got, full[:m]), f"{n=} {k=} {m=}")
            m = min(table)
            self.assertIsNotNone(L.try_lmhead_linear(x[:m], head.weight))
            del head, full
            torch.cuda.empty_cache()

    def test_fallback(self):
        w = _w(38720, 4096)
        x = _x(4, 4096, "randn")
        self.assertIsNotNone(L.try_lmhead_linear(x, w))
        unaligned = (
            torch.randn(4 * 4096 + 1, device="cuda").bfloat16()[1:].view(4, 4096)
        )
        for bad_x, bad_w in (
            (x.half(), w.half()),
            (unaligned, w),
            (torch.randn(4, 8192, device="cuda").bfloat16()[:, ::2], w),
            (x.view(1, 4, 4096), w),
            (_x(4, 7168, "randn"), w),
            (x, w.t().contiguous().t()),
        ):
            self.assertIsNone(L.try_lmhead_linear(bad_x, bad_w))
        ref = torch.matmul(x, w.T)
        for bad_out in (
            torch.empty_like(ref).float(),
            torch.empty(4, 38721, device="cuda").bfloat16(),
            torch.empty(38720, 4, device="cuda").bfloat16().t(),
        ):
            self.assertIsNone(L.try_lmhead_linear(x, w, bad_out))
        with mock.patch.object(
            L.envs.SGLANG_ROCM_LMHEAD_GFX942, "get", return_value=False
        ):
            self.assertIsNone(L.try_lmhead_linear(x, w))


if __name__ == "__main__":
    unittest.main()
