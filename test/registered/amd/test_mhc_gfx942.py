import os
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

H, HC, MIX = 4096, 4, 24
RMS, HCE, IT, PM = 1e-5, 1e-6, 20, 2.0
DIST = ((1.0, 1.0), (0.05, 4.0), (8.0, 0.3))
OFF = {
    "SGLANG_ROCM_MHC_POST_PRE_GFX942": "0",
    "SGLANG_ROCM_MHC_PRE_NORM_GFX942": "0",
}


def _gfx942():
    return (
        torch.version.hip is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942")
    )


@unittest.skipUnless(_gfx942(), "gfx942 (MI300X / MI325X) only")
class TestMhcGfx942(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from aiter.ops import mhc as aiter_mhc

        from sglang.kernels.ops.layernorm import mhc_gfx942

        cls.A, cls.M = aiter_mhc, mhc_gfx942
        cls.assertTrue(cls, mhc_gfx942.install())
        g = cls.g = torch.Generator(device="cuda").manual_seed(0)
        cls.fn = (torch.randn(MIX, HC * H, device="cuda", generator=g) * 0.02).float()
        cls.scale = torch.tensor([0.5, 0.5, 0.5], device="cuda")
        cls.base = (torch.randn(MIX, device="cuda", generator=g) * 0.1).float()
        cls.nw = (1 + torch.randn(H, device="cuda", generator=g) * 0.1).bfloat16()

    def _inputs(self, m, sx, sr):
        g = self.g
        return (
            (torch.randn(m, H, device="cuda", generator=g) * sx).bfloat16(),
            (torch.randn(m, HC, H, device="cuda", generator=g) * sr).bfloat16(),
            (torch.rand(m, HC, device="cuda", generator=g) * 2).float(),
            torch.rand(m, HC, HC, device="cuda", generator=g).float(),
        )

    def _post_pre(self, x, res, post, comb, fn=None, nw="w"):
        return self.M.mhc_fused_post_pre(
            x,
            res,
            post,
            comb,
            self.fn if fn is None else fn,
            self.scale,
            self.base,
            RMS,
            HCE,
            HCE,
            PM,
            IT,
            self.nw if nw == "w" else nw,
            RMS,
        )

    def _pre(self, res):
        return self.A.mhc_pre(
            res,
            self.fn,
            self.scale,
            self.base,
            RMS,
            HCE,
            HCE,
            PM,
            IT,
            norm_weight=self.nw,
            norm_eps=RMS,
        )

    def _on_off(self, f, *args):
        with mock.patch.object(self.M, "_launch", wraps=self.M._launch) as launch:
            on = f(*args)
            torch.cuda.synchronize()
        with mock.patch.dict(os.environ, OFF):
            off = f(*args)
            torch.cuda.synchronize()
        names = {
            id(self.M._kernel("post_pre.co", "glm_mhc_seamb_fpp_gfx942")): "post_pre",
            id(self.M._kernel("pre_norm.co", "glm_mhc_bigfuse_gfx942")): "pre_norm",
        }
        return on, off, [names[id(c.args[0])] for c in launch.call_args_list]

    def _assert_equal(self, on, off, msg):
        self.assertEqual(len(on), len(off))
        for i, (a, b) in enumerate(zip(on, off)):
            self.assertTrue(torch.equal(a, b), f"{msg} output {i}")

    def test_post_pre_bit_identical(self):
        for m in range(1, 17):
            for sx, sr in DIST:
                on, off, n = self._on_off(self._post_pre, *self._inputs(m, sx, sr))
                self.assertEqual(n, ["post_pre", "pre_norm"], f"{m=}")
                self._assert_equal(on, off, f"{m=} {sx=} {sr=}")

    def test_pre_norm_bit_identical(self):
        for m in (1, 2, 3, 4, 8, 16, 17, 32, 48, 64):
            for _, sr in DIST:
                res = self._inputs(m, 1.0, sr)[1]
                on, off, n = self._on_off(self._pre, res)
                self.assertEqual(n, ["pre_norm"], f"{m=}")
                self._assert_equal(on, off, f"{m=} {sr=}")

    def test_fallback(self):
        on, off, n = self._on_off(self._post_pre, *self._inputs(17, 1.0, 1.0))
        self.assertEqual(n, ["pre_norm"])
        self._assert_equal(on, off, "m=17")
        on, off, n = self._on_off(self._pre, self._inputs(65, 1.0, 1.0)[1])
        self.assertEqual(n, [])
        self._assert_equal(on, off, "m=65")
        x, res, post, comb = self._inputs(4, 1.0, 1.0)
        ok = self.M.post_pre_supported
        self.assertTrue(ok(x, res, post, comb, self.fn, self.nw))
        res_t = res.transpose(1, 2).contiguous().transpose(1, 2)
        for args in (
            (x, res, post, comb, self.fn.t().contiguous().t(), self.nw),
            (x, res, post, comb, self.fn, None),
            (x.half(), res, post, comb, self.fn, self.nw),
            (x, res_t, post, comb, self.fn, self.nw),
            (x[:, :2048], res[:, :, :2048], post, comb, self.fn, self.nw),
        ):
            self.assertFalse(ok(*args))
        with mock.patch.dict(os.environ, OFF):
            self.assertFalse(ok(x, res, post, comb, self.fn, self.nw))


if __name__ == "__main__":
    unittest.main()
