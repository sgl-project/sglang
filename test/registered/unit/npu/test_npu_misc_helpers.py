"""Unit tests for torch_npu_patch_utils and mla_preprocess env gate."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.layernorm import mhc
from sglang.srt.hardware_backend.npu.attention import mla_preprocess as mp
from sglang.srt.utils.torch_npu_patch_utils import apply_torch_npu_patches
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class TestNpuMhcDetach(CustomTestCase):
    def _make_inputs(self, req_grad: bool = True):
        x = torch.zeros(2, 4, 8)
        fn = torch.nn.Parameter(torch.zeros(24, 32), requires_grad=req_grad)
        scale = torch.nn.Parameter(torch.zeros(3), requires_grad=req_grad)
        base = torch.nn.Parameter(torch.zeros(24), requires_grad=req_grad)
        return x, fn, scale, base

    def test_hc_pre_detaches_in_inference_and_no_grad(self):
        captured = []

        def fake_mhc_pre_sinkhorn(x, phi, alpha, bias, **_kw):
            captured.append(
                (
                    x.requires_grad,
                    phi.requires_grad,
                    alpha.requires_grad,
                    bias.requires_grad,
                )
            )
            return torch.zeros(2, 8), torch.zeros(2, 4), torch.zeros(2, 16)

        fake_mod = SimpleNamespace(
            mhc_pre_sinkhorn=fake_mhc_pre_sinkhorn,
            mhc_pre_dpskv4=MagicMock(),
            mhc_post=MagicMock(),
        )
        x, fn, scale, base = self._make_inputs(req_grad=True)
        with (
            patch.object(mhc, "is_npu", return_value=True),
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu": SimpleNamespace(),
                    "sgl_kernel_npu.operators": SimpleNamespace(hyper_conn=fake_mod),
                    "sgl_kernel_npu.operators.hyper_conn": fake_mod,
                },
            ),
        ):
            with torch.inference_mode():
                mhc.hc_pre(x.view(2, 32), fn, scale, base, 4, 1e-6, 1e-6, 20)
            with torch.no_grad():
                mhc.hc_pre(x.view(2, 32), fn, scale, base, 4, 1e-6, 1e-6, 20)
            with torch.enable_grad():
                mhc.hc_pre(x.view(2, 32), fn, scale, base, 4, 1e-6, 1e-6, 20)

        self.assertEqual(
            captured,
            [
                (False, False, False, False),
                (False, False, False, False),
                (False, True, True, True),
            ],
        )

    def test_npu_hc_pre_and_post_detach_in_inference(self):
        pre_captured = []
        post_captured = []

        def fake_mhc_pre_dpskv4(x, fn, scale, base, *_args):
            pre_captured.append(
                (
                    x.requires_grad,
                    fn.requires_grad,
                    scale.requires_grad,
                    base.requires_grad,
                )
            )
            return torch.zeros(2, 8), torch.zeros(2, 4), torch.zeros(2, 4, 4)

        def fake_mhc_post(residual, comb, x, post):
            post_captured.append(
                (
                    residual.requires_grad,
                    comb.requires_grad,
                    x.requires_grad,
                    post.requires_grad,
                )
            )
            return residual

        fake_mod = SimpleNamespace(
            mhc_pre_sinkhorn=MagicMock(),
            mhc_pre_dpskv4=fake_mhc_pre_dpskv4,
            mhc_post=fake_mhc_post,
        )
        x, fn, scale, base = self._make_inputs(req_grad=True)
        h_post = torch.nn.Parameter(torch.zeros(2, 4, 1), requires_grad=True)
        h_res = torch.nn.Parameter(torch.zeros(2, 4, 4), requires_grad=True)
        with (
            patch.object(mhc, "is_npu", return_value=True),
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu": SimpleNamespace(),
                    "sgl_kernel_npu.operators": SimpleNamespace(hyper_conn=fake_mod),
                    "sgl_kernel_npu.operators.hyper_conn": fake_mod,
                },
            ),
            torch.inference_mode(),
        ):
            mhc.npu_hc_pre(x, fn, scale, base, 4, 20, 1e-6, 1e-6)
            mhc._mhc_post_dispatch(torch.zeros(2, 8), x, h_post, h_res)

        self.assertEqual(pre_captured, [(False, False, False, False)])
        self.assertEqual(post_captured, [(False, False, False, False)])


class TestApplyTorchNpuPatches(CustomTestCase):
    def test_prefers_apply_patches(self):
        module = SimpleNamespace(
            _apply_patches=MagicMock(), _apply_all_patches=MagicMock()
        )
        apply_torch_npu_patches(module, ["p"])
        module._apply_patches.assert_called_once_with(["p"])
        module._apply_all_patches.assert_not_called()

    def test_falls_back_to_monkey_patches(self):
        # Newer torch_npu exposes the replacement-list API under
        # _init.patches.monkey_patches; _apply_all_patches cannot take a list.
        apply_patches = MagicMock()
        module = SimpleNamespace(
            _init=SimpleNamespace(
                patches=SimpleNamespace(
                    monkey_patches=SimpleNamespace(_apply_patches=apply_patches)
                )
            )
        )
        apply_torch_npu_patches(module, ["p"])
        apply_patches.assert_called_once_with(["p"])

    def test_missing_api_raises(self):
        with self.assertRaises(AttributeError):
            apply_torch_npu_patches(SimpleNamespace(), ["p"])


class TestIsMlaPreprocessEnabled(CustomTestCase):
    def setUp(self):
        mp.is_mla_preprocess_enabled.cache_clear()

    def tearDown(self):
        mp.is_mla_preprocess_enabled.cache_clear()

    def test_enabled(self):
        with patch.object(mp, "get_bool_env_var", return_value=True) as getter:
            self.assertTrue(mp.is_mla_preprocess_enabled())
        getter.assert_called_once()

    def test_disabled(self):
        with patch.object(mp, "get_bool_env_var", return_value=False):
            self.assertFalse(mp.is_mla_preprocess_enabled())


if __name__ == "__main__":
    unittest.main()
