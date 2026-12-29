"""CPU unit tests for sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc."""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc import post_torch, pre_with_stats
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class TestNpuDsv4Mhc(CustomTestCase):
    def test_dsv4_mhc_post_torch(self):
        gen = torch.Generator().manual_seed(0)
        batch, streams, hidden = 3, 4, 8
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                x = torch.randn(batch, hidden, generator=gen).to(dtype)
                residual = torch.randn(batch, streams, hidden, generator=gen).to(dtype)
                post_mix = torch.randn(batch, streams, generator=gen).to(dtype)
                comb = torch.randn(batch, streams, streams, generator=gen).to(dtype)

                out = post_torch(x, residual, post_mix, comb)
                expected = (
                    torch.bmm(comb.float().transpose(1, 2), residual.float())
                    + post_mix.float().unsqueeze(-1) * x.float().unsqueeze(1)
                ).to(dtype)
                self.assertEqual(out.dtype, dtype)
                self.assertEqual(tuple(out.shape), (batch, streams, hidden))
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_mega_mhc_requires_a_compatible_npu_provider(self):
        """The Ascend kernel rejects nonempty calls on 28-core cards."""
        from sglang.kernels.ops.layernorm import mhc_mega
        from sglang.srt.hardware_backend.npu import utils as npu_utils
        from sglang.srt.models import deepseek_v4_mhc as mhc

        cfg = SimpleNamespace(cp_prefill=False, mult=4, hidden=5120)
        lookup = mhc_mega.get_mega_mhc_kernel
        lookup.cache_clear()
        self.addCleanup(lookup.cache_clear)
        with (
            patch.object(mhc, "_is_npu", True),
            patch.object(
                mhc, "is_batch_invariant_mode_enabled", return_value=False
            ) as invariant,
            patch.object(npu_utils, "is_npu_arch35", return_value=True) as arch35,
            patch.object(
                torch,
                "get_device_module",
                return_value=SimpleNamespace(device=nullcontext),
            ),
            patch.object(mhc_mega, "import_module") as load,
        ):
            load.side_effect = ImportError("DeepGEMM not installed")
            self.assertFalse(mhc.can_use_mega_mhc(cfg, Mock(type="npu")))
            load.side_effect = None
            load.return_value = SimpleNamespace()
            self.assertFalse(mhc.can_use_mega_mhc(cfg, Mock(type="npu")))

            # A second probe on either device would exhaust this sequence.
            load.return_value = SimpleNamespace(
                mega_mhc=lambda: None, get_num_sms=Mock(side_effect=[28, 32])
            )
            small, large = Mock(type="npu"), Mock(type="npu")
            for _ in range(2):
                self.assertFalse(mhc.can_use_mega_mhc(cfg, small))
                self.assertTrue(mhc.can_use_mega_mhc(cfg, large))
            invariant.return_value = True
            self.assertFalse(mhc.can_use_mega_mhc(cfg, large))
            invariant.return_value = False
            arch35.return_value = False
            self.assertFalse(mhc.can_use_mega_mhc(cfg, large))

    def test_optional_tile_kernel_discovery(self):
        """A partial TileKernels install must leave the ordinary mHC path usable."""
        from sglang.srt.hardware_backend.npu.dsv4 import tile_kernels

        load = tile_kernels._load_tile_kernels_op
        self.addCleanup(load.cache_clear)
        for probe, module in (
            ([True, True, OSError("missing shared library")], None),
            ([True] * 3, ModuleNotFoundError("tile_kernels.mhc")),
            ([True] * 3, SimpleNamespace(expand_to_mhc_fwd=42)),
        ):
            with (
                self.subTest(probe=probe, module=module),
                patch.object(tile_kernels, "find_spec", side_effect=probe),
                patch.object(tile_kernels, "import_module", side_effect=[module]),
            ):
                load.cache_clear()
                self.assertIsNone(load("mhc", "expand_to_mhc_fwd"))

    def test_pre_uses_kernel_default_with_shifted_mix(self):
        """Pinning a backend by CANN version bypassed the fused pre-mix on 9.3."""
        hc = SimpleNamespace(
            cfg=SimpleNamespace(mult=4, sinkhorn_iters=20, eps=1e-6, rms_eps=1e-6),
            fn=torch.zeros(24, 32),
            scale=torch.ones(3),
            base=torch.zeros(24),
        )
        x = torch.arange(64, dtype=torch.bfloat16).reshape(2, 4, 8)
        pre = torch.full((2, 4), 0.25)
        post = torch.ones(2, 4)
        comb = torch.eye(4).expand(2, -1, -1)

        def kernel(rows, *args, pre_mix, return_pre, impl="auto"):
            self.assertEqual(impl, "auto")
            self.assertTrue(return_pre)
            mixed = (rows.float() * pre_mix.unsqueeze(-1)).sum(1).to(rows.dtype)
            return mixed, post, comb, pre

        modules = {
            "sgl_kernel_npu.operators.hyper_conn": SimpleNamespace(
                mhc_pre_dpskv4=kernel
            ),
            "sgl_kernel_npu.operators.utils.cann": SimpleNamespace(
                detect_cann_version=lambda: "9.3.0"
            ),
        }
        with patch.dict(sys.modules, modules):
            first, stats = pre_with_stats(hc, x, None)
            second, _ = pre_with_stats(hc, x, stats[0])
        torch.testing.assert_close(first, x[:, 0])
        torch.testing.assert_close(second, x.mean(dim=1))
        self.assertIs(stats[1], post)
        self.assertIs(stats[2], comb)


if __name__ == "__main__":
    unittest.main()
