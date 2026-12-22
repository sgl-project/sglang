"""Keep automatic B200 projection dispatch inside the validated TP8 envelope."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.communication import muse_spark_all_gather as gather
from sglang.srt.distributed.device_communicators.symm_workspace import (
    WorkspaceLease,
)
from sglang.srt.layers.communication import muse_spark_gemm_ag
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, stage="base-a", runner_config="cpu")


class TestMuseSparkProjectionSupport(CustomTestCase):
    def setUp(self):
        self.comm = Mock(spec=WorkspaceLease)
        self.comm.world_size = 8
        self.comm.has_multicast = True
        self.comm.request = SimpleNamespace(push_slot_bytes=512 * 8192 * 2)

    def supported(
        self, m=16, n=4096, capability=(10, 0), *, x=None, weight=None, pooler=False
    ):
        x = torch.empty(m, 64, dtype=torch.bfloat16) if x is None else x
        weight = torch.empty(n, 64, dtype=torch.bfloat16) if weight is None else weight
        with (
            patch.object(torch.cuda, "get_device_capability", return_value=capability),
            patch.object(gather, "current_arch") as arch,
        ):
            arch.return_value.is_sm.side_effect = lambda *sm: sm == capability
            return gather.gemm_ag_supported(self.comm, x, weight, pooler=pooler)

    def test_b200_tp8_token_and_output_boundaries(self):
        for n in (4096, 8192):
            for m in (9, 16, 128):
                with self.subTest(m=m, n=n):
                    self.assertTrue(self.supported(m, n))
            self.assertFalse(self.supported(129, n))
        self.assertFalse(self.supported(16, 2048))
        self.assertFalse(self.supported(0))

    def test_existing_hardware_and_small_projection_paths(self):
        for capability in ((10, 0), (10, 3), (10, 7)):
            for tp, cap in ((4, gather.TP4_MAX_TOKENS), (8, gather.MAX_TOKENS)):
                self.comm.world_size = tp
                self.assertTrue(self.supported(cap, capability=capability, pooler=True))
                self.assertFalse(
                    self.supported(cap + 1, capability=capability, pooler=True)
                )
        # The unpooler keeps SM103 up to MAX_TOKENS and B200 TP8 up to B200_PROJECTION_MAX_TOKENS.
        for tp in (4, 8):
            self.comm.world_size = tp
            self.assertTrue(self.supported(gather.MAX_TOKENS, capability=(10, 3)))
            self.assertFalse(self.supported(gather.MAX_TOKENS + 1, capability=(10, 3)))
            self.assertFalse(self.supported(9, capability=(10, 7)))
        for tp in (2, 4):
            self.comm.world_size = tp
            self.assertFalse(self.supported(9))
            self.assertTrue(self.supported(8))
        self.comm.world_size = 8
        for capability in ((10, 1), (12, 0)):  # SM90 has its own Hopper path
            self.assertFalse(self.supported(9, capability=capability))
            self.assertFalse(self.supported(9, capability=capability, pooler=True))

    def test_ag_norm_quant_arch_width_and_availability(self):
        def supported(n, capability=(10, 7), available=True):
            with (
                patch.object(muse_spark_gemm_ag, "current_arch") as arch,
                patch.object(
                    muse_spark_gemm_ag, "_norm_quant_available", return_value=available
                ),
            ):
                arch.return_value.is_sm.side_effect = lambda *sm: sm == capability
                return muse_spark_gemm_ag.gemm_ag_norm_fp4_quant_supported(n)

        for capability in ((10, 0), (10, 3), (10, 7)):
            for n in (1024, 4096, 8192):
                self.assertTrue(supported(n, capability))
        for n in (512, 1536, 9216):
            self.assertFalse(supported(n))
        for capability in ((10, 1), (12, 0), (9, 0)):
            self.assertFalse(supported(4096, capability))
        self.assertFalse(supported(4096, available=False))

    def test_dtype_shape_and_layout_fallbacks(self):
        self.assertFalse(self.supported(x=torch.empty(16, 64, dtype=torch.float16)))
        self.assertFalse(self.supported(weight=torch.empty(4096, 64)))
        self.assertFalse(self.supported(x=torch.empty(1, 16, 64, dtype=torch.bfloat16)))
        self.assertFalse(
            self.supported(weight=torch.empty(4096, 32, dtype=torch.bfloat16))
        )
        weight = torch.empty(64, 4096, dtype=torch.bfloat16).T
        self.assertFalse(self.supported(weight=weight))

    def test_communicator_and_workspace_fallbacks(self):
        with patch.object(self, "comm", None):
            self.assertFalse(self.supported())
        with patch.object(self.comm, "has_multicast", False):
            self.assertFalse(self.supported())
        with patch.object(self.comm, "world_size", 1):
            self.assertFalse(self.supported())
        with patch.object(self.comm.request, "push_slot_bytes", 16 * 4096 * 2 - 1):
            self.assertFalse(self.supported())

    def test_all_gather_bounds_and_fallbacks(self):
        def supported(m=16, n=8192):
            return gather.all_gather_supported(self.comm, m, n)

        for m in (1, gather.MAX_TOKENS):
            self.assertTrue(supported(m))
        self.assertFalse(supported(0))
        self.assertFalse(supported(gather.MAX_TOKENS + 1))
        self.assertFalse(supported(n=8 * 8 * 3 + 8))  # not a multiple of world * vec
        self.assertFalse(gather.all_gather_supported(None, 16, 8192))
        with patch.object(self.comm, "has_multicast", False):
            self.assertFalse(supported())
        with patch.object(self.comm, "world_size", 1):
            self.assertFalse(supported())
        with patch.object(self.comm.request, "push_slot_bytes", 16 * 8192 * 2 - 1):
            self.assertFalse(supported())


if __name__ == "__main__":
    unittest.main()
