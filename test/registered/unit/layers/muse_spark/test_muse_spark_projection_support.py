"""Keep Muse Spark projection and finalize AR dispatch inside validated TP sizes."""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.communication import muse_spark_all_gather as gather
from sglang.kernels.ops.communication import (
    muse_spark_all_gather_norm_residual as ag_norm,
)
from sglang.srt.distributed.device_communicators.symm_workspace import (
    WorkspaceLease,
)
from sglang.srt.layers.communication import muse_spark_gemm_ag
from sglang.srt.models import muse_spark
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=14, stage="base-a", runner_config="cpu")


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
        self.comm.world_size = 16
        self.assertTrue(
            self.supported(gather.MAX_TOKENS, capability=(10, 3), pooler=True)
        )
        for capability in ((10, 0), (10, 7)):
            self.assertFalse(self.supported(9, capability=capability, pooler=True))
        # The unpooler covers SM103 (TP4/8/16), SM107 TP8 up to MAX_TOKENS, and B200 TP8 up to B200_PROJECTION_MAX_TOKENS.
        for tp in (4, 8, 16):
            self.comm.world_size = tp
            self.assertTrue(self.supported(gather.MAX_TOKENS, capability=(10, 3)))
            self.assertFalse(self.supported(gather.MAX_TOKENS + 1, capability=(10, 3)))
            if tp == 8:
                for n in (4096, 8192):
                    self.assertTrue(
                        self.supported(gather.MAX_TOKENS, n, capability=(10, 7))
                    )
                    self.assertFalse(
                        self.supported(gather.MAX_TOKENS + 1, n, capability=(10, 7))
                    )
            else:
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


class TestMuseSparkTpGates(CustomTestCase):
    def gathers(self, tp, capability, sliced=False):
        with (
            patch.object(
                muse_spark.torch.cuda, "get_device_capability", return_value=capability
            ),
            patch.object(muse_spark.glue, "sliced_projection_gpu", return_value=sliced),
        ):
            return muse_spark._gathers_projection(tp)

    def test_gathers_projection(self):
        for tp, expected in ((1, False), (2, False), (4, True), (8, True), (16, True)):
            self.assertEqual(self.gathers(tp, (10, 3), sliced=True), expected)
        for capability in ((10, 0), (10, 7)):
            for tp, expected in ((2, False), (4, True), (8, True), (16, False)):
                self.assertEqual(self.gathers(tp, capability), expected)
        for tp, expected in ((2, False), (4, True), (8, True), (16, False)):
            self.assertEqual(self.gathers(tp, (9, 0), sliced=True), expected)
        self.assertFalse(self.gathers(8, (9, 0)))

    def test_finalize_all_reduce_eligible(self):
        def eligible(tp=8, ep=8, dp=False, capability=(10, 3)):
            return muse_spark._finalize_all_reduce_eligible(
                tp_size=tp, moe_ep_size=ep, dp_attention=dp, capability=capability
            )

        for tp, expected in ((1, False), (2, False), (4, True), (8, True), (16, True)):
            self.assertEqual(eligible(tp=tp, ep=tp), expected)
        self.assertFalse(eligible(ep=1))
        self.assertFalse(eligible(dp=True))
        self.assertFalse(eligible(capability=(9, 0)))
        self.assertTrue(eligible(capability=(10, 0)))
        self.assertFalse(eligible(tp=16, ep=16, capability=(10, 0)))

    def test_fused_norm_quant_tp_sizes(self):
        moe = SimpleNamespace(
            nvfp4_checkpoint=True,
            pre_expert_norm=object(),
            experts=SimpleNamespace(
                use_marlin=False,
                quant_config=SimpleNamespace(use_per_token_activation=False),
                _pre_norm_weight=Mock(return_value="weight"),
            ),
            pre_expert_proj=SimpleNamespace(weight=torch.empty(8192, 1)),
        )
        with patch.object(
            muse_spark, "gemm_ag_norm_fp4_quant_supported", return_value=True
        ):
            for tp, expected in ((4, True), (8, True), (16, False)):
                moe.tp_size = tp
                self.assertEqual(
                    muse_spark.MuseSpark1xMoE._fuse_ag_norm_quant(moe), expected
                )

    def test_projection_slot_tp_worlds(self):
        for tp, reserved in ((1, False), (2, False), (4, True), (16, True)):
            parallel = SimpleNamespace(
                tp_size=tp, tp_group=SimpleNamespace(cpu_group=None, device=None)
            )
            with (
                patch.object(muse_spark_gemm_ag, "_PROJECTION_SLOT_BYTES", 0),
                patch.object(muse_spark_gemm_ag, "_LEASE", None),
                patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
                patch(
                    "sglang.srt.distributed.device_communicators.symm_workspace."
                    "is_multicast_supported",
                    return_value=True,
                ),
            ):
                muse_spark_gemm_ag.reserve_projection_workspace(8192)
                # 512 gathered rows of 8192 BF16 values.
                self.assertEqual(
                    muse_spark_gemm_ag._PROJECTION_SLOT_BYTES,
                    (8 << 20) if reserved else 0,
                    f"tp={tp}",
                )


class TestMuseSparkPublishedSlice(CustomTestCase):
    def test_publish_plane_reads_the_phase_from_the_epoch_high_half(self):
        """The kernel's EpochCounter keeps the phase in bit 0 of the high 32-bit half
        of a little-endian int64; a producer publishing early must read that word."""
        epoch = torch.tensor([(5 << 32) | 3], dtype=torch.int64)
        slot_bytes = 384 * 4096 * 2
        lease = SimpleNamespace(
            rank=3,
            world_size=8,
            data=SimpleNamespace(
                push_mc=0x7F0000000000,
                push_slots=[torch.empty(2, slot_bytes, dtype=torch.uint8)] * 8,
            ),
            control=SimpleNamespace(epoch=epoch),
        )
        plane = ag_norm.publish_plane(lease)
        word = ctypes.c_uint32.from_address(plane.phase_word_ptr).value
        self.assertEqual(word & 1, 1)
        self.assertEqual(plane.half_bytes, slot_bytes * 8)
        self.assertEqual((plane.multicast_ptr, plane.rank), (0x7F0000000000, 3))
        lease.data.push_mc = None
        self.assertIsNone(ag_norm.publish_plane(lease))

    def test_published_slice_rejects_cluster_launches(self):
        """A published slot is filled per row by one CTA; a cluster launch would read
        rows its CTA never waited for, so it must fail before any launch."""
        stream = torch.empty(32, 4096)
        local = torch.empty(32, 512, dtype=torch.bfloat16)
        comm = Mock(spec=WorkspaceLease)
        with (
            patch.object(ag_norm, "_jit_module") as module,
            patch.object(
                ag_norm,
                "all_gather_norm_residual_launch_config",
                return_value=(2, 256, True),
            ),
        ):
            for early in (False, True):
                with self.subTest(early=early):
                    with self.assertRaises(ValueError):
                        ag_norm.all_gather_norm_residual_published(
                            comm, local, stream, 1e-6, 1e-6, early=early
                        )
                    with self.assertRaises(ValueError):
                        ag_norm.prepare_all_gather_norm_residual_published(
                            comm, 32, 4096, early=early
                        )
            module.assert_not_called()

    def test_published_slice_launches_like_the_pushing_kernel(self):
        """The published variant must launch the CTA width the pushing kernel uses for
        the same rows (the gathered bytes and the norm reduction depend on it)."""
        stream = torch.empty(128, 8192)
        local = torch.empty(128, 1024, dtype=torch.bfloat16)
        comm = Mock(spec=WorkspaceLease)
        comm.world_size = 8
        config = (1, 1024, True)
        with (
            patch.object(ag_norm, "_jit_module") as module,
            patch.object(
                ag_norm, "all_gather_norm_residual_launch_config", return_value=config
            ),
        ):
            for early, value in ((False, 1), (True, 2)):
                module.reset_mock()
                ag_norm.all_gather_norm_residual_published(
                    comm, local, stream, 1e-6, 1e-6, early=early
                )
                ag_norm.all_gather_norm_residual(comm, local, stream, 1e-6, 1e-6)
                published, pushing = module.call_args_list
                self.assertEqual(published.args[:6], pushing.args)
                self.assertEqual(published.args[2], config)
                self.assertEqual(published.args[6], value)


if __name__ == "__main__":
    unittest.main()
