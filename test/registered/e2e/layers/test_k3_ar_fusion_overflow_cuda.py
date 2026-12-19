"""CUDA regression tests for Kimi-K3 SymmBuffer prefill overflow fallback (#46447)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.communication import k3_ar_fusion, k3_sp_collective
from sglang.srt.layers.communication.k3_moe_front_partials import MoeFrontPartials
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestK3ArFusionOverflowCuda(CustomTestCase):
    def setUp(self):
        self._saved_bufs = list(k3_ar_fusion._BUFS)
        k3_ar_fusion._BUFS.clear()

    def tearDown(self):
        k3_ar_fusion._BUFS[:] = self._saved_bufs

    def _make_cuda_symm_buffer(
        self, name: str, width: int, max_rows: int
    ) -> k3_ar_fusion.SymmBuffer:
        region = torch.empty((max_rows, width), dtype=torch.bfloat16, device="cuda")
        rec = k3_ar_fusion._Buffer(
            region=region,
            base=int(region.data_ptr()),
            mc_base=int(region.data_ptr()) + 0x100000000,
            max_rows=max_rows,
            width=width,
        )
        k3_ar_fusion._BUFS.append(rec)
        sb = k3_ar_fusion.SymmBuffer(
            name=name, width=width, group_name="tp", fallback=False
        )
        sb._mapped = True
        sb._buf = rec
        return sb

    def test_exact_dp_prefill_overflow_shapes_on_cuda(self):
        """Reproduces #46447 shapes (13848 & 13872 rows vs 8192-row buffer, width 10752)
        and verifies in-bounds fast path (4096 rows) still uses the symmetric buffer."""
        sb = self._make_cuda_symm_buffer("moe_latent_shared", 10752, max_rows=8192)
        fake_parallel = SimpleNamespace(
            tp_group=SimpleNamespace(world_size=8, all_reduce=lambda t: t * 2)
        )
        fake_state = k3_ar_fusion._State(
            lease=SimpleNamespace(
                request=SimpleNamespace(push_slot_bytes=2 * 1024 * 1024),
                rank=0,
                world_size=8,
            ),
            group_name="tp",
        )

        with (
            patch.object(k3_ar_fusion, "_max_buffer_rows", return_value=8192),
            patch.object(k3_ar_fusion, "enabled", return_value=True),
            patch.object(k3_ar_fusion, "_get_state", return_value=fake_state),
            patch.object(k3_ar_fusion, "request_buffer", return_value=sb),
            patch.object(k3_sp_collective, "request_partial", return_value=sb),
            patch(
                "sglang.srt.layers.communication.k3_moe_front_partials.get_parallel",
                return_value=fake_parallel,
            ),
            patch(
                "sglang.srt.layers.communication.k3_moe_front_partials.is_allocation_symmetric",
                return_value=False,
            ),
            patch(
                "sglang.srt.distributed.communication_op.get_tp_group",
                return_value=fake_parallel.tp_group,
            ),
        ):
            partials = MoeFrontPartials(latent_size=3584, hidden_size=7168)

            # Fast path (<= 8192 rows) stays on the persistent SymmBuffer.
            fast_flat = partials.flat(
                torch.empty((4096, 7168), dtype=torch.bfloat16, device="cuda")
            )
            self.assertEqual(fast_flat.numel(), 4096 * 10752)
            self.assertIsNotNone(k3_ar_fusion.find_mc_ptr(fast_flat))

            # Exact #46447 overflow shapes fall back to regular CUDA allocation + AR + RMSNorm.
            norm_w = torch.ones((3584,), dtype=torch.bfloat16, device="cuda")
            for rows in (13848, 13872):
                with self.subTest(rows=rows):
                    flat = partials.flat(
                        torch.empty((rows, 7168), dtype=torch.bfloat16, device="cuda")
                    )
                    self.assertEqual(flat.numel(), rows * 10752)
                    self.assertIsNone(k3_ar_fusion.find_mc_ptr(flat))
                    flat.fill_(1.0)
                    k3_ar_fusion.all_reduce_norm_prefix(
                        flat.view(-1, k3_ar_fusion.NORM_DIM),
                        norm_w,
                        1e-6,
                        num_tokens=rows,
                    )
                    latent, shared = partials.split(flat, rows)
                    # RMSNorm of all-2.0 vector with weight=1.0 is ~1.0; shared is 2.0.
                    torch.testing.assert_close(
                        latent[:4],
                        torch.ones((4, 3584), dtype=torch.bfloat16, device="cuda"),
                        atol=1e-2,
                        rtol=1e-2,
                    )
                    torch.testing.assert_close(
                        shared[:4],
                        torch.full((4, 7168), 2.0, dtype=torch.bfloat16, device="cuda"),
                    )


if __name__ == "__main__":
    unittest.main()
