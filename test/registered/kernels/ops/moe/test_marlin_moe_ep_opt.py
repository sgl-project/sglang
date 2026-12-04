"""Unit tests for EP-aware Marlin MXFP4 MoE optimizations."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
    _select_marlin_block_size_m,
    _should_skip_inactive_ep,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


class TestMarlinMoeEpOpt(unittest.TestCase):
    def test_block_size_m_uses_global_experts_under_ep(self):
        # Kimi K3.1 Pro TP16/EP16: 896 global experts, 56 local experts, topk=16.
        local_e = 56
        global_e = 896
        topk = 16

        # Decode regimes (M=1..256): avg tokens/expert <= 4.57 -> block_size_m=8.
        for m in (1, 8, 16, 32, 64, 128, 256):
            self.assertEqual(
                _select_marlin_block_size_m(m, topk, local_e, global_e),
                8,
                f"Expected block_size_m=8 for M={m}",
            )

        # Intermediate & prefill regimes.
        self.assertEqual(_select_marlin_block_size_m(512, topk, local_e, global_e), 16)
        self.assertEqual(_select_marlin_block_size_m(1024, topk, local_e, global_e), 32)
        self.assertEqual(_select_marlin_block_size_m(2048, topk, local_e, global_e), 48)
        self.assertEqual(_select_marlin_block_size_m(4096, topk, local_e, global_e), 64)
        self.assertEqual(_select_marlin_block_size_m(8192, topk, local_e, global_e), 64)

    def test_block_size_m_preserves_non_ep_behavior(self):
        # When global_num_experts == -1 or == local_num_experts, behavior is unchanged.
        for m in (1, 8, 32, 64, 512, 4096):
            self.assertEqual(
                _select_marlin_block_size_m(m, 8, 64, -1),
                _select_marlin_block_size_m(m, 8, 64, 64),
            )

    def test_skip_inactive_ep_eligibility_guards(self):
        emap = torch.full((896,), -1, dtype=torch.int32)
        base = dict(
            is_cuda_device=True,
            expert_map=emap,
            no_combine=False,
            hidden_dtype=torch.bfloat16,
            hidden_size=3584,
            topk_ids_dtype=torch.int32,
            local_num_experts=56,
            has_act_order=False,
        )
        self.assertTrue(_should_skip_inactive_ep(**base))
        self.assertTrue(
            _should_skip_inactive_ep(**{**base, "topk_ids_dtype": torch.int64})
        )

        # Each guard condition must disable the fast path cleanly.
        self.assertFalse(_should_skip_inactive_ep(**{**base, "is_cuda_device": False}))
        self.assertFalse(_should_skip_inactive_ep(**{**base, "expert_map": None}))
        self.assertFalse(_should_skip_inactive_ep(**{**base, "no_combine": True}))
        self.assertFalse(
            _should_skip_inactive_ep(**{**base, "hidden_dtype": torch.float16})
        )
        self.assertFalse(_should_skip_inactive_ep(**{**base, "hidden_size": 3580}))
        self.assertFalse(
            _should_skip_inactive_ep(**{**base, "topk_ids_dtype": torch.int16})
        )
        self.assertFalse(
            _should_skip_inactive_ep(**{**base, "local_num_experts": 1024})
        )
        self.assertFalse(_should_skip_inactive_ep(**{**base, "has_act_order": True}))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_masked_topk_sum_and_active_situ_cuda(self):
        from sglang.kernels.ops.moe.moe_topk_sum import moe_topk_sum_masked
        from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
            situ_and_mul,
            situ_and_mul_active,
        )
        from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
            moe_align_block_size,
        )

        torch.manual_seed(42)
        device = torch.device("cuda")
        for m, topk, local_e, k, n in (
            (1, 16, 56, 3584, 1024),
            (64, 16, 56, 3584, 1024),
            (128, 16, 56, 3584, 1536),
        ):
            # Mix active [0..local_e-1] and ~15/16 inactive (-1) routes,
            # plus force one all-inactive token row and one all-inactive batch.
            for all_inactive in (False, True):
                if all_inactive:
                    topk_ids = torch.full(
                        (m, topk), -1, dtype=torch.int32, device=device
                    )
                else:
                    topk_ids = torch.randint(
                        -15 * local_e,
                        local_e,
                        (m, topk),
                        dtype=torch.int32,
                        device=device,
                    )
                    topk_ids = torch.where(topk_ids < 0, -1, topk_ids)
                    topk_ids[0, :] = -1

                block_m = _select_marlin_block_size_m(m, topk, local_e, local_e * 16)
                sorted_ids, expert_ids, num_post = moe_align_block_size(
                    topk_ids, block_m, local_e, ignore_invalid_expert=True
                )

                # Verify active-only SiTU matches dense SiTU on all active rows.
                x = torch.randn((m * topk, 2 * n), dtype=torch.bfloat16, device=device)
                out_ref = torch.empty(
                    (m * topk, n), dtype=torch.bfloat16, device=device
                )
                out_act = torch.full(
                    (m * topk, n), float("nan"), dtype=torch.bfloat16, device=device
                )
                situ_and_mul(out_ref, x, situ_beta=4.0, linear_beta=25.0)
                situ_and_mul_active(
                    out_act, x, sorted_ids, num_post, situ_beta=4.0, linear_beta=25.0
                )
                active_mask = topk_ids.reshape(-1) >= 0
                if active_mask.any():
                    # CUDA-JIT situ_and_mul_active uses tanhf/sigmoid, allowing 1-ULP bf16 rounding vs Triton.
                    torch.testing.assert_close(
                        out_act[active_mask],
                        out_ref[active_mask],
                        atol=2e-2,
                        rtol=5e-2,
                    )

                # Verify masked topk sum ignores NaN/garbage inactive rows.
                c3 = torch.randn((m, topk, k), dtype=torch.bfloat16, device=device)
                c3_dirty = c3.clone()
                c3_dirty[topk_ids < 0] = float("nan")
                c3_zeroed = torch.where((topk_ids >= 0).unsqueeze(-1), c3, 0)
                out_masked = torch.empty((m, k), dtype=torch.bfloat16, device=device)
                moe_topk_sum_masked(c3_dirty, topk_ids, out_masked, scale=1.0)
                ref_sum = c3_zeroed.float().sum(dim=1).to(torch.bfloat16)
                torch.testing.assert_close(out_masked, ref_sum, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
