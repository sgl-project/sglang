"""Unit tests for EP-aware Marlin MXFP4 MoE optimizations."""

from __future__ import annotations

import unittest
import unittest.mock

import torch

from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
    _select_marlin_block_size_m,
    _should_skip_inactive_ep,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")


def _dequant_mxfp4_reference(
    packed: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    fp4 = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
        dtype=torch.float64,
    )
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    return fp4[codes.long()] * scales.double().repeat_interleave(32, -1)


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
            device_major=9,
            is_mxfp4_marlin=True,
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
        self.assertFalse(_should_skip_inactive_ep(**{**base, "device_major": 8}))
        self.assertFalse(_should_skip_inactive_ep(**{**base, "device_major": 10}))
        self.assertFalse(_should_skip_inactive_ep(**{**base, "device_major": 12}))
        self.assertFalse(_should_skip_inactive_ep(**{**base, "is_mxfp4_marlin": False}))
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
                    torch.testing.assert_close(
                        out_act[active_mask], out_ref[active_mask], atol=0, rtol=0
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

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
        "Hopper SM90 CUDA required",
    )
    def test_fused_marlin_moe_mxfp4_ep_remote_routes(self):
        from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
            fused_marlin_moe,
        )
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            _permute_moe_fp4_scales_for_marlin,
            _repack_moe_fp4_weight_for_marlin,
            mxfp4_marlin_process_scales,
        )

        torch.manual_seed(123)
        device = torch.device("cuda")
        m, local_e, global_e, topk, k, n = 16, 4, 8, 4, 256, 256
        e_map = torch.tensor(
            [0, 1, 2, 3, -1, -1, -1, -1], device=device, dtype=torch.int32
        )
        perm = torch.empty(0, device=device, dtype=torch.int32)

        raw_w1 = torch.randint(
            0, 256, (local_e, 2 * n, k // 2), device=device, dtype=torch.uint8
        )
        scale_w1 = torch.randint(
            120, 125, (local_e, 2 * n, k // 32), device=device, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu)
        w1_q = _repack_moe_fp4_weight_for_marlin(
            raw_w1, num_experts=local_e, size_n=2 * n, size_k=k, perm=perm
        ).contiguous()
        w1_s = _permute_moe_fp4_scales_for_marlin(
            scale_w1.bfloat16(),
            num_experts=local_e,
            size_n=2 * n,
            size_k=k,
            group_size=32,
            process_scales=lambda s: mxfp4_marlin_process_scales(
                s, input_dtype=torch.bfloat16
            ),
        )

        raw_w2 = torch.randint(
            0, 256, (local_e, k, n // 2), device=device, dtype=torch.uint8
        )
        scale_w2 = torch.randint(
            120, 125, (local_e, k, n // 32), device=device, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu)
        w2_q = _repack_moe_fp4_weight_for_marlin(
            raw_w2, num_experts=local_e, size_n=k, size_k=n, perm=perm
        ).contiguous()
        w2_s = _permute_moe_fp4_scales_for_marlin(
            scale_w2.bfloat16(),
            num_experts=local_e,
            size_n=k,
            size_k=n,
            group_size=32,
            process_scales=lambda s: mxfp4_marlin_process_scales(
                s, input_dtype=torch.bfloat16
            ),
        )

        w1_ref = _dequant_mxfp4_reference(raw_w1, scale_w1)
        w2_ref = _dequant_mxfp4_reference(raw_w2, scale_w2)
        a = torch.randn((m, k), device=device, dtype=torch.bfloat16) / 10
        score = torch.randn((m, global_e), device=device, dtype=torch.bfloat16)
        topk_weights, global_topk_ids = torch.topk(
            torch.softmax(score.float(), dim=-1), topk, dim=-1
        )

        for activation in ("situ", "silu"):
            for all_remote in (False, True):
                with self.subTest(activation=activation, all_remote=all_remote):
                    if all_remote:
                        local_topk_ids = torch.full(
                            (m, topk), -1, device=device, dtype=torch.int32
                        )
                    else:
                        local_topk_ids = e_map[global_topk_ids].to(torch.int32)
                        local_topk_ids[0, :] = -1
                        self.assertTrue((local_topk_ids == -1).any())
                        self.assertTrue((local_topk_ids >= 0).any())

                    gemm1_alpha = 4.0 if activation == "situ" else None
                    clamp_limit = 25.0 if activation == "situ" else None
                    call_kwargs = dict(
                        hidden_states=a,
                        w1=w1_q,
                        w2=w2_q,
                        w1_scale=w1_s,
                        w2_scale=w2_s,
                        gating_output=score,
                        topk_weights=topk_weights,
                        topk_ids=local_topk_ids,
                        global_num_experts=global_e,
                        expert_map=e_map,
                        num_bits=4,
                        is_k_full=True,
                        routed_scaling_factor=1.0,
                        activation=activation,
                        is_gated=True,
                        gemm1_alpha=gemm1_alpha,
                        clamp_limit=clamp_limit,
                    )

                    actual = fused_marlin_moe(**call_kwargs)
                    with unittest.mock.patch(
                        "sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe._should_skip_inactive_ep",
                        return_value=False,
                    ):
                        baseline = fused_marlin_moe(**call_kwargs)

                    torch.testing.assert_close(actual, baseline, atol=1e-3, rtol=1e-3)
                    torch.testing.assert_close(
                        actual[0], torch.zeros_like(actual[0]), atol=0, rtol=0
                    )
                    if all_remote:
                        torch.testing.assert_close(
                            actual, torch.zeros_like(actual), atol=0, rtol=0
                        )

                    ref_out = torch.zeros((m, k), device=device, dtype=torch.float64)
                    for token_idx in range(m):
                        for route_idx in range(topk):
                            eid = int(local_topk_ids[token_idx, route_idx].item())
                            if eid < 0:
                                continue
                            inter = a[token_idx].double() @ w1_ref[eid].T
                            if activation == "situ":
                                gate = (
                                    4.0
                                    * torch.tanh(inter[:n] / 4.0)
                                    * torch.sigmoid(inter[:n])
                                )
                                up = 25.0 * torch.tanh(inter[n:] / 25.0)
                            else:
                                gate = torch.nn.functional.silu(inter[:n])
                                up = inter[n:]
                            routed = (gate * up) @ w2_ref[eid].T
                            ref_out[token_idx] += routed * float(
                                topk_weights[token_idx, route_idx].item()
                            )
                    torch.testing.assert_close(
                        actual.double(), ref_out, rtol=5e-2, atol=5e-2
                    )


if __name__ == "__main__":
    unittest.main()
