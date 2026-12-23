import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe import mega_moe

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMegaMoeDeepGemm030Compat(CustomTestCase):
    def _make_upstream_nvfp4_experts(self):
        """Matches the upstream #55423 SimpleNamespace fixture without _mega_moe_blockwise_128."""
        return SimpleNamespace(
            num_experts=4,
            _mega_moe_nvfp4=True,
            _mega_moe_w4a4=False,
            _mega_moe_trtllm_layout=False,
            mega_l1_weights=(None, None),
            mega_l2_weights=(None, None),
            mega_l1_alphas=None,
            mega_l2_alphas=None,
            mega_l2_act_scales=None,
        )

    def test_blockwise_128_helpers_tolerate_missing_attr(self):
        experts = self._make_upstream_nvfp4_experts()
        self.assertIsNone(mega_moe._mega_moe_blockwise_gran_k(experts))
        self.assertFalse(mega_moe._ep_fp8_block_ckpt(experts))

        experts_true = SimpleNamespace(_mega_moe_blockwise_128=True)
        experts_false = SimpleNamespace(_mega_moe_blockwise_128=False)
        self.assertEqual(mega_moe._mega_moe_blockwise_gran_k(experts_true), 128)
        self.assertIsNone(mega_moe._mega_moe_blockwise_gran_k(experts_false))
        with patch.object(
            mega_moe, "_is_mega_moe_localization_enabled", return_value=False
        ):
            self.assertTrue(mega_moe._ep_fp8_block_ckpt(experts_true))
            self.assertFalse(mega_moe._ep_fp8_block_ckpt(experts_false))

    def test_run_mega_routed_experts_tolerates_missing_blockwise_attr(self):
        fake_dg = ModuleType("deep_gemm")
        fake_dg.mega_moe_pre_dispatch = MagicMock()
        fake_dg.fp8_fp4_mega_moe = MagicMock()
        buf = SimpleNamespace(
            group=SimpleNamespace(size=lambda: 1),
            num_experts=4,
            num_max_tokens_per_rank=64,
            num_topk=2,
            mma_type="nvfp4xnvfp4",
            x=None,
            x_sf=None,
            x_scales=None,
            topk_idx=None,
            topk_weights=None,
        )
        experts = self._make_upstream_nvfp4_experts()
        with (
            patch.dict(sys.modules, {"deep_gemm": fake_dg}),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_global_tokens_hint", return_value=None),
            patch.object(
                mega_moe,
                "_configure_mega_moe_deep_gemm_num_sms",
                return_value=nullcontext(),
            ),
        ):
            y = mega_moe.run_mega_routed_experts(
                experts,
                torch.zeros((4, 128), dtype=torch.bfloat16),
                torch.zeros((4, 2), dtype=torch.int32),
                torch.ones((4, 2), dtype=torch.float32),
                hidden_size=128,
                intermediate_size=256,
                top_k=2,
                num_tokens=4,
                buf=buf,
            )
        self.assertEqual((y.shape, y.dtype), ((4, 128), torch.bfloat16))
        fake_dg.mega_moe_pre_dispatch.assert_called_once()
        fake_dg.fp8_fp4_mega_moe.assert_called_once()
        self.assertEqual(
            fake_dg.fp8_fp4_mega_moe.call_args.kwargs["recipe"], (1, 1, 16)
        )

    def test_should_fuse_shared_and_fused_route_tolerate_missing_blockwise_attr(self):
        experts = SimpleNamespace(
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            _mega_moe_trtllm_layout=False,
            _mega_moe_weights_built=True,
            _mega_moe_weight_layout="gate_up_block8",
            w13_weight=torch.empty((4, 256, 128), dtype=torch.float8_e4m3fn),
        )
        canonical_linear = SimpleNamespace(
            weight=torch.empty((256, 128), dtype=torch.float8_e4m3fn),
            weight_scale_inv=torch.ones((2, 1), dtype=torch.float32),
        )
        moe = SimpleNamespace(
            moe_a2a_backend=SimpleNamespace(is_megamoe=lambda: True),
            experts=experts,
            shared_experts=SimpleNamespace(
                gate_up_proj=canonical_linear,
                down_proj=canonical_linear,
            ),
            num_fused_shared_experts=0,
            shared_experts_is_fp8=True,
            shared_experts_weight_block_size=[128, 128],
            is_hash=False,
            topk=SimpleNamespace(
                topk_config=SimpleNamespace(
                    correction_bias=torch.zeros(4, dtype=torch.float32),
                    aot_gate_numerics=True,
                    use_grouped_topk=True,
                    num_expert_group=1,
                    scoring_func="sigmoid",
                    num_shared_topk_slots=0,
                    custom_routing_function=None,
                ),
                enable_waterfill=False,
                waterfill_balancer=None,
                is_torch_compile=False,
            ),
        )
        with (
            patch.object(mega_moe, "is_sm100_supported", return_value=True),
            patch.object(mega_moe, "_is_hip", False),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_is_localized_routed_weights", return_value=False),
        ):
            self.assertTrue(mega_moe.should_fuse_mega_moe_shared_experts(moe))
            self.assertIsNotNone(mega_moe._fused_route_bias(moe))

    def test_blockwise_128_signature_check_mentions_030(self):
        fake_dg = ModuleType("deep_gemm")
        fake_dg.transform_sf_into_required_layout = MagicMock()
        fake_dg.get_symm_buffer_for_mega_moe = lambda group, num_experts: None

        experts = SimpleNamespace()
        with (
            patch.dict(sys.modules, {"deep_gemm": fake_dg}),
            patch.object(
                mega_moe.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_MXFP8_LAYOUT,
                "get",
                return_value=False,
            ),
            patch.object(
                mega_moe.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_BLOCKWISE_128,
                "get",
                return_value=True,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, r"sgl-deep-gemm >= 0\.3\.0"):
                mega_moe.build_mega_moe_block_fp8_experts_weights(experts, [128, 128])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
