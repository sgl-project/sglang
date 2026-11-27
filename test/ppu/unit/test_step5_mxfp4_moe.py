"""Step 5 MXFP4 routing, scale layout, and post-SiLU clamp on SAIL."""

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.mega_moe import forward_mega_moe_local_experts
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_parallel,
    get_platform,
)
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(
    torch.cuda.is_available() and get_platform().is_sail, "requires SAIL"
)
class TestStep5Mxfp4Moe(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist()

    @classmethod
    def tearDownClass(cls):
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def test_checkpoint_layout_and_post_silu_clamp(self):
        # 7 * 7 rounds to 48 in MXFP4. The two expert projections
        # therefore produce 6144 and 12288.
        self._assert_clamped_experts(7.0, [10752, 6144, 0])

    def test_clamps_gate_after_silu(self):
        # Clamping the saturated gate after SiLU gives 1.0. Clamping
        # before SiLU would quantize sigmoid(1.0) to 0.75.
        self._assert_clamped_experts(1.0, [224, 128, 0])

    def test_megamoe_preserves_post_silu_clamp_and_dropped_routes(self):
        for limit, expected in ((7.0, [10752, 6144, 0]), (1.0, [224, 128, 0])):
            with self.subTest(limit=limit):
                self._assert_clamped_experts(
                    limit, expected, MoeA2ABackend.MEGAMOE, hidden_size=1024
                )

    def _assert_clamped_experts(
        self, limit, expected_values, backend=MoeA2ABackend.NONE, hidden_size=128
    ):
        with (
            get_context().override_server_args(model_path="dummy"),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.DEEP_GEMM, a2a_backend=backend
            ),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(16),
            torch.device("cuda"),
            torch.inference_mode(),
        ):
            model = torch.nn.Module()
            model.experts = FusedMoE(
                num_experts=2,
                hidden_size=hidden_size,
                intermediate_size=128,
                layer_id=3,
                top_k=2,
                params_dtype=torch.bfloat16,
                quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
                prefix="model.layers.3.moe.experts",
                inplace=False,
                gate_up_interleaved=False,
                gemm1_clamp_limit=limit,
                silu_clamp_mode="post",
                uses_expert_location=False,
            )
            experts = model.experts
            experts.w13_weight.fill_(0x22)  # Two packed 1.0 values.
            experts.w2_weight[0].fill_(0x22)
            experts.w2_weight[1].fill_(0x44)  # Two packed 2.0 values.
            experts.w13_weight_scale.fill_(127)
            experts.w2_weight_scale.fill_(127)
            DefaultModelLoader.postprocess_weights(model, torch.device("cuda"))
            self.assertEqual(experts.w13_weight.dtype, torch.uint8)
            self.assertEqual(experts.w13_weight_scale.dtype, torch.uint16)
            self.assertEqual(experts.w13_weight_scale.stride(1), 1)

            topk = StandardTopKOutput(
                topk_weights=torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.5, 0.5]]),
                topk_ids=torch.tensor([[0, 1], [-1, 1], [-1, -1]], dtype=torch.int32),
                router_logits=torch.empty((3, 2)),
            )
            inputs = torch.ones((3, hidden_size), dtype=torch.bfloat16)
            expected = torch.tensor(expected_values, dtype=torch.bfloat16)
            if backend.is_megamoe():
                actual = forward_mega_moe_local_experts(
                    experts,
                    inputs,
                    topk.topk_ids,
                    topk.topk_weights,
                    group=get_parallel().moe_tp_group.device_group,
                    activation_clamp=limit,
                )
            else:
                actual = experts(inputs, topk)
            torch.testing.assert_close(
                actual,
                expected[:, None].expand_as(inputs),
                rtol=0,
                atol=0,
            )


if __name__ == "__main__":
    unittest.main()
