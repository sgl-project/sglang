"""Exercise the SAIL SiTU pre-dispatch and MXFP4 combine on a real PPU."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.environ import envs
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.models.kimi_k3 import _get_kimi_k3_moe_cls
from sglang.srt.runtime_context import get_context, get_flags, get_platform
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.layer_ut_utils import setup_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=210, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(
    torch.cuda.is_available()
    and get_platform().is_sail
    and get_platform().device_sm == 89,
    "Kimi K3 MXFP4 MegaMoE requires SAIL SM89",
)
class TestKimiK3Mxfp4MoE(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        setup_single_process_dist(cls)

    @torch.inference_mode()
    def test_nan_padding_before_situ_dispatch(self):
        self.enterContext(get_context().override_server_args(model_path="dummy"))
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.DEEP_GEMM,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            )
        )
        self.enterContext(
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(16)
        )
        self.enterContext(torch.device("cuda"))
        config = KimiLinearConfig(
            hidden_size=2048,
            routed_expert_hidden_size=1024,
            moe_intermediate_size=128,
            num_experts=2,
            num_experts_per_token=2,
            hidden_act="situ",
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            latent_moe_use_norm=True,
        )
        moe = _get_kimi_k3_moe_cls()(
            config, quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
        )
        bank = moe.experts
        # Packed E2M1 units and E8M0 scales yield 1/1024 and 1/128.
        bank.w13_weight.view(torch.uint8).fill_(0x22)
        bank.w2_weight.view(torch.uint8).fill_(0x22)
        bank.w13_weight_scale.view(torch.uint8).fill_(117)
        bank.w2_weight_scale.view(torch.uint8).fill_(120)
        bank.quant_method.process_weights_after_loading(bank)

        x = torch.ones((4, 1024), dtype=torch.bfloat16)
        x[1].mul_(2)
        x[2:].fill_(float("nan"))
        ids = torch.tensor([[0, 1], [-1, 1], [-1, -1], [0, 1]], dtype=torch.int32)
        weights = torch.full((4, 2), 0.5)
        weights[2:].fill_(float("nan"))

        def routes(rows):
            return StandardTopKOutput(
                topk_ids=ids[:rows],
                topk_weights=weights[:rows],
                router_logits=torch.empty((rows, 2)),
            )

        import deep_gemm

        expected = moe._forward_mega_experts(x[:2], routes(2))
        self.assertTrue(torch.isfinite(expected).all())
        self.assertTrue((expected != 0).any(dim=1).all())
        # TopK alone drops row 2. A live-prefix bound must also drop row 3,
        # which carries stale, positive route IDs from a previous graph replay.
        for rows, bound in ((3, None), (4, torch.tensor(2))):
            # Observe the real call: masking only the output could hide a NaN
            # reaching the scale computation.
            with patch.object(
                deep_gemm,
                "mega_moe_pre_dispatch",
                wraps=deep_gemm.mega_moe_pre_dispatch,
            ) as dispatch:
                actual = moe._forward_mega_experts(
                    x[:rows], routes(rows), valid_token_count=bound
                )
            staged, staged_ids, staged_weights = dispatch.call_args.args[:3]
            torch.testing.assert_close(staged[:2], x[:2], rtol=0, atol=0)
            self.assertEqual(staged[2:].count_nonzero().item(), 0)
            self.assertTrue((staged_ids[2:] == -1).all())
            self.assertEqual(staged_weights[2:].count_nonzero().item(), 0)
            torch.testing.assert_close(actual[:2], expected, rtol=0, atol=0)
            self.assertEqual(actual[2:].count_nonzero().item(), 0)
        with self.assertRaisesRegex(AssertionError, "unnormalized"):
            moe._forward_mega_experts(x[:2], routes(2), fuse_norm=True)


if __name__ == "__main__":
    unittest.main()
