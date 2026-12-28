"""NPU MoE routing, Nemotron expert scaling and non-gated ReLU² activation."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.eplb.expert_location import ExpertLocationMetadata
from sglang.srt.hardware_backend.npu.moe.topk import fused_topk_npu
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.topk import TopK, fused_topk_torch_native
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.runtime_context import (
    get_context,
    get_model,
    get_parallel,
    get_resources,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")


def _placement(num_layers=1):
    logical_to_physical = torch.tensor([[2, 0, 3, 1]], dtype=torch.int64).repeat(
        num_layers, 1
    )
    physical_to_logical = logical_to_physical.argsort(dim=-1)
    all_physical = torch.full((num_layers, 4, 4), -1, dtype=torch.int64)
    all_physical[:, :, 0] = logical_to_physical
    return ExpertLocationMetadata(
        physical_to_logical_map=physical_to_logical,
        physical_to_logical_map_cpu=physical_to_logical.clone(),
        logical_to_all_physical_map=all_physical,
        logical_to_all_physical_map_cpu=all_physical.clone(),
        logical_to_all_physical_map_num_valid=torch.ones(
            (num_layers, 4), dtype=torch.int64
        ),
        ep_size=1,
        logical_to_rank_dispatch_physical_map=logical_to_physical,
    )


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU required"
)
class TestNemotronRouting(CustomTestCase):
    def test_bf16_routed_scale_applied_once(self):
        from sglang.srt.models import nemotron_h

        config = SimpleNamespace(
            routed_scaling_factor=5.0,
            n_routed_experts=512,
            n_shared_experts=0,
            num_experts_per_tok=22,
            hidden_size=128,
            moe_intermediate_size=128,
            mlp_hidden_act="relu2",
            topk_group=1,
            n_group=1,
            norm_topk_prob=True,
        )
        experts = SimpleNamespace(
            should_fuse_routed_scaling_factor_in_topk=False,
            runner_backend=None,
            routing_method_type=None,
        )
        context = get_context().override_server_args()
        context.install()
        self.addCleanup(context.restore)
        initialize_moe_config()
        # Keep the real model's TopK construction and Ascend gating kernel.
        with (
            patch.object(nemotron_h, "get_parallel"),
            patch.object(nemotron_h, "ReplicatedLinear"),
            patch.object(nemotron_h, "get_moe_impl_class") as impl,
            get_model().override(
                shared_experts=SharedExpertsConfig(num_fused_shared_experts=0)
            ),
        ):
            impl.return_value.return_value = experts
            layer = nemotron_h.NemotronHMoE(config, layer_idx=0)
        layer.topk.topk_config.correction_bias = torch.zeros(512, device="npu")
        hidden = torch.ones((2, 128), dtype=torch.bfloat16, device="npu")
        logits = torch.linspace(-2, 2, 512, device="npu").repeat(2, 1)
        result = fused_topk_npu(hidden, logits, layer.topk.topk_config, layer_id=0)
        scores = logits.cpu().sigmoid().topk(22).values
        expected = scores / scores.sum(dim=-1, keepdim=True) * 5.0
        torch.testing.assert_close(
            result.topk_weights.cpu().sort(descending=True).values, expected
        )


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU required"
)
class TestNPURelu2(CustomTestCase):
    def test_runner_selects_relu2_for_each_transport(self):
        from sglang.srt.hardware_backend.npu.moe.activation import NPURelu2
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )
        from sglang.srt.layers.moe.moe_runner import ascend
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

        unquant = NPUUnquantMoEMethod()
        config = MoeRunnerConfig(
            activation="relu2",
            is_gated=False,
            layer=SimpleNamespace(w13_kernel=unquant, w2_kernel=unquant),
        )
        for transport in ("none", "deepep", "ascend_ops"):
            backend = SimpleNamespace(
                is_deepep=lambda t=transport: t == "deepep",
                is_ascend_ops=lambda t=transport: t == "ascend_ops",
            )
            with (
                self.subTest(transport=transport),
                patch.object(ascend, "get_moe_a2a_backend", return_value=backend),
            ):
                self.assertIsInstance(
                    ascend.AscendRunnerCore(config).activation, NPURelu2
                )

    def test_runner_rejects_quantized_or_gated_relu2(self):
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUMXFP8MoEMethod,
            NPUUnquantMoEMethod,
            NPUW8A8Int8MoEMethod,
        )
        from sglang.srt.layers.moe.moe_runner import ascend
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

        unquant = NPUUnquantMoEMethod()
        w8a8 = NPUW8A8Int8MoEMethod()
        mxfp8 = NPUMXFP8MoEMethod("w13")

        self.assertFalse(
            ascend._uses_fused_gmm1(
                mxfp8, MoeRunnerConfig(activation="relu2", is_gated=False)
            )
        )
        self.assertFalse(
            ascend._uses_fused_gmm1(
                mxfp8, MoeRunnerConfig(activation="silu", is_gated=False)
            )
        )

        invalid_configs = [
            (
                "gated_unquant",
                MoeRunnerConfig(
                    activation="relu2",
                    is_gated=True,
                    layer=SimpleNamespace(w13_kernel=unquant, w2_kernel=unquant),
                ),
            ),
            (
                "w8a8_int8",
                MoeRunnerConfig(
                    activation="relu2",
                    is_gated=False,
                    layer=SimpleNamespace(w13_kernel=w8a8, w2_kernel=w8a8),
                ),
            ),
            (
                "mxfp8",
                MoeRunnerConfig(
                    activation="relu2",
                    is_gated=False,
                    layer=SimpleNamespace(w13_kernel=mxfp8, w2_kernel=mxfp8),
                ),
            ),
        ]
        for name, config in invalid_configs:
            for transport in ("none", "deepep", "ascend_ops"):
                backend = SimpleNamespace(
                    is_deepep=lambda t=transport: t == "deepep",
                    is_ascend_ops=lambda t=transport: t == "ascend_ops",
                )
                with (
                    self.subTest(case=name, transport=transport),
                    patch.object(ascend, "get_moe_a2a_backend", return_value=backend),
                    self.assertRaises(NotImplementedError),
                ):
                    ascend.AscendRunnerCore(config)

    def test_preserves_expert_width(self):
        from sgl_kernel_npu.operators import activation

        from sglang.srt.hardware_backend.npu.moe.activation import NPURelu2

        row = torch.tensor([-2, -1, 0, 1, 2, 3, 4], dtype=torch.bfloat16)
        hidden = row.repeat(2, 48).npu()
        with patch.object(activation, "relu2", wraps=activation.relu2) as relu2:
            actual, scale = NPURelu2()._apply_activation(hidden)
        relu2.assert_called_once_with(hidden)
        self.assertEqual(actual.shape, (2, 336))
        self.assertEqual(actual.dtype, hidden.dtype)
        self.assertIsNone(scale)
        expected = torch.tensor([0, 0, 0, 1, 4, 9, 16], dtype=row.dtype)
        torch.testing.assert_close(actual.cpu(), expected.repeat(2, 48))


class TestNPURoutingInputs(CustomTestCase):
    def setUp(self):
        super().setUp()
        config = get_context().override_server_args(
            ep_dispatch_algorithm="static", enable_eplb=True
        )
        config.install()
        self.addCleanup(config.restore)
        initialize_moe_config()
        topology = get_parallel().override(
            attn_dp_size=1, attn_cp_size=1, attn_tp_size=1, attn_tp_rank=0
        )
        topology.__enter__()
        self.addCleanup(topology.__exit__, None, None, None)
        for name in ("_is_cuda", "_is_hip", "_use_aiter"):
            scope = patch.object(topk_module, name, False)
            scope.start()
            self.addCleanup(scope.stop)
        self.metadata = _placement()
        get_resources().expert_location_metadata = self.metadata
        self.addCleanup(setattr, get_resources(), "expert_location_metadata", None)
        self.hidden = torch.ones((4, 2))
        self.logits = torch.tensor([[9.0, 8.0, 1.0, 0.0]]).repeat(4, 1)

    def _router(self, **kwargs):
        shared_slots = kwargs.pop("num_fused_shared_experts", 0)
        layer_id = kwargs.pop("layer_id", 0)
        with get_model().override(
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=shared_slots)
        ):
            return TopK(
                top_k=2 - shared_slots,
                layer_id=layer_id,
                custom_routing_function=fused_topk_torch_native,
                **kwargs,
            )

    def test_npu_routes_keep_valid_ids_and_zero_only_padded_contributions(self):
        """NPU padding must stay inert without inventing invalid or duplicate routes."""
        router = self._router(num_fused_shared_experts=1)
        router.topk_config.scoring_func = "sqrtsoftplus"
        # The NPU gates return routed experts only; the shared slot (id 4) is
        # appended afterwards, so it must never reach the EPLB remap table.
        logical = torch.tensor([[0], [1], [2], [3]], dtype=torch.int32)
        weights = torch.tensor([[0.75]]).repeat(4, 1)

        class Capture:
            def capture(self, *, layer_id, topk_indices):
                self.ids = topk_indices.clone()

        capture = Capture()
        get_resources().experts_capturer = capture
        self.addCleanup(setattr, get_resources(), "experts_capturer", None)
        _, info = router.routing_inputs()
        with patch(
            "sglang.srt.hardware_backend.npu.moe.topk.moe_gating_top_k",
            return_value=(weights, logical, None),
        ) as gating_op:
            output = fused_topk_npu(
                hidden_states=self.hidden,
                router_logits=self.logits,
                topk_config=router.topk_config,
                num_token_non_padded=torch.tensor(2),
                expert_location_dispatch_info=info,
                layer_id=0,
            )
        # Only the routed columns are requested from the gate.
        self.assertEqual(gating_op.call_args.kwargs["k"], 1)
        self.assertEqual(output.topk_ids.tolist(), [[2, 4], [0, 4], [3, 4], [1, 4]])
        # Valid rows keep the routed weight; the appended shared slot defaults
        # to a unit weight when no routed scaling factor is set.
        torch.testing.assert_close(
            output.topk_weights[:2], torch.tensor([[0.75, 1.0]]).repeat(2, 1)
        )
        torch.testing.assert_close(output.topk_weights[2:], torch.zeros((2, 2)))
        self.assertEqual(capture.ids.tolist(), [[0], [1], [2], [3]])


if __name__ == "__main__":
    unittest.main()
