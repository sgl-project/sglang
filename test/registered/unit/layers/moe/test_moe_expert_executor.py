"""CPU-only tests for out-of-tree MoE expert executor selection."""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.ep_moe import layer as ep_moe_layer
from sglang.srt.layers.moe.expert_executor import MoeExpertExecutorContext
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import SRTPlatform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _context(model_family: str = "gemma4") -> MoeExpertExecutorContext:
    return MoeExpertExecutorContext(
        model_family=model_family,
        layer_id=3,
        num_experts=4,
        num_redundant_experts=0,
        hidden_size=8,
        intermediate_size=16,
        top_k=2,
        activation="gelu",
        reduce_results=True,
        quant_config=None,
        prefix="model.layers.3.moe.experts",
        tp_size=2,
        moe_tp_size=1,
        moe_ep_size=2,
    )


class _FakeExecutor(torch.nn.Module):
    last_instance = None

    def __init__(
        self,
        num_experts,
        hidden_size,
        intermediate_size,
        layer_id,
        top_k,
        quant_config,
        prefix,
        activation,
        reduce_results,
    ):
        super().__init__()
        self.kwargs = {
            "num_experts": num_experts,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "layer_id": layer_id,
            "top_k": top_k,
            "quant_config": quant_config,
            "prefix": prefix,
            "activation": activation,
            "reduce_results": reduce_results,
        }
        self.runner_backend = MoeRunnerBackend.TRITON
        self.w13_weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.w2_weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.w13_weight.weight_loader = mock.Mock()
        self.w2_weight.weight_loader = mock.Mock()
        self.topk_output = None
        _FakeExecutor.last_instance = self

    def forward(self, hidden_states, topk_output):
        self.topk_output = topk_output
        return hidden_states + 1


class _FakeTopK(torch.nn.Module):
    last_instance = None

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.output = object()
        self.inputs = None
        self.runner_backend = None
        _FakeTopK.last_instance = self

    def bind_runner_backend(self, runner_backend):
        self.runner_backend = runner_backend

    def forward(self, hidden_states, router_logits):
        self.inputs = (hidden_states, router_logits)
        return self.output


class _OutOfTreePlatformWithoutExecutor(SRTPlatform):
    _enum = PlatformEnum.OOT


class _StandardA2ABackend:
    def is_mori_epv2(self):
        return False

    def is_mori(self):
        return False

    def is_deepep(self):
        return False

    def is_deepep_v2(self):
        return False

    def is_mooncake(self):
        return False

    def is_nixl(self):
        return False

    def is_pplx(self):
        return False


class _DeepEPA2ABackend(_StandardA2ABackend):
    def is_deepep(self):
        return True


class TestMoeExpertExecutorResolution(CustomTestCase):
    def test_external_executor_selection_is_model_scoped(self):
        platform = mock.Mock(spec=SRTPlatform)
        platform.is_out_of_tree.return_value = True
        platform.get_moe_expert_executor_cls.side_effect = lambda context: (
            _FakeExecutor if context.model_family == "gemma4" else None
        )
        with (
            mock.patch.object(ep_moe_layer, "current_platform", platform),
            mock.patch.object(
                ep_moe_layer,
                "get_moe_a2a_backend",
                return_value=_StandardA2ABackend(),
            ),
        ):
            gemma_executor = ep_moe_layer.get_moe_impl_class(
                None, context=_context("gemma4")
            )
            qwen_executor = ep_moe_layer.get_moe_impl_class(
                None, context=_context("qwen")
            )

        self.assertIs(gemma_executor, _FakeExecutor)
        self.assertIs(qwen_executor, ep_moe_layer.FusedMoE)
        self.assertEqual(
            platform.get_moe_expert_executor_cls.call_args_list,
            [mock.call(_context("gemma4")), mock.call(_context("qwen"))],
        )

    def test_out_of_tree_platform_decline_preserves_builtin_backend_selection(self):
        platform = _OutOfTreePlatformWithoutExecutor()

        with (
            mock.patch.object(ep_moe_layer, "current_platform", platform),
            mock.patch.object(
                ep_moe_layer,
                "get_moe_a2a_backend",
                return_value=_DeepEPA2ABackend(),
            ),
        ):
            actual = ep_moe_layer.get_moe_impl_class(None, context=_context())

        self.assertIs(actual, ep_moe_layer.DeepEPMoE)


if __name__ == "__main__":
    unittest.main()
