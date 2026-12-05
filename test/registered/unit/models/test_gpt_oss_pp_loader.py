"""GPT-OSS expert loaders skip weights owned by other PP stages."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.models.gpt_oss import GptOssForCausalLM
from sglang.test.test_utils import CustomTestCase

NUM_EXPERTS = 4
INTERMEDIATE = 64
HIDDEN = 32


def build_middle_stage_model(quant_name):
    model = GptOssForCausalLM.__new__(GptOssForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        intermediate_size=INTERMEDIATE,
        num_local_experts=NUM_EXPERTS,
        num_hidden_layers=3,
    )
    model.quant_config = SimpleNamespace(get_name=lambda: quant_name)

    experts = torch.nn.Module()
    experts.moe_tp_rank, experts.moe_tp_size = 0, 1
    experts.moe_ep_rank, experts.moe_ep_size = 0, 1
    experts.w13_weight = torch.nn.Parameter(
        torch.zeros(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2, dtype=torch.uint8),
        requires_grad=False,
    )

    def weight_loader(param, loaded_weight, **kwargs):
        param.data.copy_(loaded_weight)

    experts.w13_weight.weight_loader = weight_loader

    owned = torch.nn.Module()
    owned.mlp = torch.nn.Module()
    owned.mlp.experts = experts
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList(
        [PPMissingLayer(), owned, PPMissingLayer()]
    )
    model.model.start_layer, model.model.end_layer = 1, 2
    return model, experts.w13_weight


def gate_up_weights(quant_name, layer, fill):
    prefix = f"model.layers.{layer}.mlp.experts"
    if quant_name == "mxfp4":
        yield (
            f"{prefix}.gate_up_proj_blocks",
            torch.full(
                (NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 32, 16),
                fill,
                dtype=torch.uint8,
            ),
        )
    else:
        for expert in range(NUM_EXPERTS):
            yield (
                f"{prefix}.{expert}.gate_up_proj.weight",
                torch.full((2 * INTERMEDIATE, HIDDEN // 2), fill, dtype=torch.uint8),
            )


class TestGptOssPipelineParallelLoader(CustomTestCase):
    def test_loads_only_experts_owned_by_this_stage(self):
        for quant_name in ("mxfp4", "quark"):
            with self.subTest(quant_name=quant_name):
                model, w13_weight = build_middle_stage_model(quant_name)
                checkpoint = (
                    weight
                    for layer, fill in enumerate((7, 3, 9))
                    for weight in gate_up_weights(quant_name, layer, fill)
                )

                model.load_weights(checkpoint)

                torch.testing.assert_close(w13_weight, torch.full_like(w13_weight, 3))


if __name__ == "__main__":
    unittest.main()
