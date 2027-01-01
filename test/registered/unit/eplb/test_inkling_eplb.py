import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.configs.inkling import InklingMMConfig
from sglang.srt.eplb.expert_distribution import (
    ExpertDistributionRecorder,
    set_global_expert_distribution_recorder,
)
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    set_global_expert_location_metadata,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.models import inkling
from sglang.srt.models.inkling_common import moe
from sglang.srt.runtime_context import SpawnRanks, get_flags, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, stage="weekly", runner_config="cpu")


class TestInklingEplb(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.config = InklingMMConfig(
            text_config=dict(
                num_hidden_layers=2,
                dense_mlp_idx=1,
                hidden_size=32,
                intermediate_size=64,
                n_routed_experts=4,
            )
        )

    def build(self, enabled=True, quant=None):
        publish(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                tp_size=2,
                ep_size=2,
                ep_dispatch_algorithm="dynamic" if enabled else None,
                ep_num_redundant_experts=4 if enabled else 0,
                expert_distribution_recorder_mode="stat",
                expert_distribution_recorder_buffer_size=2,
                disaggregation_mode="decode",
            ),
            role="test",
            ranks=SpawnRanks(world_rank=1),
        )
        return moe.InklingMoE(self.config.text_config, 1, quant_config=quant)

    def test_slot_weights_and_scales(self):
        quant = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True, group_size=16, exclude_modules=[]
        )
        with get_flags().moe.override(runner_backend=MoeRunnerBackend.MARLIN):
            plain = self.build(enabled=False, quant=quant)
            self.assertTrue(plain.gate.emit_packed_topk)
            block = self.build(quant=quant)
        self.assertFalse(block.gate.emit_packed_topk)
        llm = nn.Module()
        llm.layers = nn.ModuleList([nn.Module(), nn.Module()])
        llm.layers[0].mlp = nn.Identity()
        llm.layers[1].mlp = block
        with (
            patch.object(inkling, "InklingCausalLLM", return_value=llm),
            patch(
                "sglang.srt.models.inkling_common.quantization.get_quantization_config",
                return_value=None,
            ),
        ):
            model = inkling.InklingForConditionalGeneration(self.config)
        config = model.get_model_config_for_expert_location(self.config)
        self.assertEqual((config.num_layers, config.num_logical_experts), (2, 4))
        slots = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 2, 3, 2, 0, 2, -1]])
        set_global_expert_location_metadata(
            SimpleNamespace(physical_to_logical_map_cpu=slots)
        )
        experts = block.experts
        values = torch.arange(1, 5)
        prefix = "model.llm.layers.1.mlp.experts.w13_weight"
        model.load_weights(
            [
                (prefix, values[:, None, None].expand(4, 128, 16).byte()),
                (
                    prefix + ".scale",
                    (values + 4)[:, None, None]
                    .expand(4, 128, 2)
                    .to(torch.float8_e4m3fn),
                ),
                (prefix + ".scale2", (values + 8).float()),
            ]
        )
        self.assertEqual(experts.w13_weight[:, 0, 0].tolist(), [3, 1, 3, 0])
        self.assertEqual(
            experts.w13_weight_scale[:, 0, 0].float().tolist(), [7, 5, 7, 1]
        )
        self.assertEqual(
            experts.w13_weight_scale_2.tolist(), [[11, 11], [9, 9], [11, 11], [1, 1]]
        )
        weights = model.routed_experts_weights_of_layer
        self.assertEqual(list(weights.keys()), [1])
        self.assertEqual(
            [w.data_ptr() for w in weights[1]],
            [
                p.data_ptr()
                for name, p in experts.named_parameters()
                if "_weight" in name
            ],
        )

    def test_replicas_and_physical_counts(self):
        plain = self.build(enabled=False)
        block = self.build()
        meta = ExpertLocationMetadata._init_raw(
            2,
            torch.tensor([[0, 1, 2, 3, 2, 0, 3, 1]] * 2),
            torch.tensor([[[0, 5], [1, 7], [2, 4], [3, 6]]] * 2),
        )
        set_global_expert_location_metadata(meta)
        with patch(
            "sglang.srt.eplb.expert_distribution.get_device", return_value="cpu"
        ):
            recorder = ExpertDistributionRecorder.init_new(meta, 1)
        recorder.start_record()
        set_global_expert_distribution_recorder(recorder)
        x = torch.ones(4, 32)
        ids = torch.tensor([[2], [2], [0], [0]], dtype=torch.int32)

        def local_output(x, weights, ids, *args, **kwargs):
            return weights * (ids + 1)

        with (
            patch.object(
                moe.InklingGate,
                "forward",
                return_value=(torch.ones(4, 1), ids, None, None),
            ),
            patch.object(moe, "moe_tp_forward", local_output),
        ):
            self.assertEqual(plain(x, reduce=False).flatten().tolist(), [1, 1, 0, 0])
            out = block(
                x, SimpleNamespace(num_token_non_padded=torch.tensor(3)), reduce=False
            )
        self.assertEqual(out.flatten().tolist(), [0, 1, 0, 0])
        with recorder.with_current_layer(1):
            self.assertEqual(
                recorder.get_current_pass_count_buffer().tolist(),
                [1, 0, 1, 0, 1, 0, 0, 0],
            )
        with recorder.with_current_layer(0):
            self.assertEqual(recorder.get_current_pass_count_buffer().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
