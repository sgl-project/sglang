"""compressed-tensors MXFP4 experts on CPU when a TP shard is not whole blocks."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.fused_moe_triton import layer as fused_moe_layer
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization import mxfp4 as mxfp4_module
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

EXPERTS, HIDDEN, INTERMEDIATE, TOKENS = 2, 128, 1408, 8


def quant_config():
    config = CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "mxfp4-pack-quantized",
            "ignore": ["lm_head"],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "strategy": "group",
                        "group_size": 32,
                        "symmetric": True,
                        "dynamic": False,
                    },
                }
            },
        }
    )
    config.packed_modules_mapping = {}
    return config


def checkpoint():
    generator = torch.Generator().manual_seed(1211)

    def tensors(rows, cols):
        return (
            torch.randint(
                0, 256, (rows, cols // 2), generator=generator, dtype=torch.uint8
            ),
            torch.randint(
                120, 135, (rows, cols // 32), generator=generator, dtype=torch.uint8
            ),
        )

    return [
        {
            "w1": tensors(INTERMEDIATE, HIDDEN),
            "w3": tensors(INTERMEDIATE, HIDDEN),
            "w2": tensors(HIDDEN, INTERMEDIATE),
        }
        for _ in range(EXPERTS)
    ]


class TestCompressedTensorsMxfp4CpuTpShard(CustomTestCase):
    def setUp(self):
        # Latched at import from the host; without AMX the weights are dequantized.
        for module, name, value in (
            (fused_moe_layer, "_is_cpu", True),
            (mxfp4_module, "_is_cpu", True),
            (mxfp4_module, "_is_cpu_amx_available", False),
        ):
            latch = patch.object(module, name, value)
            latch.start()
            self.addCleanup(latch.stop)

    def run_rank(self, experts, tp_size, rank):
        with (
            get_context().override_server_args(
                device="cpu", tp_size=tp_size, moe_runner_backend="triton"
            ),
            get_parallel().override(tp_rank=rank, moe_tp_rank=rank, moe_ep_rank=0),
        ):
            layer = FusedMoE(
                num_experts=EXPERTS,
                top_k=1,
                hidden_size=HIDDEN,
                intermediate_size=INTERMEDIATE,
                layer_id=0,
                quant_config=quant_config(),
                params_dtype=torch.bfloat16,
                reduce_results=False,
                prefix="model.layers.0.mlp.experts",
            )
            self.assertIsInstance(layer.quant_method, Mxfp4MoEMethod)
            for expert_id, shards in enumerate(experts):
                for shard_id, (weight, scale) in shards.items():
                    name = "w2_weight" if shard_id == "w2" else "w13_weight"
                    for param_name, data in ((name, weight), (f"{name}_scale", scale)):
                        param = getattr(layer, param_name)
                        param.weight_loader(
                            param, data, param_name, shard_id, expert_id
                        )
            layer.quant_method.process_weights_after_loading(layer)

            hidden_states = torch.randn(
                TOKENS, HIDDEN, generator=torch.Generator().manual_seed(9)
            ).bfloat16()
            topk = StandardTopKOutput(
                torch.ones(TOKENS, 1),
                (torch.arange(TOKENS, dtype=torch.int32) % EXPERTS).view(TOKENS, 1),
                torch.zeros(TOKENS, EXPERTS),
            )
            output = layer.quant_method.apply(
                layer,
                StandardDispatchOutput(
                    hidden_states=hidden_states,
                    hidden_states_scale=None,
                    topk_output=topk,
                ),
            ).hidden_states
            return layer.w2_weight, output.float()

    def test_uneven_shards_match_one_rank(self):
        # 1408 / 8 = 176 is five and a half blocks; 1408 / 2 = 704 is whole.
        experts = checkpoint()
        with torch.inference_mode():
            full_w2, reference = self.run_rank(experts, 1, 0)
            for tp_size in (2, 8):
                with self.subTest(tp_size=tp_size):
                    ranks = [
                        self.run_rank(experts, tp_size, rank) for rank in range(tp_size)
                    ]
                    w2 = torch.cat([w2 for w2, _ in ranks], dim=-1)
                    self.assertEqual(
                        torch.count_nonzero(w2[..., INTERMEDIATE:]).item(), 0
                    )
                    torch.testing.assert_close(
                        w2[..., :INTERMEDIATE], full_w2, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        sum(output for _, output in ranks),
                        reference,
                        rtol=0,
                        atol=0.02 * reference.abs().max().item(),
                    )


if __name__ == "__main__":
    unittest.main()
