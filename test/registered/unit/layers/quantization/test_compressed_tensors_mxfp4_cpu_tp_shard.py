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


def checkpoint(scale_range=(120, 135)):
    generator = torch.Generator().manual_seed(1211)

    def tensors(rows, cols):
        return (
            torch.randint(
                0, 256, (rows, cols // 2), generator=generator, dtype=torch.uint8
            ),
            torch.randint(
                *scale_range,
                (rows, cols // 32),
                generator=generator,
                dtype=torch.uint8,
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

    def run_rank(self, experts, tp_size, rank, *, dtype=torch.bfloat16, amx=False):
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
                params_dtype=dtype,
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
            with patch.object(mxfp4_module, "_is_cpu_amx_available", amx):
                layer.quant_method.process_weights_after_loading(layer)

            hidden_states = torch.randn(
                TOKENS, HIDDEN, generator=torch.Generator().manual_seed(9)
            ).to(dtype)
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
            return layer, output

    def test_uneven_shards_match_one_rank(self):
        # 1408 / 8 = 176 is five and a half blocks; 1408 / 2 = 704 is whole.
        experts = checkpoint()
        with torch.inference_mode():
            full, reference = self.run_rank(experts, 1, 0)
            full_w2, reference = full.w2_weight, reference.float()
            for tp_size in (2, 8):
                with self.subTest(tp_size=tp_size):
                    ranks = [
                        self.run_rank(experts, tp_size, rank) for rank in range(tp_size)
                    ]
                    w2 = torch.cat([layer.w2_weight for layer, _ in ranks], dim=-1)
                    self.assertEqual(
                        torch.count_nonzero(w2[..., INTERMEDIATE:]).item(), 0
                    )
                    torch.testing.assert_close(
                        w2[..., :INTERMEDIATE], full_w2, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        sum(output.float() for _, output in ranks),
                        reference,
                        rtol=0,
                        atol=0.02 * reference.abs().max().item(),
                    )

    def test_fp16_shard_keeps_the_fallback_in_params_dtype(self):
        # 1408 / 8 = 176 gives w2 a packed K of 88, so the AMX tile rejects the
        # shard and the whole block is dequantized. F.linear takes the input
        # dtype, so the fallback weights have to follow params_dtype.
        # fp16 has no bf16 exponent range: keep the scales small enough that the
        # dequantized weights and the expert sums stay finite in fp16.
        experts = checkpoint(scale_range=(126, 127))
        with torch.inference_mode():
            # One rank's w2 is 88 packed columns wide at tp=8.
            shard_w2 = experts[0]["w2"][0][:, : INTERMEDIATE // 8 // 2]
            self.assertFalse(mxfp4_module._amx_packs_weight(shard_w2))
            _, reference = self.run_rank(experts, 8, 0)
            layer, output = self.run_rank(experts, 8, 0, dtype=torch.float16, amx=True)
            self.assertFalse(mxfp4_module.use_intel_amx_backend(layer))
            self.assertEqual(layer.w13_weight.dtype, torch.float16)
            self.assertEqual(layer.w2_weight.dtype, torch.float16)
            self.assertEqual(output.dtype, torch.float16)
            reference = reference.float()
            torch.testing.assert_close(
                output.float(),
                reference,
                rtol=0,
                atol=0.02 * reference.abs().max().item(),
            )


if __name__ == "__main__":
    unittest.main()
