"""CPU tensor parallelism with incomplete head groups and INT4 tiles."""

from __future__ import annotations

import copy
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Gemma4Config, PretrainedConfig

from sglang.srt.configs.nano_nemotron_vl import NemotronH_Nano_Omni_Reasoning_V3_Config
from sglang.srt.configs.nemotron_h import NemotronHConfig
from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
from sglang.srt.configs.update_config import adjust_config_with_unaligned_cpu_tp
from sglang.srt.hf_transformers import get_config, get_hf_text_config
from sglang.srt.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear
from sglang.srt.layers.quantization.auto_round import AutoRoundConfig
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import cpu_has_amx_support
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish

register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")


def pad_config(
    hf_config: PretrainedConfig, tp: int, block: list[int] | None = None
) -> None:
    text = get_hf_text_config(hf_config)
    model = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=text,
        num_attention_heads=text.num_attention_heads,
        get_total_num_kv_heads=lambda: text.num_key_value_heads,
        quantization=None,
    )
    with patch(
        "sglang.srt.configs.update_config.may_get_weight_block_size", return_value=block
    ):
        adjust_config_with_unaligned_cpu_tp(model, None, tp)


class TestCPUTPPadding(unittest.TestCase):
    def setUp(self) -> None:
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")

    def test_radio_vision_partitions(self) -> None:
        from sglang.srt.models.internvl import InternVisionEncoder

        config = NemotronH_Nano_Omni_Reasoning_V3_Config(
            llm_config={}, vision_config={"args": {"model": "vit_huge_patch16_224"}}
        )
        vision = config.create_radio_config()
        vision.num_hidden_layers = 1
        for tp, attn_tp, replicated, heads, width in (
            (2, 2, False, 8, 2560),
            (3, 3, False, 6, 1728),
            (6, 6, False, 3, 864),
            (6, 1, False, 16, 864),
            (6, 6, True, 16, 5120),
        ):
            with parallel_scope(
                tp_size=tp,
                attn_tp_size=attn_tp,
                attn_dp_size=tp // attn_tp,
                moe_tp_size=tp,
            ):
                layer = InternVisionEncoder(
                    vision, use_data_parallel=replicated
                ).layers[0]
                self.assertEqual(layer.attn.head_dim, 80)
                self.assertEqual(
                    layer.attn.attn.num_attention_heads_per_partition, heads
                )
                self.assertEqual(layer.mlp.fc1.output_size_per_partition, width)
                self.assertEqual(layer.mlp.fc2.input_size_per_partition, width)

        self.assertEqual(vision.num_attention_heads, 16)
        self.assertEqual(vision.intermediate_size, 5120)

    def test_linear_attention(self) -> None:
        for tp in (3, 6):
            for kv_heads, ratio in ((2, 2), (4, 3)):
                text = Qwen3_5TextConfig(
                    num_attention_heads=8 * ratio,
                    num_key_value_heads=kv_heads,
                    full_attention_interval=4,
                    linear_num_key_heads=16,
                    linear_num_value_heads=16 * ratio,
                )
                pad_config(PretrainedConfig(text_config=text), tp, [128])
                self.assertEqual(text.linear_num_key_heads_cpu, 18)
                self.assertEqual(text.linear_num_value_heads_cpu, 18 * ratio)
                with parallel_scope(tp_size=tp, attn_tp_size=tp, moe_tp_size=tp):
                    state = text.mamba2_cache_params
                self.assertEqual(state.shape.temporal[0], 18 * ratio // tp)

    def test_vision_and_sliding_heads(self) -> None:
        config = Gemma4Config(
            text_config=dict(
                num_hidden_layers=6,
                num_attention_heads=16,
                num_key_value_heads=8,
                num_global_key_value_heads=2,
                attention_k_eq_v=True,
                head_dim=256,
                global_head_dim=512,
            ),
            vision_config=dict(
                num_attention_heads=16,
                num_key_value_heads=16,
                head_dim=72,
                hidden_size=1152,
                intermediate_size=4304,
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            parsed = get_config(directory, trust_remote_code=False)

        for tp, swa_kv_heads in ((2, 8), (3, 9), (6, 12)):
            with self.subTest(tp=tp):
                model = copy.deepcopy(parsed)
                pad_config(model, tp)
                text, vision = model.text_config, model.vision_config
                self.assertEqual(vision.num_attention_heads, 16 if tp == 2 else 18)
                self.assertEqual(vision.num_key_value_heads, vision.num_attention_heads)
                self.assertEqual(vision.intermediate_size % tp, 0)
                self.assertEqual(vision.head_dim, 72)
                self.assertEqual(text.num_key_value_heads, tp)
                self.assertEqual(text.swa_num_key_value_heads, swa_kv_heads)
                self.assertEqual(text.num_attention_heads, 8 * text.num_key_value_heads)
                if tp != 2:
                    self.assertEqual(
                        text.swa_num_attention_heads, 2 * text.swa_num_key_value_heads
                    )

    def test_grouped_state_and_experts(self) -> None:
        for tp, groups in ((1, 8), (2, 8), (3, 9), (4, 8), (6, 12)):
            with self.subTest(tp=tp):
                text = NemotronHConfig(
                    num_key_value_heads=2,
                    mamba_num_heads=64,
                    n_groups=8,
                    moe_intermediate_size=1856,
                    moe_shared_expert_intermediate_size=3712,
                )
                pad_config(PretrainedConfig(llm_config=text), tp, [64])
                with parallel_scope(tp_size=tp, attn_tp_size=tp, moe_tp_size=tp):
                    state = text.mamba2_cache_params
                self.assertEqual(state.mamba2_local_groups, groups // tp)
                self.assertEqual(state.shape.temporal[0], 8 * groups // tp)
                self.assertEqual(text.mamba_n_groups, groups)
                self.assertEqual(text.mamba_num_heads, 8 * groups)
                self.assertEqual(text.moe_intermediate_size % (64 * tp), 0)
                self.assertEqual(
                    text.moe_shared_expert_intermediate_size % (64 * tp), 0
                )

    def test_fused_state_projection(self) -> None:
        # Two hidden projections, B, C and one time step per head.
        widths = [4096, 4096, 1024, 1024, 64]
        checkpoint = (torch.arange(sum(widths)) % 127 + 1).to(torch.bfloat16)
        for tp, groups in ((3, 9), (6, 12)):
            sizes = [width * groups // 8 for width in widths]
            pieces = [
                torch.nn.functional.pad(part, (0, size - part.numel()))
                for part, size in zip(checkpoint.split(widths), sizes, strict=True)
            ]
            for rank in range(tp):
                with parallel_scope(
                    tp_size=tp,
                    tp_rank=rank,
                    attn_tp_size=tp,
                    attn_tp_rank=rank,
                    moe_tp_size=tp,
                    moe_tp_rank=rank,
                ):
                    layer = MergedColumnParallelLinear(
                        1, sizes, bias=False, params_dtype=checkpoint.dtype
                    )
                    layer.weight.weight_loader(layer.weight, checkpoint[:, None])
                    expected = torch.cat([part.chunk(tp)[rank] for part in pieces])
                    torch.testing.assert_close(layer.weight[:, 0], expected)

    @unittest.skipUnless(cpu_has_amx_support(), "INT4 requires Intel AMX")
    def test_int4_merged_projection(self) -> None:
        quant = AutoRoundConfig.from_config(
            {
                "bits": 4,
                "group_size": 128,
                "sym": True,
                "packing_format": "auto_round:auto_gptq",
            }
        )
        x = torch.ones(2, 128, dtype=torch.bfloat16)
        scales = torch.arange(1, 65, dtype=torch.bfloat16).reshape(2, 32)
        for tp in (1, 2, 3, 4, 6):
            heads = 36 if tp in (3, 6) else 32
            outputs = []
            for rank in range(tp):
                with parallel_scope(
                    tp_size=tp,
                    tp_rank=rank,
                    attn_tp_size=tp,
                    attn_tp_rank=rank,
                    moe_tp_size=tp,
                    moe_tp_rank=rank,
                ):
                    layer = MergedColumnParallelLinear(
                        128,
                        [heads, heads],
                        bias=False,
                        params_dtype=x.dtype,
                        quant_config=quant,
                    )
                    for part in range(2):
                        for param, weight in (
                            (
                                layer.qweight,
                                torch.full((16, 32), 0x77777777, dtype=torch.int32),
                            ),
                            (layer.qzeros, torch.zeros((1, 4), dtype=torch.int32)),
                            (layer.scales, scales[part : part + 1]),
                        ):
                            param.weight_loader(param, weight, part)
                    layer.quant_method.process_weights_after_loading(layer)
                    out, _ = layer(x)
                    outputs.append(out.view(2, 2, heads // tp))

            expected = torch.nn.functional.pad(-128 * scales, (0, heads - 32))
            torch.testing.assert_close(
                torch.cat(outputs, -1), expected.expand(2, -1, -1)
            )

        # A packed zero point must not straddle two asymmetric projections.
        quant.sym = False
        with self.assertRaisesRegex(ValueError, "output size is not aligned"):
            MergedColumnParallelLinear(128, [12, 12], bias=False, quant_config=quant)

    @unittest.skipUnless(cpu_has_amx_support(), "INT4 requires Intel AMX")
    def test_int4_single_projection(self) -> None:
        quant = AutoRoundConfig.from_config({"bits": 4, "group_size": 128, "sym": True})
        x = torch.ones(2, 128, dtype=torch.bfloat16)
        # No shard width is a multiple of the eight channels packed per qzeros word.
        for tp, width in ((1, 20), (1, 36), (3, 36), (6, 36)):
            with self.subTest(tp=tp, width=width):
                scales = torch.arange(1, width + 1, dtype=torch.bfloat16)[None]
                outputs = []
                for rank in range(tp):
                    with parallel_scope(
                        tp_size=tp,
                        tp_rank=rank,
                        attn_tp_size=tp,
                        attn_tp_rank=rank,
                        moe_tp_size=tp,
                        moe_tp_rank=rank,
                    ):
                        layer = ColumnParallelLinear(
                            128,
                            width,
                            bias=False,
                            params_dtype=x.dtype,
                            quant_config=quant,
                        )
                        for param, weight in (
                            (
                                layer.qweight,
                                torch.full((16, width), 0x77777777, dtype=torch.int32),
                            ),
                            (
                                layer.qzeros,
                                torch.zeros((1, width // 8), dtype=torch.int32),
                            ),
                            (layer.scales, scales),
                        ):
                            param.weight_loader(param, weight)
                        layer.quant_method.process_weights_after_loading(layer)
                        outputs.append(layer(x)[0])

                torch.testing.assert_close(
                    torch.cat(outputs, -1), (-128 * scales).expand(2, -1)
                )


if __name__ == "__main__":
    unittest.main()
