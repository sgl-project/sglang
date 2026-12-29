import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.parameter import PerTensorScaleParameter, RowvLLMParameter
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp4LinearMethod,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4EmbeddingMethod,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedEmbeddingMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLM
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestModelOptNvfp4(CustomTestCase):
    def _make_layer(self):
        return MergedColumnParallelLinear(
            input_size=16,
            output_sizes=[16, 16],
            bias=False,
            parallel_group="replicated",
        )

    def _make_qkv_layer(self):
        return QKVParallelLinear(
            hidden_size=16,
            head_size=8,
            total_num_heads=2,
            total_num_kv_heads=2,
            bias=False,
            parallel_group="replicated",
        )

    def test_fused_scalar_scale_load_fills_all_logical_slots(self):
        layer = self._make_layer()
        scale = PerTensorScaleParameter(
            data=torch.empty(2, dtype=torch.float32),
            weight_loader=layer.weight_loader_v2,
        )

        layer.weight_loader_v2(scale, torch.tensor(0.25, dtype=torch.float32))

        torch.testing.assert_close(scale, torch.tensor([0.25, 0.25]))

    def test_fused_scalar_scale_load_rejects_non_scalar(self):
        layer = self._make_layer()
        scale = PerTensorScaleParameter(
            data=torch.empty(2, dtype=torch.float32),
            weight_loader=layer.weight_loader_v2,
        )

        with self.assertRaisesRegex(ValueError, "Expected scalar scale"):
            layer.weight_loader_v2(scale, torch.tensor([0.25, 0.5]))

    def test_explicit_shard_scale_loads_stay_independent(self):
        layer = self._make_layer()
        scale = PerTensorScaleParameter(
            data=torch.empty(2, dtype=torch.float32),
            weight_loader=layer.weight_loader_v2,
        )

        layer.weight_loader_v2(scale, torch.tensor(0.25, dtype=torch.float32), 0)
        layer.weight_loader_v2(scale, torch.tensor(0.5, dtype=torch.float32), 1)

        torch.testing.assert_close(scale, torch.tensor([0.25, 0.5]))

    def test_missing_input_scale_defaults_to_one_and_checkpoint_overwrites(self):
        config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            use_per_token_activation=False,
        )
        layer = nn.Module()
        ModelOptFp4LinearMethod(config).create_weights(
            layer,
            input_size_per_partition=16,
            output_partition_sizes=[16],
            input_size=16,
            output_size=16,
            params_dtype=torch.bfloat16,
            weight_loader=default_weight_loader,
        )

        torch.testing.assert_close(layer.input_scale, torch.ones(1))
        default_weight_loader(layer.input_scale, torch.tensor(0.25))
        torch.testing.assert_close(layer.input_scale, torch.tensor([0.25]))

    def test_shared_expert_fusion_requires_matching_fp4_precision(self):
        quantized_shared = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
        )
        bf16_shared = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            exclude_modules=["model.layers.*.mlp.shared_experts*"],
        )

        gate_only_bf16 = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            exclude_modules=["model.layers.*.mlp.shared_expert_gate"],
        )

        self.assertTrue(quantized_shared.can_fuse_shared_expert())
        self.assertFalse(bf16_shared.can_fuse_shared_expert())
        # Only the gate is BF16 (Qwen3-Next NVFP4): the FP4 body still fuses.
        self.assertTrue(gate_only_bf16.can_fuse_shared_expert())

    def test_mixed_shared_expert_fusion_requires_matching_precision(self):
        layer = "model.layers.3.mlp"
        projections = ("gate_proj", "up_proj", "down_proj")
        for shared_name, shared_projections, excluded, expected in (
            ("shared_experts", (), [], False),  # GLM-5.3 keeps shared experts in BF16.
            ("shared_experts", projections, [], True),
            ("shared_experts", ("gate_proj", "up_proj"), [], False),
            ("shared_experts", ("gate_proj", "down_proj"), [], False),
            ("shared_experts", ("down_proj",), [], False),
            (
                "shared_experts",
                projections,
                ["model.layers.*.mlp.shared_experts*"],
                False,
            ),
            (
                "shared_experts",
                projections,
                ["model.layers.*.mlp.shared_expert_gate"],
                True,
            ),
            (
                "shared_experts",
                projections,
                [
                    f"{layer}.shared_experts.gate_proj",
                    f"{layer}.shared_experts.up_proj",
                ],
                False,
            ),
            ("shared_expert", (), [], False),
            ("shared_expert", projections, [], True),
            # A BF16 MTP layer listed module by module does not veto the table's layers.
            (
                "shared_experts",
                projections,
                [f"model.layers.61.mlp.shared_experts.{proj}" for proj in projections],
                True,
            ),
        ):
            with self.subTest(
                name=shared_name, shared=shared_projections, excluded=excluded
            ):
                layers = {f"{layer}.experts.0.gate_proj": {"quant_algo": "NVFP4"}}
                layers.update(
                    {
                        f"{layer}.{shared_name}.{proj}": {"quant_algo": "NVFP4"}
                        for proj in shared_projections
                    }
                )
                config = ModelOptMixedPrecisionConfig.from_config(
                    {
                        "quant_algo": "MIXED_PRECISION",
                        "quantized_layers": layers,
                        "exclude_modules": excluded,
                    }
                )
                config.update_packed_modules_mapping(
                    GlmMoeDsaForCausalLM.packed_modules_mapping
                )
                self.assertEqual(config.can_fuse_shared_expert(), expected)

    def test_mixed_shared_expert_fusion_checks_every_layer(self):
        layers = {
            f"model.layers.{layer}.mlp.{part}": {"quant_algo": algo}
            for layer, algo in ((0, "FP8"), (3, "NVFP4"))
            for part in (
                "experts",
                "shared_experts.gate_proj",
                "shared_experts.up_proj",
                "shared_experts.down_proj",
            )
        }
        config = ModelOptMixedPrecisionConfig.from_config(
            {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
        )
        self.assertTrue(config.can_fuse_shared_expert())
        del layers["model.layers.3.mlp.shared_experts.down_proj"]
        self.assertFalse(config.can_fuse_shared_expert())

    def test_mixed_shared_expert_fusion_reads_checkpoint_module_names(self):
        # The fusion gate runs on Mistral Large 4's checkpoint names, before the
        # model renames them to model.layers.N.mlp.*.
        for shared_algo, expected in (("FP8_PB_WO", False), ("NVFP4", True)):
            with self.subTest(shared_algo=shared_algo):
                layers = {"layers.1.experts": {"quant_algo": "NVFP4"}}
                layers.update(
                    {
                        f"layers.1.shared_experts.{proj}": {"quant_algo": shared_algo}
                        for proj in ("w1", "w2", "w3")
                    }
                )
                config = ModelOptMixedPrecisionConfig.from_config(
                    {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
                )
                self.assertEqual(config.can_fuse_shared_expert(), expected)

    def test_mixed_nvfp4_routed_experts_reads_the_nested_layer_table(self):
        """A null "quantization" entry reads as no layer table instead of raising."""
        has_nvfp4 = ModelOptMixedPrecisionConfig.has_nvfp4_routed_experts
        experts = {"model.layers.1.mlp.experts": {"quant_algo": "NVFP4"}}
        nested = {"quantization": {"quantized_layers": experts}}
        self.assertTrue(has_nvfp4(nested, "modelopt_mixed"))
        self.assertFalse(has_nvfp4({"quantization": None}, "modelopt_mixed"))

    def test_nvfp4_awq_pre_quant_scale_loads_across_parallel_linears(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=2),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )
        config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            use_per_token_activation=False,
            packed_modules_mapping={},
            is_awq=True,
        )
        scale = torch.arange(1, 33, dtype=torch.bfloat16)

        for tp_rank in (0, 1):
            with self.subTest(tp_rank=tp_rank):
                with parallel_scope(
                    tp_rank=tp_rank,
                    tp_size=2,
                    attn_tp_rank=tp_rank,
                    attn_tp_size=2,
                ):
                    qkv = QKVParallelLinear(
                        hidden_size=32,
                        head_size=16,
                        total_num_heads=4,
                        total_num_kv_heads=2,
                        bias=False,
                        params_dtype=torch.bfloat16,
                        quant_config=config,
                        parallel_group="tp",
                    )
                    for idx, shard_id in enumerate(("q", "k", "v"), start=1):
                        shard_scale = scale * idx
                        qkv.pre_quant_scale.weight_loader(
                            qkv.pre_quant_scale, shard_scale, shard_id
                        )
                        torch.testing.assert_close(qkv.pre_quant_scale, shard_scale)
                    qkv.pre_quant_scale.weight_loader(qkv.pre_quant_scale, scale * 4)
                    torch.testing.assert_close(qkv.pre_quant_scale, scale * 4)
                    self.assertIs(type(qkv.pre_quant_scale), RowvLLMParameter)

                    merged = MergedColumnParallelLinear(
                        input_size=32,
                        output_sizes=[64, 64],
                        bias=False,
                        params_dtype=torch.bfloat16,
                        quant_config=config,
                        parallel_group="tp",
                    )
                    for idx, shard_id in enumerate((0, 1), start=1):
                        shard_scale = scale * idx
                        merged.pre_quant_scale.weight_loader(
                            merged.pre_quant_scale, shard_scale, shard_id
                        )
                        torch.testing.assert_close(merged.pre_quant_scale, shard_scale)
                    merged.pre_quant_scale.weight_loader(
                        merged.pre_quant_scale, scale * 3, (0, 1)
                    )
                    torch.testing.assert_close(merged.pre_quant_scale, scale * 3)
                    merged.pre_quant_scale.weight_loader(
                        merged.pre_quant_scale, scale * 4
                    )
                    torch.testing.assert_close(merged.pre_quant_scale, scale * 4)

                    col = ColumnParallelLinear(
                        input_size=32,
                        output_size=64,
                        bias=False,
                        params_dtype=torch.bfloat16,
                        quant_config=config,
                        parallel_group="tp",
                    )
                    col.pre_quant_scale.weight_loader(
                        col.pre_quant_scale, scale.to(torch.float32)
                    )
                    torch.testing.assert_close(col.pre_quant_scale, scale)

                    row = RowParallelLinear(
                        input_size=32,
                        output_size=64,
                        bias=False,
                        params_dtype=torch.bfloat16,
                        quant_config=config,
                        parallel_group="tp",
                    )
                    row.pre_quant_scale.weight_loader(row.pre_quant_scale, scale)
                    expected = scale[:16] if tp_rank == 0 else scale[16:]
                    torch.testing.assert_close(row.pre_quant_scale, expected)

                    row_presharded = RowParallelLinear(
                        input_size=32,
                        output_size=64,
                        bias=False,
                        params_dtype=torch.bfloat16,
                        quant_config=config,
                        use_presharded_weights=True,
                        parallel_group="tp",
                    )
                    row_presharded.pre_quant_scale.weight_loader(
                        row_presharded.pre_quant_scale, expected * 2
                    )
                    torch.testing.assert_close(
                        row_presharded.pre_quant_scale, expected * 2
                    )

                    replicated = ReplicatedLinear(
                        input_size=32,
                        output_size=64,
                        bias=False,
                        params_dtype=torch.bfloat16,
                        quant_config=config,
                    )
                    replicated.pre_quant_scale.weight_loader(
                        replicated.pre_quant_scale, scale
                    )
                    torch.testing.assert_close(replicated.pre_quant_scale, scale)

                    lm_head = ParallelLMHead(
                        num_embeddings=64,
                        embedding_dim=32,
                        params_dtype=torch.bfloat16,
                        quant_config=config,
                        enable_tp=True,
                    )
                    lm_head.pre_quant_scale.weight_loader(
                        lm_head.pre_quant_scale, scale
                    )
                    torch.testing.assert_close(lm_head.pre_quant_scale, scale)


class TestVocabAndLmHeadQuantPrefix(CustomTestCase):
    """Quantized embedding and LM head layers must forward checkpoint prefixes
    so exclusion and per-layer quantization rules resolve by module name."""

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")
        self.enterContext(
            parallel_scope(
                tp_rank=0,
                attn_tp_rank=0,
                attn_dp_rank=0,
                pp_group=SimpleNamespace(
                    is_first_rank=True,
                    is_last_rank=True,
                    rank=0,
                    rank_in_group=0,
                    world_size=1,
                ),
            )
        )

    def test_mixed_precision_selects_and_excludes_nvfp4_embedding(self):
        from transformers import LlamaConfig

        from sglang.srt.models.nemotron_nas import DeciModel

        no_op = SimpleNamespace(no_op=True)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            block_configs=[SimpleNamespace(attention=no_op, ffn=no_op)],
        )
        layers = {"model.embed_tokens": {"quant_algo": "NVFP4", "group_size": 16}}
        for exclude, expected in (
            ([], ModelOptNvFp4EmbeddingMethod),
            (["model.embed_tokens"], UnquantizedEmbeddingMethod),
        ):
            with self.subTest(exclude=exclude):
                quant = ModelOptMixedPrecisionConfig.from_config(
                    {
                        "quant_algo": "MIXED_PRECISION",
                        "quantized_layers": layers,
                        "exclude_modules": exclude,
                    }
                )
                model = DeciModel(config=config, quant_config=quant, prefix="model")
                self.assertIsInstance(model.embed_tokens.quant_method, expected)

    def test_step3p5_mtp_chains_shared_head_prefix_for_exclusion(self):
        from sglang.srt.configs.step3p5 import Step3p5Config
        from sglang.srt.models import step3p5_mtp

        config = Step3p5Config(
            vocab_size=64, hidden_size=32, num_nextn_predict_layers=1
        )
        for exclude, expected in (
            (["model.shared_head.head"], UnquantizedLinearMethod),
            ([], ModelOptFp4LinearMethod),
        ):
            with self.subTest(exclude=exclude):
                quant = ModelOptFp4Config(
                    is_checkpoint_nvfp4_serialized=True,
                    group_size=16,
                    use_per_token_activation=False,
                    exclude_modules=exclude,
                )
                with patch.object(
                    step3p5_mtp, "Step3p5DecoderLayer", lambda *a, **kw: nn.Identity()
                ):
                    model = step3p5_mtp.Step3p5MTP(config, quant_config=quant)
                self.assertIsInstance(model.lm_head.quant_method, expected)


if __name__ == "__main__":
    unittest.main()
