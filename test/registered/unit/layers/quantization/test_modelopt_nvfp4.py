import os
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
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.parameter import PerTensorScaleParameter, RowvLLMParameter
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization.fp4_utils import Fp4GemmRunnerBackend
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp4LinearMethod,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4FusedMoEMethod,
)
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.deepseek_common.utils import fuse_qkv_a_proj_tensors
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLM
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_context,
    get_flags,
    get_parallel,
    override_platform,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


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
        awq = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            is_awq=True,
        )
        awq_gate_excluded = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            exclude_modules=["model.layers.*.mlp.shared_expert_gate"],
            is_awq=True,
        )
        self.assertFalse(awq.can_fuse_shared_expert())
        self.assertFalse(awq_gate_excluded.can_fuse_shared_expert())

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

    def test_nvfp4_awq_fused_moe_method_raises_not_implemented(self):
        """NVFP4_AWQ FusedMoE must fail at construction because pre_quant_scale is unsupported."""
        awq_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            packed_modules_mapping={},
            use_per_token_activation=False,
            is_awq=True,
        )
        non_awq_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            packed_modules_mapping={},
            use_per_token_activation=False,
            is_awq=False,
        )

        with (
            get_context().override_server_args(model_path="dummy", device="cpu"),
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                moe_ep_size=1,
                moe_ep_rank=0,
            ),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.MARLIN,
                a2a_backend=MoeA2ABackend.NONE,
            ),
            override_platform(is_blackwell=True, is_sm100=True),
        ):
            with self.assertRaisesRegex(NotImplementedError, "NVFP4_AWQ"):
                ModelOptNvFp4FusedMoEMethod(awq_config)

            with self.assertRaisesRegex(NotImplementedError, "NVFP4_AWQ"):
                FusedMoE(
                    num_experts=2,
                    top_k=1,
                    hidden_size=32,
                    intermediate_size=32,
                    layer_id=0,
                    quant_config=awq_config,
                    prefix="model.layers.0.mlp.experts",
                )

            method = ModelOptNvFp4FusedMoEMethod(non_awq_config)
            self.assertIsInstance(method, ModelOptNvFp4FusedMoEMethod)

    def test_nvfp4_awq_linear_apply_rejects_prequantized_fp4(self):
        """NVFP4_AWQ linear layers must reject pre-quantized FP4 tuples that bypass pre_quant_scale."""
        x_fp4 = torch.zeros((2, 8), dtype=torch.uint8)
        x_sf = torch.zeros((128, 4), dtype=torch.uint8)

        for is_awq in (True, False):
            with self.subTest(is_awq=is_awq):
                config = ModelOptFp4Config(
                    is_checkpoint_nvfp4_serialized=True,
                    group_size=16,
                    packed_modules_mapping={},
                    use_per_token_activation=False,
                    is_awq=is_awq,
                )
                with (
                    patch.dict(
                        os.environ,
                        {"SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16": "0"},
                    ),
                    patch.object(
                        modelopt_quant,
                        "get_fp4_gemm_runner_backend",
                        return_value=Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL,
                    ),
                ):
                    layer = ColumnParallelLinear(
                        input_size=16,
                        output_size=16,
                        bias=False,
                        params_dtype=torch.bfloat16,
                        quant_config=config,
                        parallel_group="replicated",
                    )
                    self.assertIsInstance(layer.quant_method, ModelOptFp4LinearMethod)
                    self.assertEqual(layer.quant_method.quant_mode, "w4a4")
                    layer._accepts_prequantized_fp4 = True
                    layer.weight_scale_interleaved = torch.zeros(
                        (128, 4), dtype=torch.float8_e4m3fn
                    )
                    layer.alpha = torch.ones(1, dtype=torch.float32)

                    expected = torch.full((2, 16), 3.0, dtype=torch.bfloat16)
                    with patch.object(
                        modelopt_quant,
                        "fp4_gemm",
                        return_value=expected,
                    ):
                        if is_awq:
                            with self.assertRaisesRegex(ValueError, "pre_quant_scale"):
                                layer.quant_method.apply(layer, (x_fp4, x_sf))
                        else:
                            out = layer.quant_method.apply(layer, (x_fp4, x_sf))
                            torch.testing.assert_close(out, expected)

    def test_nvfp4_awq_disables_deepseek_v2_shared_expert_swiglu_fusion(self):
        """SM100 shared-expert NVFP4 GEMM+SwiGLU fusion must stay disabled for NVFP4_AWQ."""
        hf_config = SimpleNamespace(
            model_type="deepseek_v3",
            hidden_size=128,
            moe_intermediate_size=64,
            n_shared_experts=1,
            n_routed_experts=2,
            num_experts_per_tok=1,
            routed_scaling_factor=1.0,
            n_group=1,
            topk_group=1,
            norm_topk_prob=True,
            scoring_func="sigmoid",
            topk_method="noaux_tc",
            hidden_act="silu",
            architectures=["DeepseekV3ForCausalLM"],
        )

        for is_awq, expected_fused in ((False, True), (True, False)):
            with self.subTest(is_awq=is_awq):
                # Exclude routed experts so only shared_experts use NVFP4 linears.
                quant_config = ModelOptFp4Config(
                    is_checkpoint_nvfp4_serialized=True,
                    group_size=16,
                    exclude_modules=["experts"],
                    packed_modules_mapping={},
                    use_per_token_activation=False,
                    is_awq=is_awq,
                )
                with (
                    patch.dict(
                        os.environ,
                        {"SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16": "0"},
                    ),
                    get_context().override_server_args(
                        model_path="dummy", device="cpu"
                    ),
                    get_parallel().override(
                        tp_size=1,
                        tp_rank=0,
                        attn_tp_size=1,
                        attn_tp_rank=0,
                        moe_tp_size=1,
                        moe_tp_rank=0,
                        moe_ep_size=1,
                        moe_ep_rank=0,
                    ),
                    get_flags().moe.override(
                        runner_backend=MoeRunnerBackend.TRITON,
                        a2a_backend=MoeA2ABackend.NONE,
                    ),
                    override_platform(is_blackwell=True, is_sm100=True),
                    patch.object(
                        modelopt_quant,
                        "get_fp4_gemm_runner_backend",
                        return_value=Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL,
                    ),
                    patch(
                        "sglang.srt.layers.quantization.fp4_utils.get_fp4_gemm_runner_backend",
                        return_value=Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL,
                    ),
                ):
                    moe = DeepseekV2MoE(
                        config=hf_config,
                        layer_id=0,
                        quant_config=quant_config,
                        prefix="model.layers.0.mlp",
                    )

                self.assertIsInstance(
                    moe.shared_experts.gate_up_proj.quant_method,
                    ModelOptFp4LinearMethod,
                )
                self.assertEqual(
                    moe.shared_experts.gate_up_proj.quant_method.quant_mode,
                    "w4a4",
                )
                self.assertIsInstance(
                    moe.shared_experts.down_proj.quant_method,
                    ModelOptFp4LinearMethod,
                )
                self.assertEqual(
                    getattr(
                        moe.shared_experts,
                        "_enable_nvfp4_gemm_swiglu_fusion",
                        False,
                    ),
                    expected_fused,
                )
                self.assertEqual(
                    getattr(
                        moe.shared_experts.gate_up_proj,
                        "_interleave_for_swiglu_fusion",
                        False,
                    ),
                    expected_fused,
                )
                self.assertEqual(
                    getattr(
                        moe.shared_experts.down_proj,
                        "_accepts_prequantized_fp4",
                        False,
                    ),
                    expected_fused,
                )

    def test_fuse_qkv_a_proj_tensors_preserves_1d_pre_quant_scale(self):
        """MLA QKV fusion must preserve identical 1D pre_quant_scale instead of concatenating."""
        awq_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            packed_modules_mapping={},
            use_per_token_activation=False,
            is_awq=True,
        )
        name = "model.layers.0.self_attn.q_a_proj.pre_quant_scale"
        scale = torch.arange(1, 33, dtype=torch.bfloat16)

        fused = fuse_qkv_a_proj_tensors(
            name,
            q_a=scale,
            kv_a=scale.clone(),
            quant_config=awq_config,
        )
        self.assertEqual(fused.shape, (32,))
        torch.testing.assert_close(fused, scale)

        fused_linear = ReplicatedLinear(
            input_size=32,
            output_size=48,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=awq_config,
        )
        fused_linear.pre_quant_scale.weight_loader(fused_linear.pre_quant_scale, fused)
        torch.testing.assert_close(fused_linear.pre_quant_scale, scale)

        for bad_q, bad_kv in (
            (scale, scale * 2),
            (scale, scale[:16]),
            (scale, scale.to(torch.float32)),
            (scale.reshape(4, 8), scale.reshape(4, 8).clone()),
        ):
            with self.assertRaisesRegex(ValueError, "pre_quant_scale"):
                fuse_qkv_a_proj_tensors(
                    name,
                    q_a=bad_q,
                    kv_a=bad_kv,
                    quant_config=awq_config,
                )

        q_w = torch.ones((16, 16), dtype=torch.uint8)
        kv_w = torch.full((32, 16), 2, dtype=torch.uint8)
        fused_w = fuse_qkv_a_proj_tensors(
            "model.layers.0.self_attn.q_a_proj.weight",
            q_a=q_w,
            kv_a=kv_w,
            quant_config=awq_config,
        )
        self.assertEqual(fused_w.shape, (48, 16))


if __name__ == "__main__":
    unittest.main()
