import json
import tempfile
import unittest
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization.gptq.gptq import (
    GPTQConfig,
    GPTQLinearMethod,
    GPTQMarlinConfig,
    GPTQMarlinLinearMethod,
    GPTQMarlinMoEMethod,
)
from sglang.srt.layers.quantization.marlin_utils import (
    check_marlin_supports_layer,
    verify_marlin_supports_layer,
)
from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config, MoeWNA16Method
from sglang.srt.layers.quantization.unquant import (
    UnquantizedFusedMoEMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.layers.quantization.utils import (
    get_dynamic_override,
    validate_quant_param_compatibility,
)
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.model_loader.weight_utils import (
    get_quant_config,
    inspect_safetensors_tensor_names,
)
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2ForCausalLM
from sglang.srt.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5GatedDeltaNet,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeForConditionalGeneration,
)
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.models.qwen3_next import Qwen3NextForCausalLM, Qwen3NextModel
from sglang.srt.models.qwen3_next_mtp import Qwen3NextForCausalLMMTP
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_context,
    get_parallel,
    publish,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _make_gptq_marlin_config(dynamic=None, packed_modules_mapping=None):
    return GPTQMarlinConfig(
        weight_bits=4,
        group_size=128,
        desc_act=False,
        is_sym=True,
        lm_head_quantized=False,
        dynamic={} if dynamic is None else dynamic,
        full_config={},
        packed_modules_mapping=packed_modules_mapping,
    )


def _make_dummy_loader_module(
    proj_module,
    prefix="model.layers.0.linear_attn.in_proj_ba",
    unused_checkpoint_weight=None,
):
    class _DummyModel(torch.nn.Module):
        # Reuse the production predicates called by the unbound loaders below.
        is_unused_checkpoint_weight = staticmethod(
            unused_checkpoint_weight or Qwen3_5ForCausalLM.is_unused_checkpoint_weight
        )
        _is_unused_checkpoint_weight = staticmethod(
            Qwen3NextForCausalLM._is_unused_checkpoint_weight
        )

        def __init__(self):
            super().__init__()
            parts = prefix.split(".")
            cur = self
            for part in parts[:-1]:
                child = getattr(cur, part, None)
                if child is None:
                    child = torch.nn.Module()
                    setattr(cur, part, child)
                cur = child
            setattr(cur, parts[-1], proj_module)

            self.config = SimpleNamespace(
                num_experts=0,
                tie_word_embeddings=False,
                encoder_only=False,
            )
            self.pp_group = SimpleNamespace(is_last_rank=False)
            self.enable_shared_expert_fusion = False
            self.num_fused_shared_experts = 0
            self.pooler = None

    return _DummyModel()


def _make_dummy_deepseek_moe_module(moe, num_routed_experts=2):
    """A DeepSeek-shaped module tree whose only MoE block is ``moe``.

    ``DeepseekV2WeightLoaderMixin.do_load_weights`` reads ``config``,
    ``pp_group`` and ``num_fused_shared_experts`` off the model and walks
    ``model.layers`` for its post-load pass.
    """

    class _DummyDeepseekModel(torch.nn.Module, DeepseekV2WeightLoaderMixin):
        def __init__(self):
            super().__init__()
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.mlp.experts = moe
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([layer])
            self.model.start_layer = 0
            self.model.end_layer = 1
            self.config = SimpleNamespace(
                n_routed_experts=num_routed_experts,
                num_hidden_layers=1,
                tie_word_embeddings=False,
                encoder_only=False,
            )
            self.pp_group = SimpleNamespace(is_last_rank=False)
            self.quant_config = moe.quant_config
            self.num_fused_shared_experts = moe.num_fused_shared_experts

    return _DummyDeepseekModel()


class TestQwen35GdnGptqUnquantFallback(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(
            ServerArgs(model_path="dummy", device="cpu"),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )
        get_parallel().override_permanently(tp_group=None, attn_tp_group=None)
        self.addCleanup(reset_context)
        self.quant_config = _make_gptq_marlin_config()

    def test_get_dynamic_override_fused_shards_strict_validation(self):
        """Verify fused negative exclusions require all shards (or the fused name) and reject mixed precision."""
        # Excluded via all anchored shards (cannot accidentally match the fused name)
        config_all_shards = _make_gptq_marlin_config(
            dynamic={
                "-:.*in_proj_b$": {},
                "-:.*in_proj_a$": {},
                "-:.*in_proj_qkv$": {},
                "-:.*in_proj_z$": {},
            }
        )
        self.assertFalse(
            get_dynamic_override(
                config_all_shards, "model.layers.0.linear_attn.in_proj_ba"
            )
        )
        self.assertFalse(
            get_dynamic_override(
                config_all_shards, "model.layers.0.linear_attn.in_proj_qkvz"
            )
        )

        # Excluded via fused name directly
        config_fused = _make_gptq_marlin_config(dynamic={"-:.*in_proj_ba.*": {}})
        self.assertFalse(
            get_dynamic_override(config_fused, "model.layers.0.linear_attn.in_proj_ba")
        )

        # Partial exclusion: only in_proj_z excluded -> must NOT mark in_proj_qkv unquantized
        mixed_qkvz = _make_gptq_marlin_config(dynamic={"-:.*in_proj_z$": {}})
        with self.assertRaisesRegex(ValueError, "All shards of fused layers"):
            get_dynamic_override(mixed_qkvz, "model.layers.0.linear_attn.in_proj_qkvz")

        # Partial exclusion: only in_proj_b excluded -> must reject mixed precision
        mixed_ba = _make_gptq_marlin_config(dynamic={"-:.*in_proj_b$": {}})
        with self.assertRaisesRegex(ValueError, "All shards of fused layers"):
            get_dynamic_override(mixed_ba, "model.layers.0.linear_attn.in_proj_ba")

        # Mixed positive overrides across shards -> must reject
        mixed_pos = _make_gptq_marlin_config(
            dynamic={"+:.*in_proj_qkv$": {"group_size": 32}}
        )
        with self.assertRaisesRegex(ValueError, "mixed dynamic quantization overrides"):
            get_dynamic_override(mixed_pos, "model.layers.0.linear_attn.in_proj_qkvz")

        # Matching positive overrides across all shards -> succeeds
        consistent_pos = _make_gptq_marlin_config(
            dynamic={
                "+:.*in_proj_qkv$": {"group_size": 32},
                "+:.*in_proj_z$": {"group_size": 32},
            }
        )
        self.assertEqual(
            get_dynamic_override(
                consistent_pos,
                "model.layers.0.linear_attn.in_proj_qkvz",
                "group_size",
                128,
            ),
            32,
        )

    def test_gptq_marlin_is_linear_unquantized(self):
        """Verify is_linear_unquantized uses dynamic rules or checkpoint manifest rather than LinearBase(1, 1)."""
        self.assertFalse(
            self.quant_config.is_linear_unquantized("model.layers.0.self_attn.q_proj")
        )
        config = _make_gptq_marlin_config(
            dynamic={"-:.*in_proj_b$": {}, "-:.*in_proj_a$": {}}
        )
        self.assertTrue(
            config.is_linear_unquantized("model.layers.0.linear_attn.in_proj_ba")
        )
        self.assertFalse(
            config.is_linear_unquantized("model.layers.0.self_attn.q_proj")
        )

        # Partial exclusion must still fail loudly here too.
        partial_config = _make_gptq_marlin_config(dynamic={"-:.*in_proj_b$": {}})
        with self.assertRaises(ValueError):
            partial_config.is_linear_unquantized(
                "model.layers.0.linear_attn.in_proj_ba"
            )

    def test_check_marlin_supports_layer_tile_indivisible(self):
        """Verify check_marlin_supports_layer checks partition shape against Marlin tiles."""
        layer_96 = MergedColumnParallelLinear(
            input_size=5120,
            output_sizes=[48, 48],
            bias=False,
            quant_config=None,
            parallel_group="tp",
        )
        self.assertFalse(check_marlin_supports_layer(layer_96, group_size=128))

        layer_128 = ColumnParallelLinear(
            input_size=5120,
            output_size=128,
            bias=False,
            quant_config=None,
            parallel_group="tp",
        )
        self.assertTrue(check_marlin_supports_layer(layer_128, group_size=128))

    def test_check_marlin_supports_layer_resolves_parallel_group_pre_init(self):
        """Verify check_marlin_supports_layer resolves per-layer tp_group before partition attrs exist."""
        reset_context()
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=4, attn_dp_size=2),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )
        get_parallel().override_permanently(tp_group=None, attn_tp_group=None)

        # Simulate pre-create_weights state during LinearBase.__init__.
        col_attn_tp = ColumnParallelLinear(
            input_size=5120,
            output_size=128,
            bias=False,
            quant_config=None,
            parallel_group="attn_tp",
        )
        del col_attn_tp.output_size_per_partition
        self.assertTrue(check_marlin_supports_layer(col_attn_tp, group_size=128))

        col_tp = ColumnParallelLinear(
            input_size=5120,
            output_size=128,
            bias=False,
            quant_config=None,
            parallel_group="tp",
        )
        del col_tp.output_size_per_partition
        self.assertFalse(check_marlin_supports_layer(col_tp, group_size=128))

        col_replicated = ColumnParallelLinear(
            input_size=5120,
            output_size=128,
            bias=False,
            quant_config=None,
            parallel_group="replicated",
        )
        del col_replicated.output_size_per_partition
        self.assertTrue(check_marlin_supports_layer(col_replicated, group_size=128))

        row_attn_tp = RowParallelLinear(
            input_size=256,
            output_size=128,
            bias=False,
            reduce_results=False,
            quant_config=None,
            parallel_group="attn_tp",
        )
        del row_attn_tp.input_size_per_partition
        self.assertTrue(check_marlin_supports_layer(row_attn_tp, group_size=128))

        row_tp = RowParallelLinear(
            input_size=256,
            output_size=128,
            bias=False,
            reduce_results=False,
            quant_config=None,
            parallel_group="tp",
        )
        del row_tp.input_size_per_partition
        self.assertFalse(check_marlin_supports_layer(row_tp, group_size=128))

    def test_gptq_marlin_rejects_quantized_incompatible_shape_without_exclusions(self):
        """Quantized layers with Marlin-incompatible TP partitions must raise instead of falling back to BF16."""
        layer_96 = MergedColumnParallelLinear(
            input_size=5120,
            output_sizes=[48, 48],
            bias=False,
            quant_config=None,
            parallel_group="tp",
        )
        with self.assertRaisesRegex(ValueError, "incompatible with GPTQMarlin"):
            self.quant_config.get_quant_method(
                layer_96, prefix="model.layers.0.linear_attn.in_proj_ba"
            )

        # Quantized 64-head in_proj_ba at TP=4 (32 per rank) must fail loudly rather than
        # allocating an uninitialized BF16 parameter that skips .qweight/.scales loading.
        reset_context()
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=4, attn_dp_size=2),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )
        get_parallel().override_permanently(tp_group=None, attn_tp_group=None)
        with self.assertRaisesRegex(ValueError, "incompatible with GPTQMarlin"):
            MergedColumnParallelLinear(
                input_size=5120,
                output_sizes=[64, 64],
                bias=False,
                quant_config=self.quant_config,
                parallel_group="tp",
                prefix="model.layers.0.linear_attn.in_proj_ba",
            )

        # Compatible quantized layer succeeds (256 / TP=4 = 64); full negative
        # dynamic rules bypass Marlin check; positive overrides apply before
        # verify_marlin_supports_layer.
        layer_256 = ColumnParallelLinear(
            input_size=5120,
            output_size=256,
            bias=False,
            quant_config=None,
            parallel_group="tp",
        )
        quant_method = self.quant_config.get_quant_method(
            layer_256, prefix="model.layers.0.self_attn.o_proj"
        )
        self.assertIsInstance(quant_method, GPTQMarlinLinearMethod)

        dyn_config = _make_gptq_marlin_config(
            dynamic={
                "-:.*in_proj_b$": {},
                "-:.*in_proj_a$": {},
                "+:.*qkv_proj.*": {"group_size": 32},
            }
        )
        with patch(
            "sglang.srt.layers.quantization.marlin_utils.verify_marlin_supports_layer",
            wraps=verify_marlin_supports_layer,
        ) as mock_verify:
            skipped = dyn_config.get_quant_method(
                layer_96, prefix="model.layers.0.linear_attn.in_proj_ba"
            )
            self.assertIsInstance(skipped, UnquantizedLinearMethod)
            mock_verify.assert_not_called()

            overridden = dyn_config.get_quant_method(
                layer_256, prefix="model.layers.0.self_attn.qkv_proj"
            )
            self.assertIsInstance(overridden, GPTQMarlinLinearMethod)
            self.assertEqual(overridden.quant_config.group_size, 32)
            mock_verify.assert_called_once_with(
                layer_256, 32, prefix="model.layers.0.self_attn.qkv_proj"
            )

    def test_checkpoint_manifest_drives_gptq_unquant_init(self):
        """End-to-end get_quant_config detects dense vs quantized shards from safetensors metadata (#38854)."""
        # Case 1: #38854-style checkpoint whose `dynamic` omits `in_proj_b`/`in_proj_a`,
        # while `model.safetensors.index.json` stores them as BF16 `.weight`.
        quant_dict = {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": 128,
            "desc_act": False,
            "sym": True,
            "dynamic": {},
        }
        with tempfile.TemporaryDirectory() as model_path:
            Path(model_path, "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.layers.0.linear_attn.in_proj_b.weight": "shard0.safetensors",
                            "model.layers.0.linear_attn.in_proj_a.weight": "shard0.safetensors",
                            "model.layers.0.linear_attn.in_proj_qkv.qweight": "shard0.safetensors",
                            "model.layers.0.linear_attn.in_proj_z.qweight": "shard0.safetensors",
                            "model.layers.0.self_attn.q_proj.qweight": "shard0.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            model_config = SimpleNamespace(
                quantization="gptq_marlin",
                hf_config=PretrainedConfig(quantization_config=dict(quant_dict)),
                model_path=model_path,
                revision=None,
                is_draft_model=False,
                is_draft_quantization_explicit=False,
            )
            quant_config = get_quant_config(
                model_config, LoadConfig(), Qwen3_5ForCausalLM.packed_modules_mapping
            )

        self.assertIsInstance(quant_config, GPTQMarlinConfig)
        # deepcopy stays O(1) by sharing immutable manifest instance
        self.assertIs(
            deepcopy(quant_config)._checkpoint_tensor_manifest,
            quant_config._checkpoint_tensor_manifest,
        )
        # Wrapper prefix canonicalization handles text/VLM/leading-dot prefixes without hitting MTP
        for runtime_prefix in (
            "model.layers.0.linear_attn.in_proj_ba",
            ".layers.0.linear_attn.in_proj_ba",
            "model.language_model.layers.0.linear_attn.in_proj_ba",
        ):
            self.assertTrue(quant_config.is_linear_unquantized(runtime_prefix))
        self.assertFalse(
            quant_config.is_linear_unquantized(
                "model.layers.0.linear_attn.in_proj_qkvz"
            )
        )
        self.assertFalse(
            quant_config.is_linear_unquantized("mtp.layers.0.linear_attn.in_proj_ba")
        )

        # Mapper propagation preserves match when model uses HfToSglang mapper
        quant_config.apply_weight_name_mapper(
            WeightsMapper(orig_to_new_prefix={"model.": "language_model.model."})
        )
        self.assertTrue(
            quant_config.is_linear_unquantized(
                "language_model.model.layers.0.linear_attn.in_proj_ba"
            )
        )

        # Even at TP=4 with 64 heads (partition=32) or TP=1 with 48 heads (partition=96),
        # checkpoint-dense in_proj_ba is instantiated as UnquantizedLinearMethod.
        reset_context()
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=4, attn_dp_size=2),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )
        get_parallel().override_permanently(tp_group=None, attn_tp_group=None)
        ba_tp4 = Qwen3_5GatedDeltaNet.create_ba_proj(
            None,
            hidden_size=5120,
            num_v_heads=64,
            quant_config=quant_config,
            prefix="model.layers.0.linear_attn.in_proj_ba",
            parallel_group="tp",
        )
        self.assertIsInstance(ba_tp4.quant_method, UnquantizedLinearMethod)
        self.assertEqual(ba_tp4.weight.shape, (32, 5120))

        # Case 2: quantize_config.json path + single model.safetensors header read,
        # plus direct GPTQConfig (non-Marlin) verification.
        with tempfile.TemporaryDirectory() as model_path:
            Path(model_path, "quantize_config.json").write_text(
                json.dumps(
                    {
                        "bits": 4,
                        "group_size": 128,
                        "desc_act": False,
                        "sym": True,
                    }
                ),
                encoding="utf-8",
            )
            save_file(
                {
                    "model.layers.0.linear_attn.in_proj_ba.weight": torch.zeros(1, 1),
                    "model.layers.0.self_attn.q_proj.qweight": torch.zeros(
                        1, 1, dtype=torch.int32
                    ),
                },
                str(Path(model_path) / "model.safetensors"),
            )
            model_config = SimpleNamespace(
                quantization="gptq_marlin",
                hf_config=PretrainedConfig(architectures=["Qwen3_5ForCausalLM"]),
                model_path=model_path,
                revision=None,
                is_draft_model=False,
                is_draft_quantization_explicit=False,
            )
            file_cfg = get_quant_config(
                model_config, LoadConfig(), Qwen3_5ForCausalLM.packed_modules_mapping
            )
            tensor_names = inspect_safetensors_tensor_names(model_path)

        self.assertIsInstance(file_cfg, GPTQMarlinConfig)
        self.assertTrue(
            file_cfg.is_linear_unquantized("model.layers.0.linear_attn.in_proj_ba")
        )
        self.assertFalse(
            file_cfg.is_linear_unquantized("model.layers.0.self_attn.q_proj")
        )

        gptq_cfg = GPTQConfig.from_config(
            {
                "bits": 4,
                "group_size": 128,
                "desc_act": False,
                "packed_modules_mapping": Qwen3_5ForCausalLM.packed_modules_mapping,
            }
        )
        gptq_cfg.set_checkpoint_tensor_names(tensor_names)
        layer_96 = MergedColumnParallelLinear(
            input_size=5120,
            output_sizes=[48, 48],
            bias=False,
            quant_config=None,
            parallel_group="tp",
        )
        self.assertIsInstance(
            gptq_cfg.get_quant_method(
                layer_96, prefix="model.layers.0.linear_attn.in_proj_ba"
            ),
            UnquantizedLinearMethod,
        )
        self.assertIsInstance(
            gptq_cfg.get_quant_method(
                layer_96, prefix="model.layers.0.self_attn.q_proj"
            ),
            GPTQLinearMethod,
        )

        # Case 3: Mixed dense/quantized fused shards in checkpoint must raise ValueError.
        mixed_manifest_cfg = _make_gptq_marlin_config(
            packed_modules_mapping=Qwen3_5ForCausalLM.packed_modules_mapping
        )
        mixed_manifest_cfg.set_checkpoint_tensor_names(
            {
                "model.layers.0.linear_attn.in_proj_b.qweight",
                "model.layers.0.linear_attn.in_proj_a.weight",
            }
        )
        with self.assertRaisesRegex(ValueError, "mixed dense and quantized shards"):
            mixed_manifest_cfg.get_quant_method(
                layer_96, prefix="model.layers.0.linear_attn.in_proj_ba"
            )

        # Case 4: Quantized shards at TP=4 must raise instead of falling back to BF16.
        quant_manifest_cfg = _make_gptq_marlin_config(
            packed_modules_mapping=Qwen3_5ForCausalLM.packed_modules_mapping
        )
        quant_manifest_cfg.set_checkpoint_tensor_names(
            {
                "model.layers.0.linear_attn.in_proj_b.qweight",
                "model.layers.0.linear_attn.in_proj_a.qweight",
            }
        )
        with self.assertRaisesRegex(ValueError, "incompatible with GPTQMarlin"):
            Qwen3_5GatedDeltaNet.create_ba_proj(
                None,
                hidden_size=5120,
                num_v_heads=64,
                quant_config=quant_manifest_cfg,
                prefix="model.layers.0.linear_attn.in_proj_ba",
                parallel_group="tp",
            )

        # Case 5: Remote path with dummy load_format must not attempt Hub network calls.
        with (
            patch(
                "sglang.srt.model_loader.weight_utils.hf_hub_download"
            ) as mock_download,
            patch("sglang.srt.model_loader.weight_utils.HfFileSystem") as mock_fs,
        ):
            self.assertIsNone(
                inspect_safetensors_tensor_names(
                    "org/nonexistent-qwen35-test",
                    local_files_only=(LoadFormat.DUMMY == LoadFormat.DUMMY),
                )
            )
            mock_download.assert_not_called()
            mock_fs.assert_not_called()

    def test_load_weights_rejects_quant_precision_mismatch(self):
        """Verify load_weights fails loudly when checkpoint tensors conflict with dense/quantized params."""
        # Direct helper checks (including PP-missing layer safety)
        dense_params = {
            "model.layers.0.linear_attn.in_proj_ba.weight": torch.nn.Parameter(
                torch.empty(96, 256)
            )
        }
        quant_params = {
            "model.layers.0.linear_attn.in_proj_ba.qweight": torch.nn.Parameter(
                torch.empty(32, 128, dtype=torch.int32), requires_grad=False
            )
        }
        for suffix in ("qweight", "qzeros", "scales", "g_idx"):
            with self.assertRaisesRegex(
                ValueError, "Incompatible quantized checkpoint shard"
            ):
                validate_quant_param_compatibility(
                    f"model.layers.0.linear_attn.in_proj_ba.{suffix}", dense_params
                )
        with self.assertRaisesRegex(ValueError, "Incompatible dense checkpoint shard"):
            validate_quant_param_compatibility(
                "model.layers.0.linear_attn.in_proj_ba.weight", quant_params
            )
        # Missing layers (e.g. owned by another PP stage) must NOT raise.
        validate_quant_param_compatibility(
            "model.layers.99.linear_attn.in_proj_ba.qweight", dense_params
        )

        # Model load_weights paths (split shards + unified tensors, dense vs quantized)
        dense_ba = MergedColumnParallelLinear(
            input_size=256,
            output_sizes=[48, 48],
            bias=False,
            quant_config=None,
            parallel_group="tp",
            prefix="model.layers.0.linear_attn.in_proj_ba",
        )
        with patch(
            "sglang.srt.layers.quantization.gptq.schemes.gptq_marlin.verify_marlin_supported"
        ):
            quant_ba = MergedColumnParallelLinear(
                input_size=256,
                output_sizes=[64, 64],
                bias=False,
                quant_config=self.quant_config,
                parallel_group="tp",
                prefix="model.layers.0.linear_attn.in_proj_ba",
            )

        dense_loaders = (
            Qwen3_5ForCausalLM.load_weights,
            Qwen3_5MoeForCausalLM.load_weights,
            Qwen3_5ForConditionalGeneration.load_weights,
            Qwen3_5MoeForConditionalGeneration.load_weights,
            Qwen3NextForCausalLM.load_weights,
        )
        for loader_fn in dense_loaders:
            with self.subTest(
                loader=loader_fn.__qualname__, case="split_qweight_to_dense"
            ):
                mod = _make_dummy_loader_module(dense_ba)
                with self.assertRaisesRegex(ValueError, "Incompatible quantized"):
                    loader_fn(
                        mod,
                        [
                            (
                                "model.layers.0.linear_attn.in_proj_b.qweight",
                                torch.zeros(32, 48, dtype=torch.int32),
                            )
                        ],
                    )
            with self.subTest(
                loader=loader_fn.__qualname__, case="unified_qweight_to_dense"
            ):
                mod = _make_dummy_loader_module(dense_ba)
                with self.assertRaisesRegex(ValueError, "Incompatible quantized"):
                    loader_fn(
                        mod,
                        [
                            (
                                "model.layers.0.linear_attn.in_proj_ba.qweight",
                                torch.zeros(32, 96, dtype=torch.int32),
                            )
                        ],
                    )
            with self.subTest(
                loader=loader_fn.__qualname__, case="split_weight_to_quant"
            ):
                mod = _make_dummy_loader_module(quant_ba)
                with self.assertRaisesRegex(ValueError, "Incompatible dense"):
                    loader_fn(
                        mod,
                        [
                            (
                                "model.layers.0.linear_attn.in_proj_b.weight",
                                torch.zeros(64, 256),
                            )
                        ],
                    )
            with self.subTest(
                loader=loader_fn.__qualname__, case="unified_weight_to_quant"
            ):
                mod = _make_dummy_loader_module(quant_ba)
                with self.assertRaisesRegex(ValueError, "Incompatible dense"):
                    loader_fn(
                        mod,
                        [
                            (
                                "model.layers.0.linear_attn.in_proj_ba.weight",
                                torch.zeros(128, 256),
                            )
                        ],
                    )

    def test_qwen3_5_gdn_gptq_in_proj_qkv_split_loading_gpu_and_cpu(self):
        """Qwen3_5GatedDeltaNet binds qweight/qzeros/scales/g_idx and loads split in_proj_qkv safely on GPU and CPU."""
        hidden_size = 128
        output_sizes = [128, 128, 256, 256]  # total=768, qkv=512, packed(4bit)=8
        gptq_cfg = GPTQConfig(
            weight_bits=4,
            group_size=128,
            desc_act=False,
            lm_head_quantized=False,
            dynamic={},
        )

        for cpu_mode in (False, True):
            with (
                self.subTest(cpu_mode=cpu_mode),
                patch(
                    "sglang.srt.layers.quantization.gptq.schemes.gptq_linear.GPTQLinearScheme._init_kernel",
                    return_value=SimpleNamespace(),
                ),
                patch("sglang.srt.models.qwen3_5._is_cpu", cpu_mode),
                patch("sglang.srt.layers.linear._is_cpu", cpu_mode),
                patch("sglang.srt.layers.parameter._is_cpu", cpu_mode),
            ):
                proj = MergedColumnParallelLinear(
                    input_size=hidden_size,
                    output_sizes=output_sizes,
                    bias=False,
                    quant_config=gptq_cfg,
                    parallel_group="tp",
                    prefix="model.layers.0.linear_attn.in_proj_qkvz",
                )
                Qwen3_5GatedDeltaNet._bind_packed_weight_loaders(proj)

                qkv_qweight = torch.arange(
                    (hidden_size // 8) * 512, dtype=torch.int32
                ).reshape(hidden_size // 8, 512)
                z_qweight = torch.arange(
                    (hidden_size // 8) * 256, dtype=torch.int32
                ).reshape(hidden_size // 8, 256)
                qkv_qzeros = torch.arange(64, dtype=torch.int32).reshape(1, 64) + 100
                z_qzeros = torch.arange(32, dtype=torch.int32).reshape(1, 32) + 200
                qkv_scales = torch.arange(512, dtype=torch.float16).reshape(1, 512)
                z_scales = torch.arange(256, dtype=torch.float16).reshape(1, 256) + 10
                qkv_g_idx = torch.zeros(hidden_size, dtype=torch.int32)

                proj.qweight.weight_loader(proj.qweight, qkv_qweight, (0, 1, 2))
                proj.qweight.weight_loader(proj.qweight, z_qweight, 3)
                proj.qzeros.weight_loader(proj.qzeros, qkv_qzeros, (0, 1, 2))
                proj.qzeros.weight_loader(proj.qzeros, z_qzeros, 3)
                proj.scales.weight_loader(proj.scales, qkv_scales, (0, 1, 2))
                proj.scales.weight_loader(proj.scales, z_scales, 3)
                proj.g_idx.weight_loader(proj.g_idx, qkv_g_idx, (0, 1, 2))

                self.assertTrue(torch.equal(proj.qweight[:, :512], qkv_qweight))
                self.assertTrue(torch.equal(proj.qweight[:, 512:], z_qweight))
                self.assertTrue(torch.equal(proj.qzeros[:, :64], qkv_qzeros))
                self.assertTrue(torch.equal(proj.qzeros[:, 64:], z_qzeros))
                self.assertTrue(torch.equal(proj.scales[:, :512], qkv_scales))
                self.assertTrue(torch.equal(proj.scales[:, 512:], z_scales))
                self.assertTrue(torch.equal(proj.g_idx.data, qkv_g_idx))

        # Direct _load_fused_module_from_checkpoint check on CPU with qzeros (Qwen3Next path)
        with (
            patch(
                "sglang.srt.layers.quantization.gptq.schemes.gptq_linear.GPTQLinearScheme._init_kernel",
                return_value=SimpleNamespace(),
            ),
            patch("sglang.srt.layers.linear._is_cpu", True),
            patch("sglang.srt.layers.parameter._is_cpu", True),
        ):
            proj_next = MergedColumnParallelLinear(
                input_size=hidden_size,
                output_sizes=output_sizes,
                bias=False,
                quant_config=gptq_cfg,
                parallel_group="tp",
                prefix="model.layers.0.linear_attn.in_proj_qkvz",
            )
            qkv_qzeros = torch.arange(64, dtype=torch.int32).reshape(1, 64) + 100
            proj_next.qzeros.weight_loader(proj_next.qzeros, qkv_qzeros, (0, 1, 2))
            self.assertTrue(torch.equal(proj_next.qzeros[:, :64], qkv_qzeros))

        # 3-bit Fraction split sizes must return integer values
        mock_mod = SimpleNamespace(output_sizes=[96, 96, 192, 192])
        mock_param = SimpleNamespace(
            packed_dim=1, output_dim=1, packed_factor=Fraction(32, 3)
        )
        split_sizes = Qwen3_5GatedDeltaNet._get_split_sizes_for_param(
            mock_mod, mock_param, (0, 1, 2)
        )
        self.assertEqual(split_sizes, [9, 9, 18])
        self.assertTrue(all(type(s) is int for s in split_sizes))

    def test_moe_wna16_config_gptq_manifest_and_dynamic(self):
        """MoeWNA16Config propagates checkpoint manifest/mapper/dynamic rules for GPTQ and skips manifest for AWQ."""
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        cfg = MoeWNA16Config.from_config(
            {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "desc_act": False,
                "sym": True,
                "packed_modules_mapping": Qwen3_5ForCausalLM.packed_modules_mapping,
            }
        )
        self.assertTrue(cfg.uses_checkpoint_tensor_manifest)
        cfg.set_checkpoint_tensor_names(
            {
                "model.layers.0.linear_attn.in_proj_b.weight",
                "model.layers.0.linear_attn.in_proj_a.weight",
                "model.layers.0.self_attn.q_proj.qweight",
            }
        )
        cfg.apply_weight_name_mapper(
            WeightsMapper(orig_to_new_prefix={"model.": "language_model.model."})
        )
        self.assertTrue(
            cfg.is_linear_unquantized(
                "language_model.model.layers.0.linear_attn.in_proj_ba"
            )
        )
        self.assertFalse(
            cfg.is_linear_unquantized("language_model.model.layers.0.self_attn.q_proj")
        )

        ba_layer = MergedColumnParallelLinear(
            input_size=256,
            output_sizes=[48, 48],
            bias=False,
            quant_config=None,
            parallel_group="tp",
        )
        self.assertIsInstance(
            cfg.get_quant_method(
                ba_layer, "language_model.model.layers.0.linear_attn.in_proj_ba"
            ),
            UnquantizedLinearMethod,
        )

        # FusedMoE still resolves to MoeWNA16Method (including AutoRound dicts missing desc_act)
        autoround_cfg = MoeWNA16Config.from_config(
            {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "sym": True,
                "lm_head": False,
            }
        )
        # Through the real entry point: ``FusedMoE.__init__`` resolves the quant
        # method, so a field this config reads that the class does not set fails
        # here instead of passing against a stand-in.
        moe = FusedMoE(
            num_experts=1,
            hidden_size=256,
            intermediate_size=256,
            layer_id=0,
            quant_config=autoround_cfg,
            prefix="model.layers.0.mlp.experts",
        )
        self.assertIsInstance(moe.quant_method, MoeWNA16Method)

        with patch(
            "sglang.srt.layers.quantization.moe_wna16.GPTQMarlinConfig.is_gptq_marlin_compatible",
            return_value=True,
        ):
            marlin_cfg = MoeWNA16Config.from_config(
                {
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": 128,
                    "desc_act": False,
                    "sym": True,
                    "packed_modules_mapping": Qwen3_5ForCausalLM.packed_modules_mapping,
                }
            )
        self.assertTrue(marlin_cfg.use_marlin)
        self.assertIsInstance(marlin_cfg._get_gptq_config(), GPTQMarlinConfig)
        marlin_cfg.set_checkpoint_tensor_names(
            {
                "model.layers.0.linear_attn.in_proj_b.weight",
                "model.layers.0.linear_attn.in_proj_a.weight",
                "model.layers.0.self_attn.q_proj.qweight",
            }
        )
        self.assertTrue(
            marlin_cfg.is_linear_unquantized("model.layers.0.linear_attn.in_proj_ba")
        )
        # Incompatible quantized BA still fails loudly under MoeWNA16 + Marlin
        with self.assertRaisesRegex(ValueError, "incompatible with GPTQMarlin"):
            marlin_cfg.get_quant_method(
                ba_layer, "model.layers.0.linear_attn.in_proj_qkvz"
            )

        with patch(
            "sglang.srt.layers.quantization.moe_wna16.get_device_capability",
            return_value=(8, 0),
        ):
            awq_cfg = MoeWNA16Config.from_config(
                {
                    "quant_method": "awq",
                    "bits": 4,
                    "group_size": 128,
                    "zero_point": True,
                }
            )
        self.assertFalse(awq_cfg.uses_checkpoint_tensor_manifest)


class TestQwen35GptqMoeUnquantFallback(CustomTestCase):
    """A fused MoE the checkpoint excludes via ``dynamic`` is built dense and loadable."""

    def setUp(self):
        override = get_context().override_server_args(device="cpu")
        override.install()
        self.addCleanup(override.restore)
        self.enterContext(
            get_parallel().override(
                tp_group=None,
                attn_tp_group=None,
                attn_tp_rank=0,
                tp_rank=0,
                moe_ep_rank=0,
                moe_tp_rank=0,
            )
        )

    @staticmethod
    def _moe(quant_config, prefix):
        return FusedMoE(
            num_experts=2,
            hidden_size=256,
            intermediate_size=256,
            layer_id=0,
            quant_config=quant_config,
            prefix=prefix,
        )

    @staticmethod
    def _moe_with_fused_shared(quant_config, prefix, num_routed=2):
        # DeepSeek-style block: 2 routed experts plus the fused shared slot.
        return FusedMoE(
            num_experts=num_routed + 1,
            num_fused_shared_experts=1,
            hidden_size=256,
            intermediate_size=256,
            layer_id=0,
            quant_config=quant_config,
            prefix=prefix,
        )

    @staticmethod
    def _deepseek_fused_moe_tensors(routed_kind, shared_kind, num_routed=2):
        """DeepSeek checkpoint names for ``model.layers.0.mlp``.

        The fused layer is ``mlp.experts``; the checkpoint keeps the shared
        expert it folds into it as ``mlp.shared_experts``, and the loader remaps
        those tensors onto expert id ``num_routed``.
        """
        tensors = [
            f"model.layers.0.mlp.experts.{expert}.{proj}.{routed_kind}"
            for expert in range(num_routed)
            for proj in ("gate_proj", "up_proj", "down_proj")
        ]
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors.append(f"model.layers.0.mlp.shared_experts.{proj}.{shared_kind}")
            if shared_kind == "qweight":
                tensors.extend(
                    f"model.layers.0.mlp.shared_experts.{proj}.{aux}"
                    for aux in ("qzeros", "scales", "g_idx")
                )
        return tensors

    @staticmethod
    def _moe_wna16_gptq(dynamic):
        return MoeWNA16Config.from_config(
            {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "sym": True,
                "desc_act": False,
                "dynamic": dynamic,
            }
        )

    def test_excluded_moe_is_built_unquantized(self):
        dynamic = {"-:.*mtp.*": {}}
        for name, cfg, quantized_cls in (
            ("marlin", _make_gptq_marlin_config(dynamic=dynamic), GPTQMarlinMoEMethod),
            ("moe_wna16", self._moe_wna16_gptq(dynamic), MoeWNA16Method),
        ):
            with self.subTest(config=name):
                excluded = self._moe(cfg, "mtp.layers.0.mlp.experts")
                self.assertIsInstance(excluded.quant_method, UnquantizedFusedMoEMethod)
                names = {n for n, _ in excluded.named_parameters()}
                self.assertIn("w13_weight", names)
                self.assertNotIn("w13_qweight", names)
                kept = self._moe(cfg, "model.layers.3.mlp.experts")
                self.assertIsInstance(kept.quant_method, quantized_cls)
                self.assertIn("w13_qweight", {n for n, _ in kept.named_parameters()})

    def test_exclusion_is_not_mtp_specific(self):
        cfg = _make_gptq_marlin_config(dynamic={r"-:.*\.layers\.0\..*": {}})
        self.assertIsInstance(
            self._moe(cfg, "model.layers.0.mlp.experts").quant_method,
            UnquantizedFusedMoEMethod,
        )
        self.assertIsInstance(
            self._moe(cfg, "model.layers.1.mlp.experts").quant_method,
            GPTQMarlinMoEMethod,
        )

    def test_mtp_draft_loads_excluded_moe_experts(self):
        dynamic = {"-:.*mtp.*": {}}
        for name, cfg in (
            ("marlin", _make_gptq_marlin_config(dynamic=dynamic)),
            ("moe_wna16", self._moe_wna16_gptq(dynamic)),
        ):
            with self.subTest(config=name):
                moe = self._moe(cfg, "mtp.layers.0.mlp.experts")
                module = _make_dummy_loader_module(
                    moe,
                    prefix="model.layers.0.mlp.experts",
                    unused_checkpoint_weight=Qwen3_5ForCausalLMMTP.is_unused_checkpoint_weight,
                )
                module.config.num_experts = 2
                weights = [
                    (
                        f"mtp.layers.0.mlp.experts.{expert}.{proj}.weight",
                        torch.full((256, 256), value),
                    )
                    for expert in range(2)
                    for proj, value in (
                        ("gate_proj", 1.0),
                        ("up_proj", 2.0),
                        ("down_proj", 3.0),
                    )
                ]
                Qwen3_5ForCausalLMMTP.load_weights(module, weights)
                params = dict(moe.named_parameters())
                self.assertIn("w13_weight", params)
                torch.testing.assert_close(
                    params["w13_weight"][0, :256], torch.full((256, 256), 1.0)
                )
                torch.testing.assert_close(
                    params["w13_weight"][0, 256:], torch.full((256, 256), 2.0)
                )
                torch.testing.assert_close(
                    params["w2_weight"][0], torch.full((256, 256), 3.0)
                )

    @staticmethod
    def _gate_qweight_shard():
        # GPTQ checkpoint layout: (hidden // 8 packed int4 per int32, intermediate)
        return torch.full((32, 256), 7, dtype=torch.int32)

    def _assert_qwen3_loader_fills_qweight(self, moe, load_weights, name):
        params = dict(moe.named_parameters())
        self.assertIn("w13_qweight", params)
        self.assertNotIn("w13_weight", params)
        qweight = params["w13_qweight"]
        qweight.zero_()
        module = _make_dummy_loader_module(moe, prefix="model.layers.0.mlp.experts")
        module.config.num_experts = 2
        with get_parallel().override(tp_group=SimpleNamespace(device=qweight.device)):
            load_weights(module, [(name, self._gate_qweight_shard())])
        self.assertTrue(bool((qweight != 0).any()))

    def test_dynamic_rule_matching_only_the_bare_experts_prefix_keeps_them_quantized(
        self,
    ):
        dynamic = {r"-:^(?!.*\.experts\.).*": {}}
        for name, cfg, quantized_cls in (
            ("marlin", _make_gptq_marlin_config(dynamic=dynamic), GPTQMarlinMoEMethod),
            ("moe_wna16", self._moe_wna16_gptq(dynamic), MoeWNA16Method),
        ):
            with self.subTest(config=name):
                moe = self._moe(cfg, "model.layers.0.mlp.experts")
                self.assertIsInstance(moe.quant_method, quantized_cls)
                self._assert_qwen3_loader_fills_qweight(
                    moe,
                    Qwen3NextForCausalLM.load_weights,
                    "model.layers.0.mlp.experts.0.gate_proj.qweight",
                )

    def test_dynamic_rule_excluding_expert_projections_builds_dense_experts(self):
        dynamic = {r"-:.*\.experts\..*": {}}
        for name, cfg in (
            ("marlin", _make_gptq_marlin_config(dynamic=dynamic)),
            ("moe_wna16", self._moe_wna16_gptq(dynamic)),
        ):
            with self.subTest(config=name):
                moe = self._moe(cfg, "model.layers.0.mlp.experts")
                self.assertIsInstance(moe.quant_method, UnquantizedFusedMoEMethod)

    @staticmethod
    def _qwen3_next_config():
        config = Qwen3NextConfig(
            vocab_size=256,
            hidden_size=256,
            intermediate_size=256,
            moe_intermediate_size=256,
            shared_expert_intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            num_experts=2,
            num_experts_per_tok=1,
        )
        config.full_attention_interval = 1
        return config

    def test_qwen3_next_draft_follows_the_mtp_checkpoint_prefix(self):
        self.enterContext(
            get_parallel().override(pp_group=SimpleNamespace(is_last_rank=False))
        )
        self.enterContext(
            patch(
                "sglang.srt.models.qwen3_next.get_rope",
                return_value=torch.nn.Identity(),
            )
        )
        dynamic = {r"-:model\.layers\.0\..*": {}}
        self.enterContext(
            patch(
                "sglang.srt.layers.quantization.marlin_utils.get_device_capability",
                return_value=(8, 0),
            )
        )
        self.enterContext(
            patch("sglang.srt.layers.quantization.marlin_utils._is_cuda", True)
        )
        for name, cfg in (("marlin", _make_gptq_marlin_config(dynamic=dynamic)),):
            with self.subTest(config=name):
                target = Qwen3NextModel(self._qwen3_next_config(), cfg, prefix="model")
                self.assertIsInstance(
                    target.layers[0].mlp.experts.quant_method,
                    UnquantizedFusedMoEMethod,
                )
                draft = Qwen3NextForCausalLMMTP(self._qwen3_next_config(), cfg)
                names = {n for n, _ in draft.named_parameters()}
                self.assertTrue(any("experts.w13_qweight" in n for n in names))
                self.assertTrue(any("qkv_proj.qweight" in n for n in names))
                self.assertTrue(
                    any("shared_expert.gate_up_proj.qweight" in n for n in names)
                )
                qweight = dict(draft.named_parameters())[
                    next(n for n in names if "experts.w13_qweight" in n)
                ]
                qweight.zero_()
                with get_parallel().override(
                    tp_group=SimpleNamespace(device=qweight.device)
                ):
                    Qwen3NextForCausalLMMTP.load_weights(
                        draft,
                        [
                            (
                                "mtp.layers.0.mlp.experts.0.gate_proj.qweight",
                                self._gate_qweight_shard(),
                            )
                        ],
                    )
                self.assertTrue(bool((qweight != 0).any()))

    def test_experts_with_mixed_precision_in_the_checkpoint_are_rejected(self):
        prefix = "model.layers.0.mlp.experts"
        tensors = [
            f"{prefix}.{e}.{p}.{kind}"
            for e, kind in ((0, "qweight"), (1, "weight"))
            for p in ("gate_proj", "up_proj", "down_proj")
        ]
        for name, cfg in (
            ("marlin", _make_gptq_marlin_config()),
            ("moe_wna16", self._moe_wna16_gptq({})),
        ):
            with self.subTest(config=name):
                cfg.set_checkpoint_tensor_names(tensors)
                with self.assertRaisesRegex(ValueError, "mixed dense and quantized"):
                    self._moe(cfg, prefix)

    def test_exclusion_cannot_make_a_tensor_the_checkpoint_lacks_dense(self):
        prefix = "model.layers.0.mlp.experts"
        per_expert = [
            f"{prefix}.{e}.{p}.qweight"
            for e in range(2)
            for p in ("gate_proj", "up_proj", "down_proj")
        ]
        stacked = [f"{prefix}.gate_up_proj.qweight", f"{prefix}.down_proj.qweight"]
        for layout, tensors, rule in (
            ("per_expert", per_expert, r"-:.*experts\.(gate_up|down)_proj.*"),
            ("stacked", stacked, r"-:.*experts\.\d+\..*"),
        ):
            for name, make_cfg in (
                ("marlin", _make_gptq_marlin_config),
                ("moe_wna16", self._moe_wna16_gptq),
            ):
                with self.subTest(config=name, layout=layout):
                    cfg = make_cfg({rule: {}})
                    cfg.set_checkpoint_tensor_names(tensors)
                    self.assertIsInstance(
                        self._moe(cfg, prefix).quant_method,
                        (GPTQMarlinMoEMethod, MoeWNA16Method),
                    )

    def test_stacked_expert_tensors_decide_the_layout(self):
        prefix = "model.layers.0.mlp.experts"
        for name, make_cfg in (
            ("marlin", _make_gptq_marlin_config),
            ("moe_wna16", lambda: self._moe_wna16_gptq({})),
        ):
            for kind, expected in (
                ("weight", UnquantizedFusedMoEMethod),
                ("qweight", (GPTQMarlinMoEMethod, MoeWNA16Method)),
            ):
                with self.subTest(config=name, stacked=kind):
                    cfg = make_cfg()
                    cfg.set_checkpoint_tensor_names(
                        [f"{prefix}.gate_up_proj.{kind}", f"{prefix}.down_proj.{kind}"]
                    )
                    self.assertIsInstance(self._moe(cfg, prefix).quant_method, expected)

    def test_qwen3_5_mtp_loads_suffixless_stacked_experts_as_dense(self):
        """Suffixless stacked MTP expert tensors load into dense parameters."""
        prefix = "mtp.layers.0.mlp.experts"
        tensors = [f"{prefix}.gate_up_proj", f"{prefix}.down_proj"]
        for name, make_cfg in (
            ("marlin", _make_gptq_marlin_config),
            ("moe_wna16", self._moe_wna16_gptq),
        ):
            with self.subTest(config=name):
                cfg = make_cfg({"-:.*mtp.*": {}})
                cfg.set_checkpoint_tensor_names(tensors)
                moe = self._moe(cfg, prefix)
                self.assertIsInstance(moe.quant_method, UnquantizedFusedMoEMethod)
                module = _make_dummy_loader_module(
                    moe,
                    prefix="model.layers.0.mlp.experts",
                    unused_checkpoint_weight=Qwen3_5ForCausalLMMTP.is_unused_checkpoint_weight,
                )
                module.config.num_experts = 2
                Qwen3_5ForCausalLMMTP.load_weights(
                    module,
                    [
                        (f"{prefix}.gate_up_proj", torch.full((2, 512, 256), 1.0)),
                        (f"{prefix}.down_proj", torch.full((2, 256, 256), 3.0)),
                    ],
                )
                params = dict(moe.named_parameters())
                torch.testing.assert_close(
                    params["w13_weight"], torch.full((2, 512, 256), 1.0)
                )
                torch.testing.assert_close(
                    params["w2_weight"], torch.full((2, 256, 256), 3.0)
                )

    def test_manifest_layout_wins_over_an_exclusion_matching_only_the_runtime_alias(
        self,
    ):
        """A rule matching only the runtime alias keeps manifest-quantized experts quantized."""
        tensors = [
            f"model.layers.0.mlp.experts.{e}.{p}.qweight"
            for e in range(2)
            for p in ("gate_proj", "up_proj", "down_proj")
        ]
        for name, make_cfg, quantized_cls in (
            ("marlin", _make_gptq_marlin_config, GPTQMarlinMoEMethod),
            ("moe_wna16", self._moe_wna16_gptq, MoeWNA16Method),
        ):
            with self.subTest(config=name):
                cfg = make_cfg({r"-:.*language_model.*": {}})
                cfg.set_checkpoint_tensor_names(tensors)
                moe = self._moe(cfg, "model.language_model.layers.0.mlp.experts")
                self.assertIsInstance(moe.quant_method, quantized_cls)
                self._assert_qwen3_loader_fills_qweight(
                    moe,
                    Qwen3NextForCausalLM.load_weights,
                    "model.layers.0.mlp.experts.0.gate_proj.qweight",
                )

    def test_moe_wna16_awq_moe_does_not_run_the_gptq_probe(self):
        """An AWQ config has no GPTQ config, so the GPTQ MoE probe is never reached.

        AWQ exclusions go through ``is_layer_skipped_quant``; a GPTQ probe here
        would decide an AWQ MoE's layout from GPTQ dynamic rules and manifest
        that an AWQ checkpoint never declares.
        """
        with patch(
            "sglang.srt.layers.quantization.moe_wna16.get_device_capability",
            return_value=(8, 0),
        ):
            cfg = MoeWNA16Config.from_config(
                {
                    "quant_method": "awq",
                    "bits": 4,
                    "group_size": 128,
                    "zero_point": True,
                    "modules_to_not_convert": ["visual"],
                }
            )
        with patch(
            "sglang.srt.layers.quantization.gptq.gptq._GPTQCheckpointMixin.is_fused_moe_unquantized",
            side_effect=AssertionError,
        ):
            moe = self._moe(cfg, "model.layers.3.mlp.experts")
        self.assertIsInstance(moe.quant_method, MoeWNA16Method)

    def test_fused_shared_expert_packed_with_dense_routed_experts_is_rejected(self):
        """A packed shared expert has no slot in a dense fused layer.

        The routed ids are dense, so the layer would allocate ``w13_weight`` and
        the loader would find no ``w13_qweight`` for the shared expert's packed
        weights and skip them. Refuse before ``create_weights`` instead.
        """
        prefix = "model.layers.0.mlp.experts"
        tensors = self._deepseek_fused_moe_tensors("weight", "qweight")
        for name, make_cfg in (
            ("marlin", _make_gptq_marlin_config),
            ("moe_wna16", self._moe_wna16_gptq),
        ):
            with self.subTest(config=name):
                cfg = make_cfg({})
                cfg.set_checkpoint_tensor_names(tensors)
                with self.assertRaises(ValueError) as caught:
                    self._moe_with_fused_shared(cfg, prefix)
                message = str(caught.exception)
                self.assertIn(
                    "mlp.shared_experts.gate_proj.qweight' in the checkpoint", message
                )
                self.assertIn("every routed expert is dense", message)
                self.assertIn("mlp.experts.0.gate_proj", message)

    def test_bin_checkpoint_shared_expert_kept_packed_is_rejected(self):
        """Without a manifest the dynamic config is the checkpoint's evidence.

        A ``.bin`` GPTQ checkpoint publishes no tensor names, so a rule that
        excludes every routed expert projection and no shared-expert one leaves
        the shared expert packed.
        """
        prefix = "model.layers.0.mlp.experts"
        dynamic = {r"-:.*\.experts\.\d+\.": {}}
        for name, make_cfg in (
            ("marlin", _make_gptq_marlin_config),
            ("moe_wna16", self._moe_wna16_gptq),
        ):
            with self.subTest(config=name):
                with self.assertRaises(ValueError) as caught:
                    self._moe_with_fused_shared(make_cfg(dynamic), prefix)
                message = str(caught.exception)
                self.assertIn(
                    "no exclusion in the checkpoint's dynamic config covers the "
                    "shared expert at 'model.layers.0.mlp.shared_experts' / "
                    "'model.layers.0.mlp.shared_expert'",
                    message,
                )
                self.assertIn("every routed expert is dense", message)

    def test_fused_shared_expert_dense_with_packed_routed_experts_is_rejected(self):
        """The reverse mixture: a dense shared expert in a quantized fused layer."""
        prefix = "model.layers.0.mlp.experts"
        tensors = self._deepseek_fused_moe_tensors("qweight", "weight")
        for name, make_cfg in (
            ("marlin", _make_gptq_marlin_config),
            ("moe_wna16", self._moe_wna16_gptq),
        ):
            with self.subTest(config=name):
                cfg = make_cfg({})
                cfg.set_checkpoint_tensor_names(tensors)
                with self.assertRaises(ValueError) as caught:
                    self._moe_with_fused_shared(cfg, prefix)
                message = str(caught.exception)
                self.assertIn(
                    "mlp.shared_experts.gate_proj.weight' in the checkpoint", message
                )
                self.assertIn("routed experts are quantized", message)

    def test_fused_shared_expert_dense_with_dense_routed_experts_loads(self):
        """The control: an all-dense fused layer still loads its shared expert.

        ``mlp.shared_experts.*`` is remapped onto expert id ``num_routed``, so
        the shared expert must land in that slot's dense parameters.
        """
        prefix = "model.layers.0.mlp.experts"
        dense_tensors = self._deepseek_fused_moe_tensors("weight", "weight")
        for name, make_cfg in (
            ("marlin", _make_gptq_marlin_config),
            ("moe_wna16", self._moe_wna16_gptq),
        ):
            with self.subTest(config=name, evidence="manifest"):
                cfg = make_cfg({})
                cfg.set_checkpoint_tensor_names(dense_tensors)
                moe = self._moe_with_fused_shared(cfg, prefix)
                self.assertIsInstance(moe.quant_method, UnquantizedFusedMoEMethod)
                self._assert_dense_shared_expert_loads(moe)
        # No manifest: the checkpoint's dynamic config excludes both sides.
        dynamic = {r"-:.*\.experts\.\d+\.": {}, r"-:.*\.shared_experts\.": {}}
        for name, make_cfg in (
            ("marlin", _make_gptq_marlin_config),
            ("moe_wna16", self._moe_wna16_gptq),
        ):
            with self.subTest(config=name, evidence="dynamic"):
                moe = self._moe_with_fused_shared(make_cfg(dynamic), prefix)
                self.assertIsInstance(moe.quant_method, UnquantizedFusedMoEMethod)
                self._assert_dense_shared_expert_loads(moe)

    def _assert_dense_shared_expert_loads(
        self, moe, shared="model.layers.0.mlp.shared_experts"
    ):
        params = dict(moe.named_parameters())
        self.assertIn("w13_weight", params)
        self.assertNotIn("w13_qweight", params)
        self.assertEqual(params["w13_weight"].shape[0], 3)
        params["w13_weight"].zero_()
        params["w2_weight"].zero_()
        module = _make_dummy_deepseek_moe_module(moe, num_routed_experts=2)
        DeepseekV2ForCausalLM.load_weights(
            module,
            [
                (f"{shared}.gate_proj.weight", torch.full((256, 256), 1.0)),
                (f"{shared}.up_proj.weight", torch.full((256, 256), 2.0)),
                (f"{shared}.down_proj.weight", torch.full((256, 256), 3.0)),
            ],
        )
        # Expert id 2 is the fused shared slot of this block.
        torch.testing.assert_close(
            params["w13_weight"][2, :256], torch.full((256, 256), 1.0)
        )
        torch.testing.assert_close(
            params["w13_weight"][2, 256:], torch.full((256, 256), 2.0)
        )
        torch.testing.assert_close(params["w2_weight"][2], torch.full((256, 256), 3.0))

    def test_fused_shared_expert_precision_matrix(self):
        """All four shared x routed precision combinations, by constructor outcome.

        A fused layer allocates one precision for every slot, so only the two
        uniform combinations may build: dense/dense as ``UnquantizedFusedMoEMethod``
        and packed/packed as the quantized method. Each mixed combination must be
        refused before ``create_weights``, naming the tensor that has no slot.
        """
        prefix = "model.layers.0.mlp.experts"
        shared = "model.layers.0.mlp.shared_experts"
        dense_routed_rule = r"-:.*\.experts\.\d+\."
        dense_shared_rule = r"-:.*\.shared_experts\."
        # The packed shared fixture must carry a real packed body, not just a name.
        packed_shared_tensors = self._deepseek_fused_moe_tensors("weight", "qweight")
        for suffix in ("gate_proj.qweight", "up_proj.qweight", "gate_proj.scales"):
            self.assertIn(f"{shared}.{suffix}", packed_shared_tensors)
        cases = (
            # routed_kind, shared_kind, expected outcome
            ("weight", "weight", "dense"),
            ("qweight", "qweight", "quantized"),
            ("weight", "qweight", "packed_shared"),
            ("qweight", "weight", "dense_shared"),
        )
        for name, make_cfg, quantized_cls in (
            ("marlin", _make_gptq_marlin_config, GPTQMarlinMoEMethod),
            ("moe_wna16", self._moe_wna16_gptq, MoeWNA16Method),
        ):
            for routed_kind, shared_kind, expected in cases:
                # The same kinds drive both evidence modes: tensor names in a
                # manifest, exclusion rules in the checkpoint's dynamic config.
                rules = []
                if routed_kind == "weight":
                    rules.append(dense_routed_rule)
                if shared_kind == "weight":
                    rules.append(dense_shared_rule)
                for evidence in ("manifest", "dynamic"):
                    with self.subTest(
                        config=name,
                        routed=routed_kind,
                        shared=shared_kind,
                        evidence=evidence,
                    ):
                        cfg = make_cfg({rule: {} for rule in rules})
                        if evidence == "manifest":
                            cfg.set_checkpoint_tensor_names(
                                self._deepseek_fused_moe_tensors(
                                    routed_kind, shared_kind
                                )
                            )
                        if expected in ("dense", "quantized"):
                            moe = self._moe_with_fused_shared(cfg, prefix)
                            params = {n for n, _ in moe.named_parameters()}
                            if expected == "dense":
                                self.assertIsInstance(
                                    moe.quant_method, UnquantizedFusedMoEMethod
                                )
                                self.assertIn("w13_weight", params)
                                self.assertNotIn("w13_qweight", params)
                            else:
                                self.assertIsInstance(moe.quant_method, quantized_cls)
                                self.assertIn("w13_qweight", params)
                                self.assertNotIn("w13_weight", params)
                            continue
                        with self.assertRaises(ValueError) as caught:
                            self._moe_with_fused_shared(cfg, prefix)
                        message = str(caught.exception)
                        self.assertIn(f"MoE '{prefix}' fuses 1 shared expert", message)
                        if expected == "packed_shared":
                            self.assertIn("every routed expert is dense", message)
                            self.assertIn(f"{prefix}.0.gate_proj", message)
                            if evidence == "manifest":
                                self.assertIn(
                                    f"'{shared}.gate_proj.qweight' in the checkpoint",
                                    message,
                                )
                            self.assertIn("--disable-shared-experts-fusion", message)
                            self.assertNotIn(
                                "Exclude the shared expert in the checkpoint's "
                                "dynamic config",
                                message,
                            )
                            if evidence == "dynamic":
                                self.assertIn("inferred", message)
                                self.assertIn("pre-fused", message)
                                self.assertIn("loose shared", message)
                                self.assertIn("manifest-backed checkpoint", message)
                        else:
                            self.assertIn("routed experts are quantized", message)
                            self.assertIn(f"{prefix}.0.gate_proj", message)
                            if evidence == "manifest":
                                self.assertIn(
                                    f"'{shared}.gate_proj.weight' in the checkpoint",
                                    message,
                                )
                            else:
                                self.assertIn(
                                    f"'{shared}.gate_proj' is excluded in the "
                                    "checkpoint's dynamic config",
                                    message,
                                )

    def test_shared_expert_projections_must_agree_on_precision(self):
        """A partially dense/packed shared expert is refused before allocation."""
        prefix = "model.layers.0.mlp.experts"
        shared = "model.layers.0.mlp.shared_experts"
        for name, make_cfg in (
            ("marlin", _make_gptq_marlin_config),
            ("moe_wna16", self._moe_wna16_gptq),
        ):
            for routed_kind in ("weight", "qweight"):
                with self.subTest(config=name, routed=routed_kind):
                    tensors = self._deepseek_fused_moe_tensors(routed_kind, "qweight")
                    tensors.remove(f"{shared}.up_proj.qweight")
                    tensors.append(f"{shared}.up_proj.weight")
                    cfg = make_cfg({})
                    cfg.set_checkpoint_tensor_names(tensors)
                    with self.assertRaisesRegex(
                        ValueError,
                        "mixed dense and quantized tensors for the shared expert",
                    ):
                        self._moe_with_fused_shared(cfg, prefix)

    def test_prefused_dense_slot_needs_manifest_to_distinguish_layout(self):
        """Without a manifest, dynamic inference cannot prove a pre-fused slot is dense."""
        prefix = "model.layers.0.mlp.experts"
        pre_fused = f"{prefix}.2"
        tensor_names = [
            name.replace(".shared_experts.", ".experts.2.")
            for name in self._deepseek_fused_moe_tensors("weight", "weight")
        ]
        for name, make_cfg in (
            ("marlin", _make_gptq_marlin_config),
            ("moe_wna16", self._moe_wna16_gptq),
        ):
            with self.subTest(config=name, evidence="manifest"):
                cfg = make_cfg({})
                cfg.set_checkpoint_tensor_names(tensor_names)
                moe = self._moe_with_fused_shared(cfg, prefix)
                self.assertIsInstance(moe.quant_method, UnquantizedFusedMoEMethod)
                self._assert_dense_shared_expert_loads(moe, shared=pre_fused)
        for name, make_cfg in (
            ("marlin", _make_gptq_marlin_config),
            ("moe_wna16", self._moe_wna16_gptq),
        ):
            with self.subTest(config=name, evidence="dynamic_no_manifest"):
                cfg = make_cfg({r"-:.*\.experts\.\d+\.": {}})
                with self.assertRaises(ValueError) as caught:
                    self._moe_with_fused_shared(cfg, prefix)
                message = str(caught.exception)
                self.assertIn("inferred", message)
                self.assertIn("pre-fused", message)
                self.assertIn("manifest-backed checkpoint", message)
                self.assertIn("--disable-shared-experts-fusion", message)
                self.assertIn("loose shared", message)

    def test_per_rank_shared_slots_are_not_probed_as_routed_experts(self):
        """Probe only the checkpoint's routed experts when ranks own shared slots.

        A DeepEP-family backend gives every rank its own fused shared-expert
        slot, so ``num_experts`` is ``n_routed + num_fused_shared_experts * ep``
        while the checkpoint holds only ``n_routed`` routed experts. Probing the
        slot ids reports them quantized (no tensor or rule names them), which
        turns a fully excluded MoE into a mixed-precision ValueError at startup.
        """
        parallel = dict(
            tp_size=2,
            attn_tp_size=2,
            attn_dp_size=1,
            attn_dp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
            moe_ep_size=2,
            moe_dp_size=1,
            moe_tp_size=1,
        )
        dynamic = {r"-:.*\.experts\.[01]\.": {}, r"-:.*\.shared_experts\.": {}}
        # The DeepEP dispatcher itself needs a GPU, so pin only the layout
        # predicate that decides whether a rank owns its shared slot.
        with (
            get_parallel().override(**parallel),
            patch(
                "sglang.srt.layers.moe.fused_moe_triton.layer.has_per_rank_fused_shared_slots",
                return_value=True,
            ),
        ):
            for name, cfg in (
                ("marlin", _make_gptq_marlin_config(dynamic=dynamic)),
                ("moe_wna16", self._moe_wna16_gptq(dynamic)),
            ):
                with self.subTest(config=name):
                    moe = FusedMoE(
                        # Two routed experts plus one shared slot on each of two ranks.
                        num_experts=4,
                        num_fused_shared_experts=1,
                        top_k=2,
                        hidden_size=256,
                        intermediate_size=256,
                        layer_id=0,
                        quant_config=cfg,
                        prefix="model.layers.0.mlp.experts",
                    )
                    self.assertEqual(moe.num_global_routed_experts, 2)
                    self.assertIsInstance(moe.quant_method, UnquantizedFusedMoEMethod)

    def test_layer_built_without_init_resolves_the_quant_method(self):
        """A layer built with ``__new__`` resolves, off its runner config.

        Upstream's CPU tests resolve a quant method on a ``FusedMoE`` built this
        way (``test_marlin_router_weight_on_input.py``), which carries neither
        ``num_global_routed_experts`` nor ``num_fused_shared_experts``.
        """
        for name, cfg, expected in (
            ("marlin", _make_gptq_marlin_config(), GPTQMarlinMoEMethod),
            ("moe_wna16", self._moe_wna16_gptq({}), MoeWNA16Method),
        ):
            with self.subTest(config=name):
                layer = FusedMoE.__new__(FusedMoE)
                torch.nn.Module.__init__(layer)
                layer.moe_runner_config = MoeRunnerConfig(
                    num_experts=2, num_local_experts=2
                )
                self.assertIsInstance(cfg.get_quant_method(layer, "experts"), expected)

    @staticmethod
    def _shell_quant_method(cfg, num_experts, num_shared=0):
        """Resolve ``cfg`` on the layer shape upstream's CPU tests build."""
        layer = FusedMoE.__new__(FusedMoE)
        torch.nn.Module.__init__(layer)
        layer.moe_runner_config = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=num_experts,
            num_fused_shared_experts=num_shared,
        )
        return cfg.get_quant_method(layer, "model.layers.0.mlp.experts")

    def test_layer_built_without_init_resolves_a_dense_moe(self):
        """A shell the evidence marks dense resolves, without its runner flags.

        The shell carries neither ``use_flashinfer_trtllm_moe``/``use_deep_gemm``
        nor ``num_global_routed_experts``, so the dense branch and the fused
        shared-expert count both have to come from elsewhere.
        """
        dense_routed = {r"-:.*\.experts\.\d+\.": {}}
        dense_both = {**dense_routed, r"-:.*shared_expert.*": {}}
        for name, make_cfg in (
            ("marlin", _make_gptq_marlin_config),
            ("moe_wna16", self._moe_wna16_gptq),
        ):
            with self.subTest(config=name, case="dense"):
                self.assertIsInstance(
                    self._shell_quant_method(make_cfg(dense_routed), 2),
                    UnquantizedFusedMoEMethod,
                )
            with self.subTest(config=name, case="dense with a fused shared expert"):
                self.assertIsInstance(
                    self._shell_quant_method(make_cfg(dense_both), 3, num_shared=1),
                    UnquantizedFusedMoEMethod,
                )
            with self.subTest(config=name, case="packed fused shared expert"):
                with self.assertRaisesRegex(ValueError, "shared expert"):
                    self._shell_quant_method(make_cfg(dense_routed), 3, num_shared=1)
            with self.subTest(config=name, case="per-rank shared slots"):
                # Two routed experts plus one shared slot on each of two ranks.
                parallel = dict(
                    tp_size=2,
                    attn_tp_size=2,
                    attn_dp_size=1,
                    attn_dp_rank=0,
                    attn_cp_size=1,
                    attn_cp_rank=0,
                    moe_ep_size=2,
                    moe_dp_size=1,
                    moe_tp_size=1,
                )
                with (
                    get_parallel().override(**parallel),
                    patch(
                        "sglang.srt.layers.quantization.gptq.gptq.has_per_rank_fused_shared_slots",
                        return_value=True,
                    ),
                ):
                    self.assertIsInstance(
                        self._shell_quant_method(make_cfg(dense_both), 4, num_shared=1),
                        UnquantizedFusedMoEMethod,
                    )


if __name__ == "__main__":
    unittest.main()
