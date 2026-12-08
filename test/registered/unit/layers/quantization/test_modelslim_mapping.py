"""ModelSlim name resolution and weight dtypes, using small CPU layers."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.modelslim.modelslim import (
    ModelSlimConfig,
    ModelSlimLinearMethod,
)
from sglang.srt.model_loader.auto_loader import WeightsMapper

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestModelSlimMapping(CustomTestCase):
    def test_sidecar_uses_model_context_without_heuristic_markers(self):
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.model_loader.weight_utils import get_quant_config

        raw = "layers.0.attn.wq_a.weight"
        # Exercise the loader's sidecar path without depending on the CI CPU's
        # device-specific quantization registry.
        with (
            TemporaryDirectory() as path,
            patch(
                "sglang.srt.model_loader.weight_utils.get_quantization_config",
                return_value=ModelSlimConfig,
            ),
        ):
            Path(path, "quant_model_description.json").write_text(
                json.dumps({raw: "W8A8_DYNAMIC"})
            )
            for arch, expected in (
                ("DeepseekV4ForCausalLM", "model.layers.0.self_attn.wq_a.weight"),
                ("OtherModel", raw),
            ):
                with self.subTest(arch=arch):
                    model = SimpleNamespace(
                        quantization="modelslim",
                        hf_config={"architectures": [arch]},
                        model_path=path,
                        is_draft_model=False,
                    )
                    cfg = get_quant_config(model, LoadConfig(), {})
                    self.assertEqual(cfg.quant_description[expected], "W8A8_DYNAMIC")

    def test_v4_export_names_follow_the_model_not_the_quantization_dtype(self):
        weight = "layers.0.ffn.experts.0.w1.weight"
        target = "model.layers.0.mlp.experts.0.gate_proj.weight"
        draft = "mtp.0.ffn.experts.0.w1.weight"
        for scheme in ("W4A8_DYNAMIC", "W8A8_DYNAMIC"):
            desc = {weight: scheme, draft: scheme}
            for arch in ("DeepseekV4ForCausalLM", "DeepseekV4ForCausalLMDSpark"):
                with self.subTest(scheme=scheme, arch=arch):
                    cfg = ModelSlimConfig.from_config(
                        {**desc, "hf_config": SimpleNamespace(architectures=[arch])}
                    )
                    self.assertEqual(cfg.quant_description[target], scheme)
                    self.assertEqual(
                        cfg.quant_description[
                            "stages.0.mlp.experts.0.gate_proj.weight"
                        ],
                        scheme,
                    )
            # Explicit non-V4 models must not be inferred from the spelling of a key.
            other = ModelSlimConfig.from_config(
                {**desc, "hf_config": SimpleNamespace(architectures=["OtherModel"])}
            )
            self.assertIn(weight, other.quant_description)
            self.assertNotIn(target, other.quant_description)
            self.assertIn(target, ModelSlimConfig.from_config(desc).quant_description)

    def test_int8_swiglu_limit_by_transport(self):
        from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig, ascend
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        for model_type, arch35, limit, effective_limit, grouped_fused in (
            ("deepseek_v41", False, 1.0, 1.0, False),
            ("deepseek_v4", False, 1.0, 1.0, True),
            ("glm5_next", False, 1.0, 1.0, True),
            ("deepseek_v41", True, 1.0, None, False),
            ("deepseek_v4", False, None, None, False),
            ("glm5_next", False, 0.0, None, False),
        ):
            for cls in (ascend.NPUW4A8Int8MoEMethod, ascend.NPUW8A8Int8MoEMethod):
                config = MoeRunnerConfig(
                    layer=SimpleNamespace(w13_kernel=None, w2_kernel=Mock(spec=cls)),
                    swiglu_limit=limit,
                )
                with (
                    self.subTest(model=model_type, arch35=arch35, limit=limit, w2=cls),
                    patch.object(ascend, "is_npu_arch35", return_value=arch35),
                    patch.object(
                        ascend,
                        "process_model_config",
                        return_value=SimpleNamespace(
                            hf_config=SimpleNamespace(model_type=model_type)
                        ),
                    ),
                    patch.object(ascend, "get_moe_a2a_backend") as backend,
                ):
                    backend.return_value = MoeA2ABackend.NONE
                    inner = ascend.AscendRunnerCore(config).activation
                    self.assertIsInstance(inner, ascend.NPUSwigluQuant)
                    self.assertEqual(inner.swiglu_limit, effective_limit)
                    if effective_limit is not None:
                        # With L=1 both gates clip to 1, the two up values to 1
                        # and 0.5. Check the actual W2 inputs, not just dispatch.
                        x = torch.tensor([[4.0, 1.0, 2.0, 0.5], [0.0, 0.0, 0.0, 0.0]])
                        codes, scales = inner._apply_activation(x)
                        torch.testing.assert_close(
                            codes, torch.tensor([[127, 64], [0, 0]], dtype=torch.int8)
                        )
                        torch.testing.assert_close(
                            scales,
                            torch.tensor(
                                [torch.sigmoid(torch.tensor(1.0)) / 127, 1e-30]
                            ),
                            atol=0,
                            rtol=1e-6,
                        )

                    for grouped in (MoeA2ABackend.DEEPEP, MoeA2ABackend.ASCEND_OPS):
                        backend.return_value = grouped
                        with patch.object(
                            ascend, "NPUSwigluDeepEPKernel"
                        ) as activation:
                            ascend.AscendRunnerCore(config)
                            kwargs = activation.call_args.kwargs
                            self.assertEqual(kwargs["swiglu_limit"], effective_limit)
                            self.assertEqual(kwargs["fused_limit"], grouped_fused)

    def test_clipped_swiglu_quant_preserves_pre_silu_limit(self):
        from sglang.srt.hardware_backend.npu.moe.activation import _clipped_swiglu_quant

        # A post-SiLU clamp would produce 1.0, not SiLU(1), for the first gate.
        # The second row is padding with uninitialized expert output.
        x = torch.tensor([[4.0, 0.0, 2.0, 1.0], [float("nan")] * 4])
        quant, scales = _clipped_swiglu_quant(x, 1.0, group_list=torch.tensor([1]))
        torch.testing.assert_close(
            quant, torch.tensor([[127, 0], [0, 0]], dtype=torch.int8)
        )
        expected_scale = torch.sigmoid(torch.tensor(1.0)) / 127
        torch.testing.assert_close(
            scales,
            torch.stack([expected_scale, torch.tensor(1e-30)]),
            atol=0,
            rtol=1e-6,
        )

    def make_linear(self, config, prefix, output_size=6):
        """Build a small CPU layer with input width 4."""
        with torch.device("cpu"):
            return ReplicatedLinear(
                4,
                output_size,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=config,
                prefix=prefix,
            )

    def test_engram_table_follows_its_own_checkpoint_entry(self):
        table = {
            "format": "int8_sym",
            "weight_dtype": "I8",
            "layout": "row_major",
            "group_size": 32,
            "axis": 1,
            "scale_suffix": "scale",
            "scale_dtype": "F8_E8M0",
            "weight_shape": [8, 64],
            "scale_shape": [8, 2],
        }
        modules = {"layers.1.engram.embed": table}
        for scheme in ("W4A8_DYNAMIC", "W8A8_DYNAMIC"):
            cfg = ModelSlimConfig(
                {
                    "model.layers.0.mlp.experts.0.gate_proj.weight": scheme,
                    "optional": {"embedding_storage": {"modules": modules}},
                }
            )
            native = torch.float8_e4m3fn
            with patch(
                "sglang.srt.layers.quantization.modelslim.modelslim.is_npu",
                return_value=True,
            ):
                self.assertEqual(
                    cfg.get_engram_table_dtype(1, 8, 64, native), torch.int8
                )
                self.assertEqual(cfg.get_engram_table_dtype(2, 8, 64, native), native)
                with self.assertRaisesRegex(ValueError, "storage"):
                    cfg.get_engram_table_dtype(1, 8, 96, native)
                with self.assertRaisesRegex(ValueError, "MXFP4"):
                    cfg.get_engram_table_dtype(1, 8, 64, torch.uint8)

                # Two scales cannot cover 65 values in complete blocks of 32.
                with (
                    patch.dict(table, weight_shape=[8, 65]),
                    self.assertRaisesRegex(ValueError, "divisible"),
                ):
                    cfg.get_engram_table_dtype(1, 8, 65, native)

    def test_split_int8_wqkv_requires_separate_projections(self):
        prefix = "model.layers.0.self_attn."

        def desc(parts):
            return ModelSlimConfig(
                {
                    prefix + part + field: "W8A8_DYNAMIC"
                    for part in parts
                    for field in (".weight", ".weight_scale")
                }
            )

        split = desc(("wq_a", "wkv"))
        for part in ("wq_a", "wkv"):
            self.assertEqual(
                self.make_linear(split, prefix + part).weight.dtype, torch.int8
            )
        with self.assertRaisesRegex(ValueError, "SGLANG_OPT_FUSE_WQA_WKV=0"):
            self.make_linear(split, prefix + "wqkv_a")
        self.assertEqual(
            self.make_linear(desc(("wqkv_a",)), prefix + "wqkv_a").weight_scale.shape,
            (6, 1),
        )

    def test_v4_loads_split_float_weights_with_fusion_on_and_off(self):
        from sglang.srt.environ import envs
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

        # The 1017 W8A8 export has FLOAT attention inputs despite its INT8 experts.
        q, kv = torch.arange(24, dtype=torch.bfloat16).view(6, 4).split((2, 4))
        source = [
            ("layers.0.attn.wkv.weight", kv),
            ("layers.0.attn.wq_a.weight", q),
            # A FLOAT projection has no destination for optional checkpoint scales.
            ("layers.0.attn.wkv.scale", torch.ones(4, 1)),
            ("layers.0.attn.wq_a.scale", torch.ones(2, 1)),
        ]
        x = torch.eye(4, dtype=q.dtype)
        prefix = "model.layers.0.self_attn."
        cfg = ModelSlimConfig(
            {prefix + part + ".weight": "FLOAT" for part in ("wq_a", "wkv")}
        )
        for fused in (False, True):
            parts = {"wqkv_a": 6} if fused else {"wq_a": 2, "wkv": 4}
            weights = {
                part: self.make_linear(cfg, prefix + part, rows).weight
                for part, rows in parts.items()
            }
            model = SimpleNamespace(
                named_parameters=lambda: [
                    (prefix + p + ".weight", w) for p, w in weights.items()
                ],
                config=SimpleNamespace(num_hidden_layers=1, n_routed_experts=0),
                model=SimpleNamespace(layers=[]),
                pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
                quant_config=cfg,
                wo_a_fp8=False,
                use_npu_arch35_mxfp8_wo_a=False,
                num_fused_shared_experts=0,
                post_load_weights=lambda **_: None,
                _prewarm_mhc_kernels=lambda: None,
            )
            with (
                self.subTest(fused=fused),
                envs.SGLANG_OPT_FUSE_WQA_WKV.override(fused),
            ):
                DeepseekV4ForCausalLM.load_weights(model, source)
                actual = torch.cat([x @ w.T for w in weights.values()], dim=-1)
                torch.testing.assert_close(
                    actual, torch.cat((x @ q.T, x @ kv.T), dim=-1)
                )

    def test_engram_gate_basis_comes_from_weight_snapshot(self):
        from safetensors.torch import save_file

        from sglang.srt.layers.quantization.modelslim import engram

        net = torch.nn.Module()
        net.layers = [SimpleNamespace(engram=SimpleNamespace(q_weight=torch.ones(2)))]
        cfg = SimpleNamespace(hidden_size=2, _name_or_path="stale/config/path")
        engram.load_gate_basis(cfg, net)
        self.assertFalse(hasattr(net, "engram_gate_basis"))
        cfg.engram_rotation_config = dict(
            value_projection_rotated=True,
            value_basis="quarot_global",
            key_and_gate_basis="original",
            runtime_delta_rotation=False,
        )
        with (
            TemporaryDirectory() as snapshot,
            patch.object(engram, "get_context") as ctx,
            patch.object(
                engram,
                "get_model",
                return_value=SimpleNamespace(model_path="org/model", revision="rev"),
            ),
            patch(
                "sglang.srt.model_loader.loader.loaded_checkpoint_files",
                return_value=(snapshot, ()),
            ) as resolve,
        ):
            ctx.return_value.is_config_namespace_published.return_value = True
            with self.assertRaises(FileNotFoundError):
                engram.load_gate_basis(cfg, net)
            resolve.assert_called_once_with("org/model", "rev")
            path = Path(snapshot) / "optional" / "quarot.safetensors"
            path.parent.mkdir()
            basis = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
            save_file({"global_rotation": basis.bfloat16()}, path)
            engram.load_gate_basis(cfg, net)
            torch.testing.assert_close(net.engram_gate_basis, basis)
            self.assertNotIn("engram_gate_basis", net.state_dict())
            # Repeated post-load on this rank reuses the buffer.
            loaded = net.engram_gate_basis
            engram.load_gate_basis(cfg, net)
            self.assertIs(net.engram_gate_basis, loaded)

    def test_qwen_qkvz_uses_model_mapping_and_creates_int8_weights(self):
        """Use qkv + z descriptions to create an INT8 qkvz weight."""
        parent = "model.layers.0.linear_attn."
        mapping = {"in_proj_qkvz": ["in_proj_qkv", "in_proj_z"]}
        config = ModelSlimConfig(
            {parent + part + ".weight": "W8A8" for part in mapping["in_proj_qkvz"]}
        )
        config.update_packed_modules_mapping(mapping)
        layer = self.make_linear(config, parent + "in_proj_qkvz")
        self.assertIsInstance(layer.quant_method, ModelSlimLinearMethod)
        self.assertEqual(layer.weight.dtype, torch.int8)
        self.assertEqual(layer.weight.shape, (6, 4))
        self.assertEqual(
            config._resolve_linear_quant_prefixes(parent + "in_proj_qkvz"),
            [parent + "in_proj_qkv", parent + "in_proj_z"],
        )

    def test_mapper_preserves_auxiliary_entries_and_is_repeatable(self):
        """Rename qkv.weight, qkv.weight_scale and qkv.weight_offset together.

        Keep global settings; repeating the mapper must change nothing.
        """
        fields = {
            "weight": "W8A8_DYNAMIC",
            "weight_scale": "FLOAT",
            "weight_offset": "FLOAT",
        }
        original = {
            "model.visual.attn.qkv." + field: value for field, value in fields.items()
        }
        original.update(
            {
                "quant_method": "modelslim",
                "packed_modules_mapping": {"qkv_proj": ["q_proj", "k_proj", "v_proj"]},
            }
        )
        config = ModelSlimConfig(original)
        mapper = WeightsMapper(
            orig_to_new_prefix={"model.visual.": "visual."},
            orig_to_new_suffix={".qkv": ".qkv_proj"},
        )
        before_mapper = deepcopy(mapper)
        config.apply_weight_name_mapper(mapper)
        expected = {
            **original,
            **{
                "visual.attn.qkv_proj." + field: value
                for field, value in fields.items()
            },
        }
        self.assertEqual(config.quant_description, expected)
        config.apply_weight_name_mapper(mapper)
        self.assertEqual(config.quant_description, expected)
        self.assertEqual(mapper, before_mapper)
        layer = self.make_linear(config, "visual.attn.qkv_proj")
        self.assertEqual(layer.weight.dtype, torch.int8)
        self.assertTrue(layer.scheme.is_dynamic)
        self.assertTrue(hasattr(layer, "weight_scale"))

    def test_mapper_conflict_leaves_description_unchanged(self):
        """If qkv -> qkv_proj would mix W8A8 and FLOAT, raise and keep the config."""
        config = ModelSlimConfig(
            {"attn.qkv.weight": "W8A8", "attn.qkv_proj.weight": "FLOAT"}
        )
        before = deepcopy(config.quant_description)
        with self.assertRaisesRegex(ValueError, "Conflicting ModelSlim descriptions"):
            config.apply_weight_name_mapper(
                WeightsMapper(orig_to_new_substr={"attn.qkv": "attn.qkv_proj"})
            )
        self.assertEqual(config.quant_description, before)

    def test_incomplete_mixed_and_ambiguous_layouts_raise(self):
        """Require all q/k/v parts with one scheme; reject whole + split layouts."""
        parts = {
            "visual.attn." + part + ".weight": "W8A8"
            for part in ("q_proj", "k_proj", "v_proj")
        }
        cases = (
            ({"visual.attn.q_proj.weight": "W8A8"}, "Missing ModelSlim"),
            (
                {**parts, "visual.attn.v_proj.weight": "FLOAT"},
                "same quantization scheme",
            ),
            ({**parts, "visual.attn.qkv_proj.weight": "W8A8"}, "Ambiguous ModelSlim"),
            ({**parts, "visual.attn.qkv.weight": "W8A8"}, "Ambiguous ModelSlim"),
        )
        for entries, error in cases:
            with (
                self.subTest(entries=entries),
                self.assertRaisesRegex(ValueError, error),
            ):
                self.make_linear(ModelSlimConfig(entries), "visual.attn.qkv_proj")

    def test_zero_width_components_are_optional_only_with_matching_sizes(self):
        """Allow missing V for sizes [8, 4, 0], but not for a shorter size list."""
        parent = "model.layers.0.self_attn."
        config = ModelSlimConfig(
            {
                parent + part + ".weight": "W8A8"
                for part in ("index_q_proj", "index_k_proj")
            }
        )
        config.update_packed_modules_mapping(
            {"index_qkv_proj": ["index_q_proj", "index_k_proj", "index_v_proj"]}
        )
        scheme = config.get_linear_scheme(
            SimpleNamespace(output_sizes=[8, 4, 0]), parent + "index_qkv_proj"
        )
        self.assertIsNotNone(scheme)
        with self.assertRaisesRegex(ValueError, "Missing ModelSlim"):
            config.get_linear_scheme(
                SimpleNamespace(output_sizes=[8, 4]), parent + "index_qkv_proj"
            )


if __name__ == "__main__":
    unittest.main()
