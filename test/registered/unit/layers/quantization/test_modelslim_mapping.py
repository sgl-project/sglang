"""ModelSlim name resolution and weight dtypes, using small CPU layers."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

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

    def test_sidecar_maps_v4_target_and_draft_only_for_v4(self):
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.model_loader.weight_utils import get_quant_config

        raw = "layers.0.ffn.experts.0.w1.weight"
        target = "model.layers.0.mlp.experts.0.gate_proj.weight"
        draft = "stages.0.mlp.experts.0.gate_proj.weight"
        desc = {raw: "W4A8_DYNAMIC", "mtp.0.ffn.experts.0.w1.weight": "W8A8_DYNAMIC"}
        with (
            TemporaryDirectory() as path,
            patch(
                "sglang.srt.model_loader.weight_utils.get_quantization_config",
                return_value=ModelSlimConfig,
            ),
        ):
            Path(path, "quant_model_description.json").write_text(json.dumps(desc))
            model = SimpleNamespace(
                quantization="modelslim", model_path=path, is_draft_model=False
            )
            for arch in ("DeepseekV4ForCausalLM", "DeepseekV4ForCausalLMDSpark"):
                model.hf_config = {"architectures": [arch]}
                mapped = get_quant_config(model, LoadConfig(), {}).quant_description
                self.assertEqual(mapped[target], "W4A8_DYNAMIC")
                self.assertEqual(mapped[draft], "W8A8_DYNAMIC")
            model.hf_config = {"architectures": ["OtherModel"]}
            other = get_quant_config(model, LoadConfig(), {}).quant_description
            self.assertIn(raw, other)
            self.assertNotIn(target, other)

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

    def test_v4_loads_float_weights_into_fused_and_split_projections(self):
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

        prefix = "model.layers.0.self_attn."
        cfg = ModelSlimConfig(
            {prefix + p + ".weight": "FLOAT" for p in ("wq_a", "wkv")}
        )
        q, kv = torch.arange(24, dtype=torch.bfloat16).view(6, 4).split((2, 4))
        # Load KV first. FLOAT projections have no destination for optional scales.
        source = [
            ("layers.0.attn.wkv.weight", kv),
            ("layers.0.attn.wq_a.weight", q),
            ("layers.0.attn.wkv.scale", torch.ones(4, 1)),
            ("layers.0.attn.wq_a.scale", torch.ones(2, 1)),
        ]
        for parts in ({"wqkv_a": 6}, {"wq_a": 2, "wkv": 4}):
            weights = {
                prefix + p + ".weight": self.make_linear(cfg, prefix + p, rows).weight
                for p, rows in parts.items()
            }
            model = SimpleNamespace(
                named_parameters=weights.items,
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
            DeepseekV4ForCausalLM.load_weights(model, source)
            torch.testing.assert_close(
                torch.cat(list(weights.values())), torch.cat([q, kv])
            )

    def test_engram_gate_basis_comes_from_weight_snapshot(self):
        from safetensors.torch import save_file

        from sglang.srt.layers.quantization.modelslim import engram
        from sglang.srt.runtime_context import get_context

        net = torch.nn.Module()
        net.layers = [SimpleNamespace(engram=SimpleNamespace(q_weight=torch.ones(2)))]
        cfg = SimpleNamespace(hidden_size=2, _name_or_path="stale/config/path")
        cfg.engram_rotation_config = {
            "value_projection_rotated": True,
            "value_basis": "quarot_global",
            "key_and_gate_basis": "original",
            "runtime_delta_rotation": False,
        }
        with (
            TemporaryDirectory() as snapshot,
            get_context().override_server_args(model_path="org/model", revision="rev"),
            patch(
                "sglang.srt.model_loader.loader.loaded_checkpoint_files",
                return_value=(snapshot, ()),
            ) as resolve,
        ):
            path = Path(snapshot) / "optional" / "quarot.safetensors"
            path.parent.mkdir()
            basis = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
            save_file({"global_rotation": basis.bfloat16()}, path)
            engram.load_gate_basis(cfg, net)
            resolve.assert_called_once_with("org/model", "rev")
            torch.testing.assert_close(net.engram_gate_basis, basis)
            self.assertNotIn("engram_gate_basis", net.state_dict())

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


class TestRmsnormBiasKeyDecisionTable(CustomTestCase):
    """The fake-RMSNorm bias guard's decision table, tested directly.

    ``_is_rmsnorm_bias_key`` decides whether a quant key may trigger
    ``_patch_rmsnorm_with_bias``: the patch only touches the ``RMSNorm``
    class — LayerNorm instances are never patched and keep their own
    forward — so a false positive would only make ``RMSNorm`` instances
    carry unnecessary bias handling. Each row pins one decision the
    trigger depends on, covering the config shapes seen in practice —
    attribute-style, dict-style, and nested ``text_config``.
    """

    INDEXER_KEY = "model.layers.0.indexer.k_norm.bias"

    def test_decision_table(self):
        rows = [
            # (name, hf_config, expected_is_rmsnorm_bias)
            # Non-string keys and bias-free names are never quant targets.
            (None, None, False),
            ("model.layers.0.post_attention_layernorm.weight", None, False),
            # A plain RMSNorm bias is genuine with or without a config.
            ("model.layers.0.post_attention_layernorm.bias", None, True),
            (
                "model.layers.0.post_attention_layernorm.bias",
                SimpleNamespace(index_k_norm_type="layer"),
                True,
            ),
            # The indexer k_norm follows the config's index_k_norm_type.
            (self.INDEXER_KEY, SimpleNamespace(index_k_norm_type="rms"), True),
            (self.INDEXER_KEY, SimpleNamespace(index_k_norm_type="layer"), False),
            (
                self.INDEXER_KEY,
                SimpleNamespace(index_k_norm_type="layernorm"),
                False,
            ),
            # Key absent from an attribute-style config: the indexer builds
            # a LayerNorm (its own getattr default is "layer").
            (self.INDEXER_KEY, SimpleNamespace(), False),
            # Dict-style configs carry the same value at the top level...
            (self.INDEXER_KEY, {"index_k_norm_type": "rms"}, True),
            (self.INDEXER_KEY, {"index_k_norm_type": "layernorm"}, False),
            # ...and nested inside text_config (multimodal checkpoints).
            (self.INDEXER_KEY, {"text_config": {"index_k_norm_type": "rms"}}, True),
            (
                self.INDEXER_KEY,
                {"text_config": {"index_k_norm_type": "layer"}},
                False,
            ),
            (
                self.INDEXER_KEY,
                SimpleNamespace(text_config=SimpleNamespace(index_k_norm_type="rms")),
                True,
            ),
            (
                self.INDEXER_KEY,
                SimpleNamespace(
                    text_config=SimpleNamespace(index_k_norm_type="layer")
                ),
                False,
            ),
            # No config at all: the norm type is undetermined, so the
            # pre-guard behavior (patch) is preserved rather than risk
            # silently dropping a genuine RMSNorm bias.
            (self.INDEXER_KEY, None, True),
            # The GLM vision merger norm is a LayerNorm regardless of the
            # indexer setting.
            (
                "model.visual.merger.post_projection_norm.bias",
                SimpleNamespace(index_k_norm_type="rms"),
                False,
            ),
        ]
        for name, hf_config, expected in rows:
            with self.subTest(name=name, hf_config=hf_config):
                self.assertEqual(
                    ModelSlimConfig._is_rmsnorm_bias_key(name, hf_config), expected
                )


class TestNonContigResidualGuard(CustomTestCase):
    """add_rmsnorm_bias must never see a non-contiguous residual.

    The sgl_kernel_npu op silently returns wrong results for a
    non-contiguous residual view (unlike torch_npu.npu_add_rms_norm,
    which tolerates them), so the wrapper forces a dense copy first —
    same treatment x already gets.
    """

    def _wrapped(self):
        import sglang.srt.layers.quantization.modelslim.modelslim as mod

        return mod.npu_wrapper_rmsnorm_forward(lambda self, *a, **k: None), mod

    def _fake_norm_module(self, fake_add):
        import sys
        import types

        norm = types.ModuleType("sgl_kernel_npu.operators.norm")
        norm.add_rmsnorm_bias = fake_add
        backup = sys.modules.get("sgl_kernel_npu.operators.norm")
        sys.modules["sgl_kernel_npu.operators.norm"] = norm
        return backup

    def test_wrapper_forces_residual_contiguous(self):
        import sys
        import torch

        T, H = 8, 64
        x = torch.randn(T, H)
        residual = torch.randn(H, T).t()  # non-contiguous [T, H]
        self.assertFalse(residual.is_contiguous())

        captured = {}

        def fake_add(x_, res_, w_, b_, eps_):
            captured["contig"] = res_.is_contiguous()
            captured["values_equal"] = torch.equal(res_, residual.contiguous())
            return x_, res_

        backup = self._fake_norm_module(fake_add)
        try:
            wrapped, _ = self._wrapped()
            wrapped(
                SimpleNamespace(
                    weight=SimpleNamespace(data=None),
                    bias=None,
                    variance_epsilon=1e-6,
                ),
                x,
                residual,
            )
        finally:
            if backup is None:
                sys.modules.pop("sgl_kernel_npu.operators.norm", None)
            else:
                sys.modules["sgl_kernel_npu.operators.norm"] = backup

        self.assertTrue(captured["contig"], "residual not forced contiguous")
        self.assertTrue(captured["values_equal"], "values changed by the copy")

    def test_contiguous_residual_passes_through(self):
        import sys
        import torch

        T, H = 8, 64
        x = torch.randn(T, H)
        residual = torch.randn(T, H)  # already contiguous

        captured = {}

        def fake_add(x_, res_, w_, b_, eps_):
            captured["same_obj"] = res_ is residual
            return x_, res_

        backup = self._fake_norm_module(fake_add)
        try:
            wrapped, _ = self._wrapped()
            wrapped(
                SimpleNamespace(
                    weight=SimpleNamespace(data=None),
                    bias=None,
                    variance_epsilon=1e-6,
                ),
                x,
                residual,
            )
        finally:
            if backup is None:
                sys.modules.pop("sgl_kernel_npu.operators.norm", None)
            else:
                sys.modules["sgl_kernel_npu.operators.norm"] = backup

        self.assertTrue(captured["same_obj"], "copy made for contiguous input")


if __name__ == "__main__":
    unittest.main()
