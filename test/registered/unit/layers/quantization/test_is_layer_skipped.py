import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.layers.quantization.awq.awq import (
    AWQConfig,
    AWQMarlinConfig,
    is_layer_skipped_awq,
)
from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.model_loader.weight_utils import _maybe_attach_checkpoint_tensor_names
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


# Qwen3-Next FP8 actually publishes the equivalent of this in
# packed_modules_mapping (qwen3_next.py:908-911). in_proj_ba / in_proj_qkvz
# are deliberately omitted because they are real, unified tensors.
QWEN3_NEXT_FUSED_MAPPING = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}


def _qwen3_next_ignored_layers(layer_idx: int, name: str) -> list:
    # Mirrors the normalization in Fp8Config.from_config: each entry is kept in
    # both "model.<...>" and bare "<...>" forms.
    base = f"layers.{layer_idx}.linear_attn.{name}"
    return [base, f"model.{base}"]


class TestIsLayerSkipped(CustomTestCase):
    def test_qwen3_next_in_proj_ba_is_skipped(self):
        # Regression for #23467: in_proj_ba is a unified tensor in the FP8
        # checkpoint. modules_to_not_convert lists it explicitly, so it must
        # bypass FP8 quantization (otherwise validate_block_quant_shapes raises
        # on output_partition_size=8 vs block_n=128 at tp=4).
        prefix = "model.layers.0.linear_attn.in_proj_ba"
        ignored = _qwen3_next_ignored_layers(0, "in_proj_ba")
        self.assertTrue(is_layer_skipped(prefix, ignored, QWEN3_NEXT_FUSED_MAPPING))

    def test_mlp_gate_does_not_match_gate_up_proj(self):
        # The motivation for #23467: an entry "mlp.gate" in
        # modules_to_not_convert must NOT skip a sibling "mlp.gate_up_proj".
        ignored = ["mlp.gate"]
        self.assertFalse(
            is_layer_skipped("model.layers.0.mlp.gate_up_proj", ignored, {})
        )
        self.assertTrue(is_layer_skipped("model.layers.0.mlp.gate", ignored, {}))

    def test_trailing_dot_prefix_matches_child_modules(self):
        # Mixed-precision checkpoints may use a trailing-dot layer prefix to keep
        # every module under the layer in higher precision.
        ignored = ["model.layers.34."]
        self.assertTrue(
            is_layer_skipped("model.layers.34.mlp.experts.0.down_proj", ignored, {})
        )
        self.assertFalse(
            is_layer_skipped("model.layers.340.mlp.experts.0.down_proj", ignored, {})
        )


def _fp8_ignored_layers(modules_to_not_convert: list) -> list:
    # Same normalization as Fp8Config.from_config.
    ignored = []
    for layer in modules_to_not_convert:
        base = layer.removeprefix("model.")
        ignored += [base, f"model.{base}"]
    return ignored


# Step-3.5-Flash-FP8 lists its BF16 dense layers under SGLang's fused names.
# Step3p5ForCausalLM has no packed_modules_mapping, so Fp8Config's is {}.
STEP3P5_FP8_IGNORED = _fp8_ignored_layers(
    [
        "model.layers.4.self_attn.qkv_proj",
        "model.layers.4.share_expert.gate_up_proj",
        "model.layers.4.moe.gate",
    ]
)


class TestIsLayerSkippedFusedNames(CustomTestCase):
    def test_listed_fused_name_skips_the_fused_layer(self):
        for name in ("self_attn.qkv_proj", "share_expert.gate_up_proj"):
            with self.subTest(name=name):
                self.assertTrue(
                    is_layer_skipped(f"model.layers.4.{name}", STEP3P5_FP8_IGNORED)
                )

    def test_listed_fused_name_does_not_reach_other_layers(self):
        self.assertFalse(
            is_layer_skipped("model.layers.44.self_attn.qkv_proj", STEP3P5_FP8_IGNORED)
        )
        self.assertFalse(
            is_layer_skipped("model.layers.4.moe.experts", STEP3P5_FP8_IGNORED)
        )

    def test_listed_shard_names_skip_the_fused_layer(self):
        ignored = _fp8_ignored_layers(
            [
                "model.layers.4.self_attn.q_proj",
                "model.layers.4.self_attn.k_proj",
                "model.layers.4.self_attn.v_proj",
                "model.layers.4.share_expert.gate_proj",
                "model.layers.4.share_expert.up_proj",
            ]
        )
        for mapping in ({}, QWEN3_NEXT_FUSED_MAPPING):
            for name in ("self_attn.qkv_proj", "share_expert.gate_up_proj"):
                with self.subTest(name=name, declared_mapping=bool(mapping)):
                    self.assertTrue(
                        is_layer_skipped(f"model.layers.4.{name}", ignored, mapping)
                    )

    def test_partially_listed_shards_still_raise(self):
        # "v_proj" names a shard, not the fused qkv_proj, so the check still
        # sees q/k quantized and v unquantized.
        ignored = _fp8_ignored_layers(["model.layers.4.self_attn.v_proj"])
        with self.assertRaisesRegex(ValueError, "same precision"):
            is_layer_skipped("model.layers.4.self_attn.qkv_proj", ignored)


# modules_to_not_convert from QuantTrio/Qwen3.6-27B-AWQ (and Qwen3.5-27B-AWQ),
# which stores the listed q/k/v shards as dense fp16.
QWEN3_6_AWQ_NOT_CONVERT = [
    "visual",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "model.layers.0.",
    "mtp",
]
QWEN3_6_LAYER_PREFIX = "model.language_model.layers.3"
# Qwen3_5ForConditionalGeneration.packed_modules_mapping (qwen3_5.py).
QWEN3_5_MAPPING = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}


def _awq_config(modules_to_not_convert, packed_modules_mapping=None, cls=AWQConfig):
    config = {
        "quant_method": "awq",
        "bits": 4,
        "group_size": 128,
        "zero_point": True,
        "modules_to_not_convert": modules_to_not_convert,
    }
    if packed_modules_mapping is not None:
        config["packed_modules_mapping"] = packed_modules_mapping
    return cls.from_config(config)


def _skipped(prefix, modules_to_not_convert, packed_modules_mapping=None):
    return is_layer_skipped_awq(
        prefix,
        modules_to_not_convert=modules_to_not_convert,
        quant_config=_awq_config(modules_to_not_convert, packed_modules_mapping),
    )


class TestIsLayerSkippedAWQ(CustomTestCase):
    def test_fused_layer_follows_its_listed_shards(self):
        """A fused qkv_proj is unquantized when the list names all its shards."""
        for mapping in (QWEN3_5_MAPPING, None):
            with self.subTest(declared_mapping=mapping is not None):
                self.assertTrue(
                    _skipped(
                        f"{QWEN3_6_LAYER_PREFIX}.self_attn.qkv_proj",
                        QWEN3_6_AWQ_NOT_CONVERT,
                        mapping,
                    )
                )

    def test_layers_not_listed_stay_quantized(self):
        for name in (
            "self_attn.o_proj",
            "mlp.gate_up_proj",
            "linear_attn.in_proj_qkvz",
        ):
            with self.subTest(name=name):
                self.assertFalse(
                    _skipped(
                        f"{QWEN3_6_LAYER_PREFIX}.{name}",
                        QWEN3_6_AWQ_NOT_CONVERT,
                        QWEN3_5_MAPPING,
                    )
                )

    @staticmethod
    def _qwen2_5_vl_mapping():
        from sglang.srt.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

        return Qwen2_5_VLForConditionalGeneration.packed_modules_mapping

    def test_qwen2_5_vl_text_qkv_follows_its_listed_shards(self):
        """Listing the text q/k/v makes the text self_attn.qkv_proj dense."""
        not_convert = ["attn.q_proj", "attn.k_proj", "attn.v_proj"]
        self.assertTrue(
            _skipped(
                "model.layers.0.self_attn.qkv_proj",
                not_convert,
                self._qwen2_5_vl_mapping(),
            )
        )

    def test_qwen2_5_vl_vision_qkv_is_one_tensor(self):
        """The vision attn.qkv_proj is not stacked, so text shard names leave it quantized."""
        not_convert = ["attn.q_proj", "attn.k_proj", "attn.v_proj"]
        self.assertFalse(
            _skipped(
                "visual.blocks.0.attn.qkv_proj",
                not_convert,
                self._qwen2_5_vl_mapping(),
            )
        )
        self.assertTrue(
            _skipped(
                "visual.blocks.0.attn.qkv_proj", ["visual"], self._qwen2_5_vl_mapping()
            )
        )

    def test_manifest_overrides_exclusions_across_awq_configs(self):
        """Mapped vision tensors and split text projections take precedence over exclusions."""
        from sglang.srt.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

        vision = "visual.blocks.0.attn.qkv_proj"
        text = "model.layers.0.self_attn"
        names = [
            "model.visual.blocks.0.attn.qkv.weight",
            *(f"{text}.{proj}_proj.qweight" for proj in "qkv"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": dict.fromkeys(names, "model.safetensors")})
            )
            model = SimpleNamespace(model_path=folder, revision=None)
            for cls in (AWQConfig, AWQMarlinConfig, MoeWNA16Config):
                with (
                    self.subTest(config=cls.__name__),
                    patch(
                        "sglang.srt.layers.quantization.awq.awq.verify_marlin_supported"
                    ),
                    patch(
                        "sglang.srt.layers.quantization.moe_wna16.get_device_capability",
                        return_value=(8, 0),
                    ),
                ):
                    config = _awq_config([text], self._qwen2_5_vl_mapping(), cls)
                    _maybe_attach_checkpoint_tensor_names(config, model, LoadConfig())
                    config.apply_weight_name_mapper(
                        Qwen2_5_VLForConditionalGeneration.hf_to_sglang_mapper
                    )
                    self.assertTrue(config.is_linear_unquantized(vision))
                    self.assertFalse(config.is_linear_unquantized(f"{text}.qkv_proj"))
                    config.set_checkpoint_tensor_names(None)
                    self.assertTrue(config.is_linear_unquantized(f"{text}.qkv_proj"))

    def test_direct_manifest_hit_precedes_fusion(self):
        """A single checkpoint tensor takes precedence over a declared fusion."""
        config = _awq_config(["mlp"], {"query_key_value": ["query", "key", "value"]})
        config.set_checkpoint_tensor_names(
            ["attn.query_key_value.weight", "mlp.gate_up_proj.qweight"]
        )
        self.assertTrue(config.is_linear_unquantized("attn.query_key_value"))
        self.assertFalse(config.is_linear_unquantized("mlp.gate_up_proj"))

    def test_manifest_requires_exact_scoped_shards(self):
        """Only K=V layers can omit v_proj, including under a multimodal wrapper."""
        attn = "layers.0.self_attn"
        other = "layers.1.self_attn"
        for root in ("model", "model.language_model"):
            with self.subTest(root=root):
                config = _awq_config([])
                config.set_checkpoint_tensor_names(
                    [
                        f"{layer}.{proj}_proj.weight"
                        for layer in (attn, other)
                        for proj in ("q", "k")
                    ]
                )
                config.update_packed_modules_mapping(
                    {f"{attn}.qkv_proj": [f"{attn}.q_proj", f"{attn}.k_proj"]}
                )
                self.assertTrue(config.is_linear_unquantized(f"{root}.{attn}.qkv_proj"))
                with self.assertRaisesRegex(ValueError, "v_proj"):
                    config.is_linear_unquantized(f"{root}.{other}.qkv_proj")

    def test_manifest_rejects_mixed_precision(self):
        config = _awq_config(["mlp"])
        config.set_checkpoint_tensor_names(
            ["mlp.gate_proj.weight", "mlp.up_proj.qweight"]
        )
        with self.assertRaisesRegex(ValueError, "same precision"):
            config.is_linear_unquantized("mlp.gate_up_proj")

    def test_shard_name_match_does_not_decide_for_the_other_shards(self):
        """Whisper: "v_proj" inside "kv_proj" leaves K quantized, so it is rejected."""
        mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "kv_proj": ["k_proj", "v_proj"],
        }
        with self.assertRaisesRegex(ValueError, "same precision"):
            _skipped("model.decoder.layers.0.encoder_attn.kv_proj", ["v_proj"], mapping)

    def test_unlisted_v_proj_does_not_follow_k_proj(self):
        """Whisper self-attention has a real v_proj, so dense q/k alone is rejected."""
        mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "kv_proj": ["k_proj", "v_proj"],
        }
        with self.assertRaisesRegex(ValueError, "same precision"):
            _skipped(
                "model.decoder.layers.0.self_attn.qkv_proj",
                ["self_attn.q_proj", "self_attn.k_proj"],
                mapping,
            )

    def test_router_entry_does_not_split_gate_up_proj(self):
        """ "mlp.gate" names the MoE router, not the gate_proj shard of a dense MLP."""
        for not_convert in (["mlp.gate"], ["gate"]):
            with self.subTest(not_convert=not_convert):
                self.assertFalse(
                    _skipped("model.layers.0.mlp.gate_up_proj", not_convert)
                )
                self.assertFalse(
                    _skipped(
                        "model.layers.3.mlp.shared_experts.gate_up_proj", not_convert
                    )
                )

    def test_layer_entry_does_not_reach_later_layers(self):
        """ "model.layers.1" names layer 1, not layers 10-19."""
        not_convert = ["model.layers.1"]
        self.assertTrue(_skipped("model.layers.1.self_attn.qkv_proj", not_convert))
        self.assertFalse(_skipped("model.layers.12.self_attn.qkv_proj", not_convert))

    def test_partially_listed_fused_layer_raises(self):
        with self.assertRaisesRegex(ValueError, "same precision"):
            _skipped(
                f"{QWEN3_6_LAYER_PREFIX}.self_attn.qkv_proj",
                ["self_attn.q_proj"],
                QWEN3_5_MAPPING,
            )

    def test_from_config_reads_the_model_packed_modules_mapping(self):
        """A fusion only the model's packed_modules_mapping knows is expanded."""
        not_convert = ["block.x_proj", "block.y_proj"]
        prefix = f"{QWEN3_6_LAYER_PREFIX}.block.xy_proj"
        self.assertTrue(
            _skipped(prefix, not_convert, {"xy_proj": ["x_proj", "y_proj"]})
        )
        self.assertFalse(_skipped(prefix, not_convert))


if __name__ == "__main__":
    unittest.main()
