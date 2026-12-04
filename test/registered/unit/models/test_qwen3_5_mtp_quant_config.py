import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.srt.layers.quantization.quark.utils import should_ignore_layer
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP, _mtp_quant_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")

# The real `mtp.*` exclude entries of the two AMD Quark MXFP4 checkpoints.
# Quark names layers in the checkpoint namespace, where the draft is prefixed
# `mtp.`. The two lists are identical apart from the routed experts:
# Qwen3.5-397B excludes all 512x3 draft expert projections, so its whole MTP
# module is bf16; Qwen3.8-2.4T excludes none of them, so its draft experts stay
# MXFP4 while attention, the shared expert and fc are bf16.
_MIXED_EXCLUDES = [  # amd/Qwen3.8-2.4T-A95B-Quark-MXFP4 (all 10 mtp.* entries)
    "mtp.fc",
    "mtp.layers.0.mlp.gate",
    "mtp.layers.0.mlp.shared_expert.down_proj",
    "mtp.layers.0.mlp.shared_expert.gate_proj",
    "mtp.layers.0.mlp.shared_expert.up_proj",
    "mtp.layers.0.mlp.shared_expert_gate",
    "mtp.layers.0.self_attn.k_proj",
    "mtp.layers.0.self_attn.o_proj",
    "mtp.layers.0.self_attn.q_proj",
    "mtp.layers.0.self_attn.v_proj",
]
_ALL_BF16_EXCLUDES = _MIXED_EXCLUDES + [  # amd/Qwen3.5-397B-A17B-MXFP4
    f"mtp.layers.0.mlp.experts.{expert}.{proj}"
    for expert in range(512)
    for proj in ("gate_proj", "up_proj", "down_proj")
]


class _FakeQuantConfig:
    def __init__(self, name, exclude_layers):
        self._name = name
        self.exclude_layers = list(exclude_layers)

    def get_name(self):
        return self._name


class TestQwen3_5MTPQuantConfig(CustomTestCase):
    def _resolve_checkpoint(self, shards):
        quant_config = _FakeQuantConfig("quark", _MIXED_EXCLUDES)
        with tempfile.TemporaryDirectory() as directory:
            files = []
            for i, tensors in enumerate(shards):
                filename = str(Path(directory) / f"shard-{i}.safetensors")
                save_file(tensors, filename)
                files.append(filename)
            resolved = Qwen3_5ForCausalLMMTP.resolve_checkpoint_quantization(
                quant_config, files
            )
        return quant_config, resolved

    def test_explicit_online_quantization_does_not_probe_checkpoint(self):
        quant_config = _FakeQuantConfig("quark", _MIXED_EXCLUDES)
        quant_config.online_scheme = "quark_mxfp4"
        self.assertIs(
            Qwen3_5ForCausalLMMTP.resolve_checkpoint_quantization(
                quant_config, ["must-not-be-opened.safetensors"]
            ),
            quant_config,
        )

    def test_bf16_mtp_without_expert_excludes(self):
        _, resolved = self._resolve_checkpoint(
            [
                {
                    "model.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(
                        4, 2, dtype=torch.uint8
                    )
                },
                {
                    "mtp.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(
                        4, 4, dtype=torch.bfloat16
                    )
                },
            ]
        )
        self.assertIsNone(resolved)

    def test_packed_mtp_expert_in_later_shard_keeps_quantization(self):
        quant_config, resolved = self._resolve_checkpoint(
            [
                {
                    "mtp.layers.0.mlp.shared_expert.gate_proj.weight": torch.zeros(
                        4, 4, dtype=torch.bfloat16
                    )
                },
                {
                    "mtp.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(
                        4, 4, dtype=torch.bfloat16
                    )
                },
                {
                    "mtp.layers.0.mlp.experts.1.gate_proj.weight": torch.zeros(
                        4, 2, dtype=torch.uint8
                    )
                },
            ]
        )
        self.assertIs(resolved, quant_config)

    def test_missing_draft_experts_keeps_quantization(self):
        quant_config, resolved = self._resolve_checkpoint(
            [
                {
                    "model.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(
                        4, 4, dtype=torch.bfloat16
                    )
                },
            ]
        )
        self.assertIs(resolved, quant_config)

    def test_draft_quantization_scale_keeps_quantization(self):
        quant_config, resolved = self._resolve_checkpoint(
            [
                {
                    "mtp.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(
                        4, 4, dtype=torch.bfloat16
                    ),
                    "mtp.layers.0.mlp.experts.0.gate_proj.weight_scale": torch.ones(1),
                },
            ]
        )
        self.assertIs(resolved, quant_config)

    def test_dense_bf16_mtp_skips_quantization(self):
        _, resolved = self._resolve_checkpoint(
            [
                {
                    "mtp.layers.0.mlp.gate_proj.weight": torch.zeros(
                        4, 4, dtype=torch.bfloat16
                    ),
                    "mtp.fc.weight": torch.zeros(4, 8, dtype=torch.bfloat16),
                },
            ]
        )
        self.assertIsNone(resolved)

    def _loader_quant_config(self, *, is_draft_model, use_safetensors=True):
        from sglang.srt.model_loader import loader

        checkpoint = _FakeQuantConfig("quark", _MIXED_EXCLUDES)
        with tempfile.TemporaryDirectory() as directory:
            filename = str(Path(directory) / "mtp.safetensors")
            save_file(
                {
                    "mtp.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(
                        4, 4, dtype=torch.bfloat16
                    )
                },
                filename,
            )
            model_loader = loader.DefaultModelLoader.__new__(loader.DefaultModelLoader)
            model_loader.load_config = object()
            model_config = SimpleNamespace(
                is_draft_model=is_draft_model,
                model_path=directory,
                revision=None,
                hf_config=None,
            )
            with (
                patch.object(
                    loader, "_get_quantization_config", return_value=checkpoint
                ),
                patch.object(
                    loader,
                    "get_model_architecture",
                    return_value=(Qwen3_5ForCausalLMMTP, "Qwen3_5ForCausalLMMTP"),
                ),
                patch.object(
                    loader.DefaultModelLoader,
                    "_prepare_weights",
                    return_value=(directory, [filename], use_safetensors),
                ) as prepare_weights,
                patch.object(
                    loader,
                    "maybe_add_mtp_safetensors",
                    side_effect=lambda files, *args: files,
                ),
            ):
                resolved = model_loader.model_quant_config(model_config)
        return checkpoint, resolved, prepare_weights

    def test_loader_builds_a_bf16_draft_unquantized(self):
        _, resolved, _ = self._loader_quant_config(is_draft_model=True)
        self.assertIsNone(resolved)

    def test_loader_does_not_probe_the_target_checkpoint(self):
        checkpoint, resolved, prepare_weights = self._loader_quant_config(
            is_draft_model=False
        )
        self.assertIs(resolved, checkpoint)
        prepare_weights.assert_not_called()

    def test_loader_keeps_quantization_without_safetensors(self):
        checkpoint, resolved, _ = self._loader_quant_config(
            is_draft_model=True, use_safetensors=False
        )
        self.assertIs(resolved, checkpoint)

    def test_mixed_quark_checkpoint_keeps_quantization(self):
        """Routed experts stay MXFP4, so the draft must stay quantized."""
        quant_config = _FakeQuantConfig("quark", _MIXED_EXCLUDES)

        self.assertIs(_mtp_quant_config(quant_config), quant_config)

    def test_fully_bf16_quark_checkpoint_skips_quantization(self):
        """Regression guard for #23146: a bf16 draft must stay unquantized."""
        quant_config = _FakeQuantConfig("quark", _ALL_BF16_EXCLUDES)

        self.assertIsNone(_mtp_quant_config(quant_config))

    def test_the_loader_reads_the_quant_config_the_mtp_keeps(self):
        """Before the draft is built, the loader answers with the quant config
        the MTP head keeps, so its `auto` KV cache dtype can be resolved then:
        a serialized NVFP4 checkpoint whose KV cache is FP8 ships its MTP head
        in BF16, so the target keeps FP8 KV and the draft BF16."""
        from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
        from sglang.srt.model_loader import loader

        checkpoint = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo="FP8",
            group_size=16,
            exclude_modules=[],
        )
        for model_class, kept in (
            (Qwen3_5ForCausalLM, checkpoint),
            (Qwen3_5ForCausalLMMTP, None),
        ):
            with (
                self.subTest(model_class=model_class.__name__),
                patch.object(
                    loader, "_get_quantization_config", return_value=checkpoint
                ),
                patch.object(
                    loader,
                    "get_model_architecture",
                    return_value=(model_class, model_class.__name__),
                ),
            ):
                built = loader.built_quant_config(
                    SimpleNamespace(hf_config=None), object()
                )
                self.assertIs(built, kept)

    def test_excluded_fused_attention_projection_is_ignored(self):
        """The mapping has to expand qkv_proj before the exclude list matches.

        Without it `should_ignore_layer` compares the fused name against
        `q_proj`/`k_proj`/`v_proj` entries, finds nothing, and the layer is
        quantized against bf16 checkpoint shards.
        """
        ignored = should_ignore_layer(
            "mtp.layers.0.self_attn.qkv_proj",
            ignore=_MIXED_EXCLUDES,
            fused_mapping=Qwen3_5ForCausalLMMTP.packed_modules_mapping,
        )

        self.assertTrue(ignored)


if __name__ == "__main__":
    unittest.main()
