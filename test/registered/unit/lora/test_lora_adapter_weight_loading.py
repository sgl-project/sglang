# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for ownership of disk-loaded LoRA weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.lora.lora import LoRAAdapter
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_LAYER_WEIGHT = "base_model.model.model.layers.0.o_proj.lora_A.weight"
_EMBEDDING_WEIGHT = "base_model.model.model.embed_tokens.lora_embedding_A"
_ADDED_WEIGHT = "input_embeddings"


def make_adapter(path: Path) -> LoRAAdapter:
    return LoRAAdapter(
        uid="adapter",
        config=SimpleNamespace(
            path=str(path),
            hf_config={"peft_type": "LORA"},
            lora_alpha=2,
            r=2,
            target_modules=["o_proj", "embed_tokens"],
            lora_added_tokens_size=2,
        ),
        base_hf_config=SimpleNamespace(num_hidden_layers=1),
        load_config=LoadConfig(),
        lora_backend=None,
    )


class TestLoRAAdapterWeightLoading(CustomTestCase):
    @unittest.skipUnless(Path("/proc/self/maps").is_file(), "requires Linux procfs")
    def test_disk_load_releases_safetensors_mapping(self):
        expected = {
            _LAYER_WEIGHT: torch.arange(8, dtype=torch.float32).reshape(2, 4),
            _EMBEDDING_WEIGHT: torch.full((2, 4), 3.0),
            _ADDED_WEIGHT: torch.full((2, 4), 5.0),
        }
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "adapter_model.safetensors"
            save_file(expected, checkpoint)
            adapter = make_adapter(checkpoint.parent)
            maps = Path("/proc/self/maps")

            def mapped_weights(_loader, source):
                self.assertEqual(source.model_or_path, directory)
                with safe_open(checkpoint, framework="pt", device="cpu") as reader:
                    for name in reader.keys():
                        weight = reader.get_tensor(name)
                        self.assertTrue(str(checkpoint) in maps.read_text())
                        yield name, weight

            with patch.object(
                DefaultModelLoader, "_get_weights_iterator", mapped_weights
            ):
                adapter.initialize_weights()

            self.assertFalse(
                str(checkpoint) in maps.read_text(),
                "cached adapter tensors still map the checkpoint file",
            )
            for actual, name in (
                (adapter.layers[0].weights[_LAYER_WEIGHT], _LAYER_WEIGHT),
                (adapter.embedding_layers[_EMBEDDING_WEIGHT], _EMBEDDING_WEIGHT),
                (adapter.added_tokens_embeddings[_ADDED_WEIGHT], _ADDED_WEIGHT),
            ):
                torch.testing.assert_close(actual, expected[name])

    def test_in_memory_cpu_weight_keeps_existing_no_copy_behavior(self):
        adapter = make_adapter(Path("."))
        weight = torch.ones((2, 4))
        adapter.initialize_weights_from_tensors({_LAYER_WEIGHT: weight})
        self.assertIs(adapter.layers[0].weights[_LAYER_WEIGHT], weight)


if __name__ == "__main__":
    unittest.main()
