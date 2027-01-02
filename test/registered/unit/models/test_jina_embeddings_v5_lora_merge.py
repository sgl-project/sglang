"""Tests for merging a jina-embeddings-v5 task adapter into the base weights."""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import save_file

from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.models import jina_embeddings_v5
from sglang.srt.models.jina_embeddings_v5 import (
    JinaEmbeddingsV5Model,
    _load_lora_deltas,
)
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_Q_PROJ = "layers.0.self_attn.q_proj"


def _write_adapter(adapter_dir, *, lora_a, lora_b, **config):
    save_file(
        {
            f"base_model.model.{_Q_PROJ}.lora_A.weight": lora_a,
            f"base_model.model.{_Q_PROJ}.lora_B.weight": lora_b,
        },
        os.path.join(adapter_dir, "adapter_model.safetensors"),
    )
    with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as f:
        json.dump({"r": 2, "lora_alpha": 8, **config}, f)


class TestJinaEmbeddingsV5LoraMerge(CustomTestCase):
    def test_delta_matches_peft_lora_forward(self):
        """The merged delta must reproduce PEFT's LoRA output, (alpha / r) * B(A(x)),
        under the base checkpoint's weight name."""
        torch.manual_seed(0)
        lora_a = torch.randn(2, 4)  # [r, in_features]
        lora_b = torch.randn(3, 2)  # [out_features, r]
        with tempfile.TemporaryDirectory() as adapter_dir:
            _write_adapter(adapter_dir, lora_a=lora_a, lora_b=lora_b)
            deltas = _load_lora_deltas(adapter_dir)

        self.assertEqual(list(deltas), [f"{_Q_PROJ}.weight"])
        x = torch.randn(5, 4)
        torch.testing.assert_close(
            x @ deltas[f"{_Q_PROJ}.weight"].T, (8 / 2) * (x @ lora_a.T @ lora_b.T)
        )

    def test_rejects_lora_variants_a_plain_merge_gets_wrong(self):
        """DoRA, rsLoRA and fan-in-fan-out adapters need other merge formulas."""
        for flag in ("use_dora", "use_rslora", "fan_in_fan_out"):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as adapter_dir:
                _write_adapter(
                    adapter_dir,
                    lora_a=torch.zeros(2, 4),
                    lora_b=torch.zeros(3, 2),
                    **{flag: True},
                )
                with self.assertRaisesRegex(ValueError, flag):
                    _load_lora_deltas(adapter_dir)


class TestJinaEmbeddingsV5Loading(CustomTestCase):
    def test_adapter_comes_from_the_base_weights_revision_and_cache(self):
        """The adapter must be read at the --revision and --download-dir of the base weights."""
        model_args = SimpleNamespace(revision="abc123", download_dir="/models")
        with (
            mock.patch.object(jina_embeddings_v5, "get_model", return_value=model_args),
            mock.patch.object(
                jina_embeddings_v5, "snapshot_download", return_value="/snapshot"
            ) as download,
        ):
            adapter_dir = jina_embeddings_v5._resolve_adapter_dir(
                name_or_path="jinaai/jina-embeddings-v5-text-small",
                task="text-matching",
            )

        self.assertEqual(adapter_dir, "/snapshot/adapters/text-matching")
        self.assertEqual(download.call_args.kwargs["revision"], "abc123")
        self.assertEqual(download.call_args.kwargs["cache_dir"], "/models")

    def test_rejects_a_presharded_load(self):
        """A presharded cache is keyed by shapes only and would replay another task's merge."""
        with mock.patch.object(
            jina_embeddings_v5,
            "get_model",
            return_value=SimpleNamespace(load_format="presharded"),
        ):
            with self.assertRaisesRegex(ValueError, "presharded"):
                JinaEmbeddingsV5Model(config=SimpleNamespace())

    def test_rejects_online_weight_updates(self):
        """An in-place weight update would not redo the adapter merge."""
        config = SimpleNamespace(default_task="retrieval", task_names=["retrieval"])
        with (
            mock.patch.object(
                jina_embeddings_v5,
                "get_model",
                return_value=SimpleNamespace(load_format="auto"),
            ),
            mock.patch.object(
                Qwen3ForCausalLM,
                "__init__",
                lambda self, *args, **kwargs: torch.nn.Module.__init__(self),
            ),
        ):
            model = JinaEmbeddingsV5Model(config=config)

        self.assertIn(
            "jina-embeddings-v5", _unsupported_derived_weight_cache_error(model)
        )


if __name__ == "__main__":
    unittest.main()
