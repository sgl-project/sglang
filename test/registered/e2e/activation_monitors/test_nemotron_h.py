"""Serve a standardized linear probe on a local Nemotron-H checkpoint."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import NemotronHConfig, NemotronHForCausalLM

from sglang import Engine
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")


class TestNemotronHProbe(CustomTestCase):
    def test_prompt_score_and_greedy_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model"
            probe_path = Path(directory) / "probe"
            probe_path.mkdir()
            config = NemotronHConfig(
                vocab_size=128,
                hidden_size=256,
                layers_block_type=["linear_attention", "full_attention"],
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                mamba_num_heads=8,
                max_position_embeddings=128,
            )
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                model = NemotronHForCausalLM(config).bfloat16()
            model.save_pretrained(model_path)
            prompt = [1, 7, 19]
            # At the first layer's input, the last prompt row is its embedding.
            hidden = model.get_input_embeddings().weight[prompt[-1]].detach().float()
            weights = {
                "layers.0.weight": torch.linspace(-1.0, 1.0, config.hidden_size)[None],
                "layers.0.mean": torch.full((config.hidden_size,), 0.125),
                "layers.0.scale": 1 / torch.linspace(0.5, 1.5, config.hidden_size),
                "bias": torch.tensor([0.25]),
            }
            expected = (
                (hidden - weights["layers.0.mean"]) * weights["layers.0.scale"]
            ) @ weights["layers.0.weight"][0] + weights["bias"][0]
            save_file(weights, probe_path / "model.safetensors")
            revision = "synthetic-v1"
            (probe_path / "config.json").write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        "architecture": "linear",
                        "base_model": {"id": str(model_path), "revision": revision},
                        "weights": "model.safetensors",
                        "tap_ids": ["layer.0.input"],
                        "outputs": [{"name": "score", "score_type": "logit"}],
                        "hidden_size": config.hidden_size,
                        "normalization": {"type": "per_tap_standardization"},
                    }
                )
            )
            options = dict(
                model_path=str(model_path),
                revision=revision,
                skip_tokenizer_init=True,
                attention_backend="triton",
                cuda_graph_config={
                    "prefill": {"backend": "disabled"},
                    "decode": {"backend": "disabled"},
                },
                max_total_tokens=256,
                max_running_requests=4,
                max_mamba_cache_size=16,
                disable_radix_cache=True,
            )
            sampling = {"temperature": 0, "max_new_tokens": 3, "ignore_eos": True}
            with Engine(**options) as baseline:
                reference = baseline.generate(
                    input_ids=prompt, sampling_params=sampling
                )
            monitor = {
                "name": "probe",
                "factory": "sglang.srt.activation_monitors.linear:create_linear_monitor",
                "config": {"checkpoint": str(probe_path)},
            }
            with Engine(**options, activation_monitors=[monitor]) as engine:
                result = engine.generate(
                    input_ids=prompt,
                    sampling_params=sampling,
                    return_activation_monitors=True,
                )
            self.assertEqual(result["output_ids"], reference["output_ids"])
            probe = result["meta_info"]["activation_monitors"]["probe"]
            self.assertEqual(probe["status"], "ok")
            scores = torch.tensor(probe["scores"])
            self.assertEqual(scores.shape, (3, 1))
            torch.testing.assert_close(scores[0, 0], expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
