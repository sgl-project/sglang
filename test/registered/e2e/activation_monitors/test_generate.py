"""Monitor scores survive the real Engine's batching and streaming paths."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang import Engine
from sglang.srt.configs.beam import BeamConfig
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")


class TestActivationMonitorGenerate(CustomTestCase):
    engine = None
    temporary = None
    engine_options = {
        "disable_hybrid_swa_memory": True,
        "cuda_graph_config": {
            "decode": {"backend": "full", "bs": [1, 2, 4], "max_bs": 4},
            "prefill": {
                "backend": "full",
                "bs": [1, 2, 4, 8, 16],
                "max_bs": 16,
                "full_prefill_max_req": 4,
            },
        },
    }

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="activation-monitor-")
        model = Path(cls.temporary.name) / "model"
        probe = Path(cls.temporary.name) / "probe"
        probe.mkdir()
        config = BeamConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=12,
            num_key_value_heads=2,
            head_dim=64,
            max_position_embeddings=512,
            sliding_window=128,
            layer_types=["sliding_attention", "full_attention"] * 2,
            mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
            moe_intermediate_size=128,
            num_experts=16,
            num_experts_per_tok=8,
            n_group=8,
            topk_group=4,
            architectures=["BeamForCausalLM"],
            torch_dtype="bfloat16",
        )
        config.save_pretrained(model)
        save_file(
            {
                f"layers.{layer}.weight": torch.linspace(
                    -100, 100, 2 * config.hidden_size
                ).reshape(2, config.hidden_size)
                for layer in (0, config.num_hidden_layers)
            },
            probe / "model.safetensors",
        )
        outputs = [{"name": name, "score_type": "logit"} for name in ("a", "b")]
        (probe / "config.json").write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "architecture": "linear",
                    "base_model": {"id": str(model), "revision": "synthetic-v1"},
                    "weights": "model.safetensors",
                    "tap_ids": ["layer.0.input", "model.final_residual"],
                    "outputs": outputs,
                }
            )
        )
        cls.engine = Engine(
            model_path=str(model),
            load_format="dummy",
            revision="synthetic-v1",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            random_seed=42,
            max_total_tokens=2048,
            max_running_requests=4,
            chunked_prefill_size=128,
            max_prefill_tokens=256,
            context_length=512,
            mem_fraction_static=0.3,
            attention_backend="flashinfer",
            stream_interval=2,
            **cls.engine_options,
            activation_monitors=[
                {
                    "name": "probe",
                    "factory": "sglang.srt.activation_monitors.linear:create_linear_monitor",
                    "config": {"checkpoint": str(probe)},
                }
            ],
        )

    @classmethod
    def tearDownClass(cls):
        if cls.engine is not None:
            cls.engine.shutdown()
        if cls.temporary is not None:
            cls.temporary.cleanup()

    def test_batch_and_stream_scores(self):
        prompts = [[1, 2, 3, 4], [5, 6, 7, 8, 9, 10]]
        params = {"max_new_tokens": 8, "temperature": 0, "ignore_eos": True}
        self.engine.flush_cache()
        unrequested = self.engine.generate(input_ids=prompts, sampling_params=params)
        self.engine.flush_cache()
        output = self.engine.generate(
            input_ids=prompts, sampling_params=params, return_activation_monitors=True
        )
        self.assertEqual(len(output), len(prompts))
        for a, b in zip(unrequested, output):
            self.assertNotIn("activation_monitors", a["meta_info"])
            self.assertEqual(a["output_ids"], b["output_ids"])
            monitor = b["meta_info"]["activation_monitors"]["probe"]
            self.assertEqual(monitor["status"], "ok")
            self.assertEqual(len(b["output_ids"]), 8)
            self.assertEqual(torch.tensor(monitor["scores"]).shape, (8, 2))
            self.assertTrue(torch.isfinite(torch.tensor(monitor["scores"])).all())
            self.assertEqual([item["name"] for item in monitor["outputs"]], ["a", "b"])

        # Compare identical cache/batch shapes to avoid BF16 rounding differences.
        self.engine.flush_cache()
        single = self.engine.generate(
            input_ids=prompts[0],
            sampling_params=params,
            return_activation_monitors=True,
        )
        self.engine.flush_cache()
        streamed = []
        streamed_ids = []
        for chunk in self.engine.generate(
            input_ids=prompts[0],
            sampling_params=params,
            stream=True,
            return_activation_monitors=True,
        ):
            monitor = chunk["meta_info"]["activation_monitors"]["probe"]
            self.assertEqual(monitor["status"], "ok")
            self.assertEqual(monitor["token_start"], len(streamed))
            streamed.extend(monitor["scores"])
            streamed_ids = chunk["output_ids"]
        self.assertEqual(streamed_ids, single["output_ids"])
        torch.testing.assert_close(
            torch.tensor(streamed),
            torch.tensor(single["meta_info"]["activation_monitors"]["probe"]["scores"]),
            rtol=2e-3,
            atol=2e-3,
        )
        zero = self.engine.generate(
            input_ids=prompts[0],
            sampling_params={"max_new_tokens": 0},
            return_activation_monitors=True,
        )
        self.assertEqual(
            zero["meta_info"]["activation_monitors"]["probe"]["scores"], []
        )


if __name__ == "__main__":
    unittest.main()
