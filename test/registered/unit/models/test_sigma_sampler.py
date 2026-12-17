import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.dllm.algorithm.sigma import SigmaDiffusion
from sglang.srt.dllm.config import DllmConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSigmaSampler(CustomTestCase):
    def test_algorithm_config_preserves_shared_options(self):
        SigmaDiffusion.validate_algorithm_config(
            {"block_size": 32, "capture_input_preparation": False, "sampler": "ddpm"}
        )

    def test_algorithm_config_rejects_invalid_values(self):
        for options, message in (
            ({"step_graph": True}, "step_graph"),
            ({"block_size": 32.0}, "block_size"),
            ({"capture_input_preparation": 1}, "capture_input_preparation"),
            ({"steps": True}, "steps"),
            ({"score_temp": "0.3"}, "score_temp"),
            ({"guidance_scale": float("inf")}, "guidance_scale"),
            ({"step_graphs": True}, "step_graphs requires"),
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, message),
            ):
                SigmaDiffusion.validate_algorithm_config(options)

    def test_guidance_updates_latents_and_preserves_conditional_feedback(self):
        config = DllmConfig("SigmaDiffusion", {"steps": 1, "score_temp": 1}, 32, -1, 1)
        algorithm = SigmaDiffusion(config)
        batch = SimpleNamespace(
            forward_mode=Mock(is_dllm_extend=lambda: True),
            batch_size=1,
            rids=["test-request"],
            extend_prefix_lens_cpu=[0],
            input_ids=torch.zeros(32, dtype=torch.long),
            positions=torch.arange(32),
        )
        model = Mock(
            config=SimpleNamespace(embed_dim=2), gamma_bounds=torch.tensor([-2.0, 2.0])
        )
        model.prepare_latents.side_effect = lambda z, gamma, previous: (z, z)
        runner = Mock(model=model)
        runner.forward.side_effect = lambda batch: SimpleNamespace(
            logits_output=SimpleNamespace(hidden_states=batch.input_embeds)
        )
        means = torch.ones(1, 32, 2)
        logits = torch.tensor([0.0, 1.0]).expand_as(means)
        model.readout.side_effect = [(logits, means), (logits, -means), (logits, means)]
        _, tokens, *_ = algorithm.run(runner, batch)
        start, end = model.prepare_latents.call_args_list
        z, noisy, feedback = start.args
        updated, clean, feedback_next = end.args
        self.assertIsNone(feedback)
        torch.testing.assert_close(feedback_next, means)
        guided = 5 * means
        eps = (z - torch.sigmoid(-noisy).sqrt() * guided) / torch.sigmoid(noisy).sqrt()
        expected = (
            torch.sigmoid(-clean).sqrt() * guided + torch.sigmoid(clean).sqrt() * eps
        )
        torch.testing.assert_close(updated, expected)
        torch.testing.assert_close(tokens[0], torch.ones(32, dtype=torch.long))
        self.assertEqual(runner.forward.call_count, 2)
        self.assertEqual(model.encode.call_count, 1)

    def test_replayed_block_noise_is_independent_of_batch_row(self):
        config = DllmConfig(
            "SigmaDiffusion",
            {"steps": 2, "sampler": "ddpm", "guidance_scale": 1},
            32,
            -1,
            2,
        )
        sampler = SigmaDiffusion(config)
        model = Mock(
            config=SimpleNamespace(embed_dim=2), gamma_bounds=torch.tensor([-2.0, 2.0])
        )
        model.prepare_latents.side_effect = lambda z, gamma, previous: (z, z)
        model.readout.side_effect = lambda hidden, z, gamma: (
            hidden,
            torch.zeros_like(z),
        )
        runner = Mock(model=model)
        runner.forward.side_effect = lambda batch: SimpleNamespace(
            logits_output=SimpleNamespace(hidden_states=batch.input_embeds)
        )

        def trace(rids, offsets):
            model.prepare_latents.reset_mock()
            batch = SimpleNamespace(
                forward_mode=Mock(is_dllm_extend=lambda: True),
                rids=rids,
                extend_prefix_lens_cpu=offsets,
                batch_size=len(rids),
                input_ids=torch.zeros(len(rids) * 32, dtype=torch.long),
            )
            sampler.run(runner, batch)
            return torch.stack(
                [call.args[0] for call in model.prepare_latents.call_args_list]
            )

        paired = trace(["a", "b"], [6, 38])
        reordered = trace(["b", "a"], [38, 6])
        torch.testing.assert_close(paired, reordered.flip(1), rtol=0, atol=0)
        torch.testing.assert_close(paired[:, 1:], trace(["b"], [38]), rtol=0, atol=0)
        self.assertFalse(torch.equal(paired[0, 1], trace(["b"], [70])[0, 0]))


if __name__ == "__main__":
    unittest.main()
