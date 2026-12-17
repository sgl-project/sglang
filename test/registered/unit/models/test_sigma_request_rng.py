import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.dllm.algorithm.sigma import SigmaDiffusion
from sglang.srt.dllm.config import DllmConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSigmaRequestRng(CustomTestCase):
    def setUp(self):
        config = DllmConfig(
            "SigmaDiffusion",
            {"steps": 1, "guidance_scale": 1},
            32,
            -1,
            2,
        )
        self.sampler = SigmaDiffusion(config)
        self.model = Mock(
            config=SimpleNamespace(embed_dim=2),
            gamma_bounds=torch.tensor([-2.0, 2.0]),
        )
        self.model.prepare_latents.side_effect = lambda z, gamma, previous: (z, z)
        self.model.readout.side_effect = lambda hidden, z, gamma: (
            hidden,
            torch.zeros_like(z),
        )
        self.runner = Mock(model=self.model)
        self.runner.forward.side_effect = lambda batch: SimpleNamespace(
            logits_output=SimpleNamespace(hidden_states=batch.input_embeds)
        )

    def trace(self, rids, seeds, offsets=None, *, all_steps=False):
        self.model.prepare_latents.reset_mock()
        offsets = offsets or [6] * len(rids)
        batch = SimpleNamespace(
            forward_mode=Mock(is_dllm_extend=lambda: True),
            rids=rids,
            extend_prefix_lens_cpu=offsets,
            batch_size=len(rids),
            input_ids=torch.zeros(len(rids) * 32, dtype=torch.long),
            dllm_sampling_seeds=seeds,
        )
        self.sampler.run(self.runner, batch)
        calls = self.model.prepare_latents.call_args_list
        return (
            torch.stack([call.args[0] for call in calls])
            if all_steps
            else calls[0].args[0]
        )

    def test_explicit_seed_is_independent_of_rid_and_batch_order(self):
        paired = self.trace(["a", "b"], [101, 202])
        renamed = self.trace(["different-a", "different-b"], [101, 202])
        reordered = self.trace(["b", "a"], [202, 101])
        torch.testing.assert_close(paired, renamed, rtol=0, atol=0)
        torch.testing.assert_close(paired, reordered.flip(0), rtol=0, atol=0)
        self.assertFalse(torch.equal(paired[0], paired[1]))

    def test_ddim_step_profiles_replay_exactly(self):
        for steps in (8, 32):
            with self.subTest(steps=steps):
                self.sampler.steps = steps
                batched = self.trace(["a", "b"], [101, 202], all_steps=True)
                single = self.trace(["renamed"], [101], all_steps=True)
                self.assertEqual(batched.shape[0], steps + 1)
                torch.testing.assert_close(batched[:, :1], single, rtol=0, atol=0)

    def test_seed_stream_changes_at_next_committed_block(self):
        first = self.trace(["a"], [101], [6])
        replay = self.trace(["renamed"], [101], [6])
        following = self.trace(["a"], [101], [38])
        torch.testing.assert_close(first, replay, rtol=0, atol=0)
        self.assertFalse(torch.equal(first, following))


if __name__ == "__main__":
    unittest.main()
