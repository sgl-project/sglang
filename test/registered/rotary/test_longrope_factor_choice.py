import unittest
from tempfile import TemporaryDirectory

import torch
from transformers import Phi3Config

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.rotary_embedding.factory import _ROPE_DICT
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

HEAD_SIZE = 16
ORIGINAL_LENGTH = 8
MAX_LENGTH = 32
FACTORS = {
    "short": [1.0 + 0.1 * i for i in range(HEAD_SIZE // 2)],
    "long": [2.0 + 0.5 * i for i in range(HEAD_SIZE // 2)],
}
ROPE_SCALING = {
    "rope_type": "longrope",
    "short_factor": FACTORS["short"],
    "long_factor": FACTORS["long"],
    "original_max_position_embeddings": ORIGINAL_LENGTH,
}


class TestLongRoPEFactorChoice(CustomTestCase):
    """The rotation of a token must not depend on the other tokens of the
    forward pass: they are other chunks of its request, or other requests."""

    def setUp(self):
        _ROPE_DICT.clear()
        self.addCleanup(_ROPE_DICT.clear)

    def _rope(self, context_length=None):
        set_global_server_args_for_scheduler(
            ServerArgs(model_path="dummy", context_length=context_length)
        )
        return get_rope(
            HEAD_SIZE,
            HEAD_SIZE,
            MAX_LENGTH,
            10000,
            rope_scaling=ROPE_SCALING,
            dtype=torch.float32,
        )

    def _rotate(self, rope, positions):
        """The rotated unit vectors give cos and sin of every frequency."""
        x = torch.zeros(len(positions), HEAD_SIZE)
        x[:, : HEAD_SIZE // 2] = 1.0
        q, k = rope(torch.tensor(positions), x, x.clone())
        self.assertTrue(torch.equal(q, k))
        return q

    def _angles(self, rope, positions):
        q = self._rotate(rope, positions)
        cos, sin = q.chunk(2, dim=-1)
        return torch.atan2(sin, cos)

    def _expected(self, factors, positions):
        steps = torch.arange(0, HEAD_SIZE, 2) / HEAD_SIZE
        inv_freq = 1.0 / (torch.tensor(FACTORS[factors]) * 10000**steps)
        angles = torch.tensor(positions)[:, None] * inv_freq
        return torch.atan2(angles.sin(), angles.cos())

    def test_rotation_is_independent_of_the_batch(self):
        rope = self._rope(MAX_LENGTH)
        short, long = list(range(5)), list(range(20))
        alone = self._rotate(rope, short)
        batched = self._rotate(rope, long + short)
        self.assertTrue(torch.equal(batched[len(long) :], alone))
        # The first chunk of a long prompt stays inside the original length.
        self.assertTrue(
            torch.equal(self._rotate(rope, long[:ORIGINAL_LENGTH]), batched[:8])
        )

    def test_factors_follow_the_context_length(self):
        for context_length, factors in (
            (None, "short"),
            (ORIGINAL_LENGTH + 1, "long"),
            (ORIGINAL_LENGTH, "short"),
        ):
            with self.subTest(context_length=context_length):
                _ROPE_DICT.clear()
                positions = list(range(ORIGINAL_LENGTH))
                torch.testing.assert_close(
                    self._angles(self._rope(context_length), positions),
                    self._expected(factors, positions),
                )

    def test_default_context_length_keeps_the_short_factors(self):
        config = Phi3Config(
            architectures=["Phi3ForCausalLM"],
            hidden_size=2 * HEAD_SIZE,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=MAX_LENGTH,
            original_max_position_embeddings=ORIGINAL_LENGTH,
            rope_scaling=dict(ROPE_SCALING),
        )
        with TemporaryDirectory() as path:
            config.save_pretrained(path)
            for requested, served in (
                (None, ORIGINAL_LENGTH),
                (MAX_LENGTH, MAX_LENGTH),
            ):
                with self.subTest(context_length=requested):
                    model_config = ModelConfig(path, context_length=requested)
                    self.assertEqual(model_config.context_len, served)


if __name__ == "__main__":
    unittest.main()
