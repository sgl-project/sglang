"""ExaoneMoE states its attention window from `layer_types`. A hybrid
checkpoint states the tokens before the query (`sliding_window - 1`), to its
sliding layers and to the runner alike, and says that this window leaves the
query out; a full-attention checkpoint states none, whatever its
`sliding_window` holds."""

import unittest
from types import SimpleNamespace

from sglang.srt.models.exaone_moe import (
    ExaoneMoEForCausalLM,
    get_attention_sliding_window_size,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _runner_window(config):
    # The model's getter reads `self.config` alone.
    return ExaoneMoEForCausalLM.get_attention_sliding_window_size(
        SimpleNamespace(config=config)
    )


class TestExaoneMoESlidingWindow(CustomTestCase):
    def test_hybrid_checkpoint_states_the_tokens_before_the_query(self):
        config = SimpleNamespace(
            sliding_window=128,
            layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 2,
        )
        self.assertEqual(get_attention_sliding_window_size(config), 127)
        self.assertEqual(_runner_window(config), 127)
        # A decode gather that counts the query inside its window adds a key.
        self.assertIs(ExaoneMoEForCausalLM.attention_window_excludes_query, True)

    def test_full_attention_checkpoint_states_no_window(self):
        for sliding_window in (None, 128):
            with self.subTest(sliding_window=sliding_window):
                config = SimpleNamespace(
                    sliding_window=sliding_window,
                    layer_types=["full_attention"] * 4,
                )
                self.assertIsNone(get_attention_sliding_window_size(config))
                self.assertIsNone(_runner_window(config))


if __name__ == "__main__":
    unittest.main()
