"""ExaoneMoE states its attention window from `layer_types`. A hybrid
checkpoint gives its sliding layers the tokens before the query
(`sliding_window - 1`) and the runner the whole window, the query's own key
among them; a full-attention checkpoint states none, whatever its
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
    def test_hybrid_checkpoint_layers_mask_and_runner_reads(self):
        config = SimpleNamespace(
            sliding_window=128,
            layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 2,
        )
        # A sliding layer masks to the 127 tokens before the query; a decode
        # query reads those and its own key.
        self.assertEqual(get_attention_sliding_window_size(config), 127)
        self.assertEqual(_runner_window(config), 128)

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
