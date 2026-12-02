"""Keep the Muse Spark large-prefill exchange inside the layout it was measured on."""

import unittest

from sglang.srt.layers.communication.muse_spark_exchange import (
    exchange_layout_supported,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

# 8 Hopper GPUs, TP8 attention without DP, EP8 experts, a Muse Spark model.
MEASURED = dict(
    enabled=True,
    cuda=True,
    world_size=8,
    major=9,
    attention_tp=8,
    attention_dp=1,
    expert_ep=8,
    deterministic=False,
    muse_model=True,
)


class TestMuseSparkExchangeLayout(CustomTestCase):
    def supported(self, **overrides) -> bool:
        return bool(exchange_layout_supported(**{**MEASURED, **overrides}))

    def test_measured_layout_is_supported(self):
        self.assertTrue(self.supported())

    def test_another_model_is_declined_by_default(self):
        layout = dict(MEASURED)
        del layout["muse_model"]
        self.assertFalse(exchange_layout_supported(**layout))

    def test_each_requirement_declines_alone(self):
        for name, value in (
            ("enabled", False),
            ("cuda", False),
            ("muse_model", False),
            ("deterministic", True),
            ("attention_dp", 2),
            ("attention_tp", 4),
            ("expert_ep", 4),
            ("expert_ep", 1),
        ):
            with self.subTest(name=name, value=value):
                self.assertFalse(self.supported(**{name: value}))

    def test_other_architectures_and_world_sizes_are_declined(self):
        for major in (7, 8, 10, 12):
            with self.subTest(major=major):
                self.assertFalse(self.supported(major=major))
        for world_size in (1, 2, 4, 7, 9, 16):
            with self.subTest(world_size=world_size):
                # TP and EP follow the world size, so only the size gate decides.
                self.assertFalse(
                    self.supported(
                        world_size=world_size,
                        attention_tp=world_size,
                        expert_ep=world_size,
                    )
                )


if __name__ == "__main__":
    unittest.main()
