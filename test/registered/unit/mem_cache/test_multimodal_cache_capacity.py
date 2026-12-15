"""Capacity reporting for the multimodal embedding cache."""

import torch

from sglang.srt.mem_cache.mm_cache_capacity import (
    EmbeddingCapacityView,
    estimate_bytes_per_token_from_model,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1024 * 1024
# Qwen3-VL-2B: merger out dim 2048 with three deepstack features, so the
# cached width is 2048 * (1 + 3) = 8192.
WIDTH = 8192
BYTES_PER_TOKEN = WIDTH * 2


class TestCapacityView(CustomTestCase):
    def test_budget_is_reported_in_visual_tokens(self):
        view = EmbeddingCapacityView(
            budget_bytes=100 * MIB, bytes_per_token=BYTES_PER_TOKEN
        )
        self.assertEqual(view.tokens_that_fit, 6400)
        line = view.format_lines("Qwen3-VL-2B")[0]
        self.assertIn("multimodal embedding cache budget is 100 MiB", line)
        self.assertIn("= 6400 visual tokens at 16384 bytes/token", line)

    def test_static_report_names_the_images_that_are_turned_away(self):
        view = EmbeddingCapacityView(
            budget_bytes=100 * MIB, bytes_per_token=BYTES_PER_TOKEN
        )
        lines = view.format_lines("Qwen3-VL-2B")
        self.assertEqual(len(lines), 2)
        self.assertIn("images larger than 6400 visual tokens are not cached", lines[1])
        self.assertIn("SGLANG_VLM_CACHE_SIZE_MB", lines[1])
        self.assertIn("SGLANG_VLM_HOST_CACHE_SIZE_MB", lines[1])
        self.assertIn("reserved out of the KV cache", lines[1])

    def test_host_tier_is_reported_only_when_enabled(self):
        off = EmbeddingCapacityView(
            budget_bytes=100 * MIB, bytes_per_token=BYTES_PER_TOKEN
        )
        self.assertFalse(any("host-RAM" in line for line in off.format_lines()))
        on = EmbeddingCapacityView(
            budget_bytes=100 * MIB,
            bytes_per_token=BYTES_PER_TOKEN,
            host_budget_bytes=512 * MIB,
        )
        host_line = on.format_lines()[-1]
        self.assertIn("host-RAM spill tier is 512 MiB", host_line)
        self.assertIn("SGLANG_VLM_HOST_CACHE_SIZE_MB", host_line)

    def test_width_is_unknown_before_the_first_request(self):
        view = EmbeddingCapacityView(budget_bytes=100 * MIB, bytes_per_token=None)
        self.assertIsNone(view.tokens_that_fit)
        self.assertIn("unknown before the first request", view.format_lines()[0])

    def test_unknown_width_still_reports_the_host_tier(self):
        view = EmbeddingCapacityView(
            budget_bytes=100 * MIB,
            bytes_per_token=None,
            host_budget_bytes=512 * MIB,
        )
        lines = view.format_lines()
        self.assertEqual(len(lines), 2)
        self.assertIn("unknown before the first request", lines[0])
        self.assertIn("host-RAM spill tier is 512 MiB", lines[1])
        self.assertIn("SGLANG_VLM_HOST_CACHE_SIZE_MB", lines[1])

    def test_estimate_reads_the_deepstack_expanded_width(self):
        class Visual:
            out_hidden_size = WIDTH
            dtype = torch.bfloat16

        class Model:
            visual = Visual()

        self.assertEqual(estimate_bytes_per_token_from_model(Model()), BYTES_PER_TOKEN)

    def test_estimate_is_none_without_a_hint(self):
        class Model:
            pass

        self.assertIsNone(estimate_bytes_per_token_from_model(Model()))


if __name__ == "__main__":
    import unittest

    unittest.main()
