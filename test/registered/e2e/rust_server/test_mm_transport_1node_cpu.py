"""Rust server multimodal hand-off: one node, TP 1, ``--mm-feature-transport cpu``.

The single-rank layout hands features over inline (a numpy array owning the
Rust vector, viewed by torch). Guards the hand-off staying zero-copy under the
default transport, which is the layout every 1-GPU VLM deployment runs.
"""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.rust_mm_transport_fixture import (
    VISION_BLOCK,
    RustMmTransportServerBase,
    solid_image_data_url,
)

register_cuda_ci(est_time=54, stage="base-b", runner_config="1-gpu-small")


class TestRustMmTransport1NodeCpu(RustMmTransportServerBase):
    transport = "cpu"
    nnodes = 1
    tp = 1
    expected_handoff = "inline"

    def test_same_prompt_reordered_images(self):
        # same text, shape and spans, different identities and feature order
        prompt = (
            f"<|im_start|>user\nImage A: {VISION_BLOCK}\nImage B: {VISION_BLOCK}\n"
            "What color is image B? Answer with one word.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        red = solid_image_data_url(rgb=(255, 0, 0))
        blue = solid_image_data_url(rgb=(0, 0, 255))
        before = self.transport_stats()
        for images, expected in (([red, blue], "blue"), ([blue, red], "red")):
            with self.subTest(second=expected):
                text = self.generate(prompt, images, max_new_tokens=8)
                self.assertEqual(text.strip().rstrip("."), expected)
        after = self.transport_stats()
        self.assertEqual(after["inline_features"] - before["inline_features"], 4)
        self.assertEqual(after["copies"], before["copies"])


if __name__ == "__main__":
    unittest.main(verbosity=3)
