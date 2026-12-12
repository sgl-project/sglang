"""Image startup warmup eligibility shared by the HTTP and Rust frontends."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.entrypoints import http_server
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestImageWarmup(CustomTestCase):
    def test_encoder_replay_warms_images_on_cuda(self):
        """A CUDA replay server should warm the image path it accepts."""
        model_info = {"has_image_understanding": True}
        disagg = SimpleNamespace(language_only=False, language_model_only=False)
        features = SimpleNamespace(enable_encoder_swa_bounded_replay=True)
        with (
            patch.object(http_server, "get_disagg", return_value=disagg),
            patch.object(
                http_server, "get_exec", return_value=SimpleNamespace(features=features)
            ),
            patch.object(http_server, "is_mps", return_value=False),
        ):
            with override_platform(is_cuda=True):
                self.assertTrue(http_server._is_vlm_warmup_model(model_info))
            with override_platform(is_cuda=False):
                self.assertFalse(http_server._is_vlm_warmup_model(model_info))
                features.enable_encoder_swa_bounded_replay = False
                self.assertTrue(http_server._is_vlm_warmup_model(model_info))

    def test_language_only_worker_keeps_text_warmup(self):
        model_info = {"has_image_understanding": True}
        with (
            patch.object(
                http_server,
                "get_disagg",
                return_value=SimpleNamespace(
                    language_only=True, language_model_only=False
                ),
            ),
            override_platform(is_cuda=True),
        ):
            self.assertFalse(http_server._is_vlm_warmup_model(model_info))


if __name__ == "__main__":
    unittest.main()
