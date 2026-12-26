"""Cover --enable-token-space-processor on Ascend with a Qwen2.5-VL model.

``Qwen2_5_VLForConditionalGeneration`` is registered for token-space processing,
so the flag must switch the multimodal preprocessor without changing what the
server answers. The rejection together with encoder disaggregation lives in
``test_npu_new_args_validation.py``.
"""

import unittest

import requests

from sglang.test.ascend.npu_new_args_test_utils import (
    NPU_SERVER_ENV,
    NPU_VLM_ARGS,
    QWEN2_5_VL_3B,
    chat_with_image,
    png_data_url,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=800, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=800, suite="nightly-acc-test-4-npu-a5", nightly=True)


class TestNpuTokenSpaceProcessor(CustomTestCase):
    def _launch(self, extra_args):
        return popen_launch_server(
            QWEN2_5_VL_3B,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=NPU_VLM_ARGS + extra_args,
            env=NPU_SERVER_ENV,
        )

    def _server_info(self):
        response = requests.get(DEFAULT_URL_FOR_TEST + "/get_server_info", timeout=60)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _ask(self, image_url):
        response = chat_with_image(
            DEFAULT_URL_FOR_TEST,
            QWEN2_5_VL_3B,
            image_url,
            text="Name the main color of the image. Only give the English color name.",
            max_tokens=16,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_token_space_matches_legacy_processor(self):
        image_url = png_data_url()
        results = {}
        for token_space in (False, True):
            extra_args = ["--enable-token-space-processor"] if token_space else []
            process = self._launch(extra_args)
            try:
                info = self._server_info()
                self.assertEqual(info["enable_token_space_processor"], token_space)
                results[token_space] = self._ask(image_url)
            finally:
                terminate_and_kill_process_tree(process)

        legacy, token_space = results[False], results[True]
        self.assertEqual(
            legacy["choices"][0]["message"]["content"],
            token_space["choices"][0]["message"]["content"],
        )
        self.assertEqual(legacy["usage"], token_space["usage"])


if __name__ == "__main__":
    unittest.main()
