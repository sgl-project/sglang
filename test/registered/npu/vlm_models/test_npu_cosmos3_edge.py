"""Run the Cosmos3-Edge Reasoner on four Ascend A3 devices.

Uses the image_url + text request pattern from the CUDA vision tests in
registered/vlm/test_vision_openai_server_a.py and sglang.test.vlm_utils.
The two versioned local JPEGs have different subjects but use the same question,
so dropping the image prevents a text-only model from satisfying both labels.
"""

import json
import os
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "manual" / "ascend"))
from cosmos3_edge_accuracy import MODEL, REVISION, record, summarize

register_npu_ci(est_time=400, suite="full-test-4-npu-a3", nightly=True)


class TestNPUCosmos3Edge(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        process = popen_launch_server(
            os.environ.get("COSMOS3_EDGE_MODEL_PATH", MODEL),
            base_url=cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--model-type",
                "llm",
                "--revision",
                REVISION,
                "--enable-multimodal",
                "--attention-backend",
                "ascend",
                "--mm-attention-backend",
                "ascend_attn",
                "--mem-fraction-static",
                "0.50",
                "--tp-size",
                "4",
                "--dtype",
                "bfloat16",
                "--context-length",
                "8192",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
            ],
        )
        cls.addClassCleanup(terminate_and_kill_process_tree, process)

    def test_image_text_sequence(self):
        capture = record(self.base_url, device="npu")
        if path := os.environ.get("COSMOS3_EDGE_REPORT"):
            Path(path).write_text(
                json.dumps(capture, indent=2) + "\n", encoding="utf-8"
            )
        result = summarize(capture)
        print(json.dumps(result, indent=2))
        self.assertTrue(result["passed"], result)


if __name__ == "__main__":
    unittest.main()
