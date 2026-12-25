"""Cover --startup-weight-load-mode (serial | overlap) on Ascend.

``overlap`` stages checkpoint files while the device graphs are captured and
commits the real weights afterwards. It is supported on NPU, but only with
graph capture enabled and a whitelisted native architecture (Qwen3 here). The
startup rejection when graphs are disabled lives in
``test_npu_new_args_validation.py``.
"""

import tempfile
import unittest

import requests

from sglang.test.ascend.npu_new_args_test_utils import (
    NPU_SERVER_ENV,
    QWEN3_0_6B,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=600, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=600, suite="nightly-acc-test-4-npu-a5", nightly=True)

# Decode graph capture must stay enabled for `overlap`; the prefill graph is
# disabled because tc_piecewise prefill graphs are not supported by the mode.
BASE_ARGS = [
    "--attention-backend",
    "ascend",
    "--sampling-backend",
    "pytorch",
    "--dtype",
    "bfloat16",
    "--mem-fraction-static",
    "0.5",
    "--context-length",
    "2048",
    "--max-total-tokens",
    "4096",
    "--cuda-graph-max-bs-decode",
    "1",
    "--disable-prefill-cuda-graph",
]

SERIAL_MARKER = "Load weight end. elapsed="
OVERLAP_MARKER = "Load weight end. Committed real weights after CUDA graph capture"
GRAPH_CAPTURE_END_MARKER = "NPU graph end."


class TestNpuStartupWeightLoadMode(CustomTestCase):
    def _launch(self, mode):
        stdout = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
        stderr = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
        process = popen_launch_server(
            QWEN3_0_6B,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=BASE_ARGS + ["--startup-weight-load-mode", mode],
            env=NPU_SERVER_ENV,
            return_stdout_stderr=(stdout, stderr),
        )
        return process, stdout, stderr

    @staticmethod
    def _read_logs(*files):
        text = ""
        for handle in files:
            handle.flush()
            with open(handle.name, encoding="utf-8", errors="replace") as reader:
                text += reader.read()
        return text

    def _server_info(self):
        response = requests.get(DEFAULT_URL_FOR_TEST + "/get_server_info", timeout=60)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _generate(self):
        response = requests.post(
            DEFAULT_URL_FOR_TEST + "/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 16,
                    "ignore_eos": True,
                },
            },
            timeout=180,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_serial_and_overlap_produce_identical_output(self):
        results = {}
        logs = {}
        for mode in ("serial", "overlap"):
            process, stdout, stderr = self._launch(mode)
            try:
                info = self._server_info()
                self.assertEqual(info["startup_weight_load_mode"], mode)
                results[mode] = self._generate()
                logs[mode] = self._read_logs(stdout, stderr)
            finally:
                terminate_and_kill_process_tree(process)
                stdout.close()
                stderr.close()

        serial, overlap = results["serial"], results["overlap"]
        self.assertEqual(serial["text"], overlap["text"])
        self.assertEqual(
            serial["meta_info"]["prompt_tokens"],
            overlap["meta_info"]["prompt_tokens"],
        )
        self.assertEqual(
            serial["meta_info"]["completion_tokens"],
            overlap["meta_info"]["completion_tokens"],
        )

        # serial commits the weights before graph capture.
        self.assertIn(SERIAL_MARKER, logs["serial"])
        self.assertNotIn(OVERLAP_MARKER, logs["serial"])

        # overlap commits the weights after the NPU graphs are captured.
        self.assertIn(OVERLAP_MARKER, logs["overlap"])
        capture_end = logs["overlap"].rfind(GRAPH_CAPTURE_END_MARKER)
        self.assertGreater(
            capture_end,
            -1,
            f"no '{GRAPH_CAPTURE_END_MARKER}' line in the overlap startup log",
        )
        self.assertGreater(
            logs["overlap"].index(OVERLAP_MARKER),
            capture_end,
            "overlap committed the weights before graph capture finished",
        )


if __name__ == "__main__":
    unittest.main()
