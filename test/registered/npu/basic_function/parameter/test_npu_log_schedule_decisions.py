import os
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import QWEN3_0_6B_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=180, suite="full-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=180, suite="extra-b-test-1-npu-a3")


class TestNpuLogScheduleDecisions(CustomTestCase):
    """Verify --log-schedule-decisions prints per-pass prefill scheduling logs on NPU.

    [Test Category] Parameter
    [Test Target] --log-schedule-decisions
    """

    model = QWEN3_0_6B_WEIGHTS_PATH

    def test_log_schedule_decisions(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = os.path.join(tmp_dir, "stdout.log")
            err_path = os.path.join(tmp_dir, "stderr.log")
            out_log = open(out_path, "w+", encoding="utf-8")
            err_log = open(err_path, "w+", encoding="utf-8")
            process = None
            try:
                other_args = [
                    "--attention-backend",
                    "ascend",
                    "--mem-fraction-static",
                    "0.8",
                    "--disable-decode-cuda-graph",
                    "--disable-prefill-cuda-graph",
                    "--log-schedule-decisions",
                    "--max-running-requests",
                    "2",
                    "--disable-radix-cache",
                ]
                process = popen_launch_server(
                    self.model,
                    DEFAULT_URL_FOR_TEST,
                    timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                    other_args=other_args,
                    return_stdout_stderr=(out_log, err_log),
                )

                def send_request(idx):
                    return requests.post(
                        f"{DEFAULT_URL_FOR_TEST}/generate",
                        json={
                            "text": f"Count from {idx} to {idx + 3}:",
                            "sampling_params": {
                                "temperature": 0,
                                "max_new_tokens": 16,
                            },
                        },
                        timeout=120,
                    )

                with ThreadPoolExecutor(max_workers=4) as executor:
                    responses = list(executor.map(send_request, range(4)))
                for resp in responses:
                    self.assertEqual(resp.status_code, 200, resp.text)

                out_log.flush()
                err_log.flush()
                out_log.seek(0)
                err_log.seek(0)
                log_content = out_log.read() + "\n" + err_log.read()

                pattern = re.compile(
                    r"Schedule prefill: #picked=(\d+), #left-in-queue=(\d+), "
                    r"#running=(\d+), #preempted=(\d+), kv-free-tokens=(\d+), "
                    r"kv-evictable-tokens=(\d+), picked-rids=\["
                )
                matches = pattern.findall(log_content)
                self.assertTrue(
                    matches,
                    "Expected a `Schedule prefill:` log line with both queue and KV fields, "
                    f"got log tail:\n{log_content[-2000:]}",
                )
                self.assertTrue(
                    any(int(m[0]) > 0 for m in matches),
                    f"Expected at least one pass with #picked>0, got matches={matches}",
                )
            finally:
                if process is not None:
                    kill_process_tree(process.pid)
                out_log.close()
                err_log.close()


if __name__ == "__main__":
    unittest.main()
