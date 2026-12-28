"""Cover --disaggregation-decode-retraction-backup on the Ascend PD path.

Supported values are ``cpu_tensor``, ``host_pool`` and ``none``. Decode
retraction under memory pressure is forced through ``SGLANG_TEST_RETRACT``:
with a backup the retracted request is restored and still finishes, with
``none`` it is aborted with HTTP 503 ("Retracted under decode memory pressure
without a KV backup. Retry later.").
"""

import unittest
from concurrent.futures import ThreadPoolExecutor

from sglang.test.ascend.npu_new_args_test_utils import NPU_PD_ARGS, NpuPDServerMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)

register_npu_ci(est_time=600, suite="nightly-test-4-npu-a3", nightly=True)
register_npu_ci(est_time=600, suite="nightly-acc-test-4-npu-a5", nightly=True)

# Force a decode retraction every N scheduler steps so the backup path runs.
RETRACT_ENV = {
    "SGLANG_TEST_RETRACT": "1",
    "SGLANG_TEST_RETRACT_INTERVAL": "8",
}

# Logged by the decode scheduler whenever the forced retraction fires.
FORCED_RETRACTION_MARKER = "Testing retraction."

NO_BACKUP_MESSAGE = "without a KV backup"


class _RetractionBackupBase(NpuPDServerMixin, PDDisaggregationServerBase):
    """Shared request helpers; subclasses own the test methods."""

    request_timeout = 300
    expected_backup = None
    extra_prefill_args = NPU_PD_ARGS
    decode_env_extra = RETRACT_ENV
    # Capture the decode log so tests can prove the forced retraction ran.
    capture_per_side_logs = True

    def _assert_forced_retraction_happened(self):
        log = self._decode_stdout_buf.getvalue() + self._decode_stderr_buf.getvalue()
        self.assertIn(
            FORCED_RETRACTION_MARKER,
            log,
            "SGLANG_TEST_RETRACT never forced a decode retraction",
        )

    def _run_requests(self, count=4):
        def send(index):
            return self.generate(
                f"Request {index}: explain why the sky is blue in detail. " * 4,
                max_new_tokens=96,
            )

        with ThreadPoolExecutor(max_workers=count) as executor:
            responses = list(executor.map(send, range(count)))
        return [(response.status_code, response.text) for response in responses]

    def _assert_backup_reported(self):
        info = self.get_server_info(self.decode_url)
        self.assertEqual(
            info["disaggregation_decode_retraction_backup"], self.expected_backup
        )


class TestNpuPdRetractionBackupCpuTensor(_RetractionBackupBase):
    expected_backup = "cpu_tensor"
    extra_decode_args = NPU_PD_ARGS + [
        "--num-reserved-decode-tokens",
        "64",
        "--disaggregation-decode-retraction-backup",
        "cpu_tensor",
    ]

    def test_backup_reported_by_decode(self):
        self._assert_backup_reported()

    def test_requests_survive_forced_retraction(self):
        for status, text in self._run_requests():
            self.assertEqual(status, 200, text)
        # Without this marker the 200s above could come from a run in which
        # the forced retraction never actually happened.
        self._assert_forced_retraction_happened()
        self.assert_engines_healthy()


class TestNpuPdRetractionBackupHostPool(_RetractionBackupBase):
    expected_backup = "host_pool"
    extra_decode_args = NPU_PD_ARGS + [
        "--num-reserved-decode-tokens",
        "64",
        "--disaggregation-decode-retraction-backup",
        "host_pool",
    ]

    def test_backup_reported_by_decode(self):
        self._assert_backup_reported()

    def test_requests_survive_forced_retraction(self):
        for status, text in self._run_requests():
            self.assertEqual(status, 200, text)
        # Without this marker the 200s above could come from a run in which
        # the forced retraction never actually happened.
        self._assert_forced_retraction_happened()
        self.assert_engines_healthy()


class TestNpuPdRetractionBackupNone(_RetractionBackupBase):
    expected_backup = "none"
    extra_decode_args = NPU_PD_ARGS + [
        "--num-reserved-decode-tokens",
        "64",
        "--disaggregation-decode-retraction-backup",
        "none",
    ]

    def test_backup_reported_by_decode(self):
        self._assert_backup_reported()

    def test_retraction_without_backup_aborts_request(self):
        aborted = 0
        for status, text in self._run_requests(count=6):
            self.assertIn(status, (200, 503), text)
            if status == 503:
                self.assertIn(NO_BACKUP_MESSAGE, text)
                aborted += 1
        self.assertGreater(
            aborted,
            0,
            "forced decode retraction never aborted a request without a backup",
        )
        self.assert_engines_healthy()


if __name__ == "__main__":
    unittest.main()
