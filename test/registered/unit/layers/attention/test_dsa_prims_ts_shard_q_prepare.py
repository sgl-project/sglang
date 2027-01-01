import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.attention import dsa_backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestDSAPrimsTSShardQPrepare(CustomTestCase):
    def runs_plain_extend(self, mode, *, role_switch=False):
        disagg = SimpleNamespace(
            disaggregation_mode=mode, enable_pd_role_switch=role_switch
        )
        with patch.object(dsa_backend, "get_disagg", lambda: disagg):
            return dsa_backend._worker_runs_plain_extend()

    def test_decode_worker_skips_prefill_only_kernels(self):
        self.assertFalse(self.runs_plain_extend("decode"))

    def test_other_workers_prepare(self):
        for mode in ("null", "prefill"):
            with self.subTest(mode=mode):
                self.assertTrue(self.runs_plain_extend(mode))

    def test_role_switching_decode_worker_prepares(self):
        self.assertTrue(self.runs_plain_extend("decode", role_switch=True))


if __name__ == "__main__":
    unittest.main()
