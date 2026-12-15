"""NCCL variables the engine forces for a server flag. CPU only."""

import os
import unittest
from unittest.mock import patch

from sglang.srt.entrypoints.engine import _force_nccl_env
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestForceNcclEnv(CustomTestCase):
    def test_replacing_a_launcher_value_warns(self):
        """--enable-symm-mem must not replace an explicit NCCL_CUMEM_ENABLE=0
        silently: NCCL then runs with cuMem on although the launcher disabled it."""
        with patch.dict(os.environ, {"NCCL_CUMEM_ENABLE": "0"}):
            with self.assertLogs("sglang.srt.entrypoints.engine", "WARNING") as logs:
                _force_nccl_env("NCCL_CUMEM_ENABLE", "1", reason="--enable-symm-mem")
            self.assertEqual(os.environ["NCCL_CUMEM_ENABLE"], "1")
        self.assertIn("NCCL_CUMEM_ENABLE=0", logs.output[0])

    def test_unset_or_matching_value_does_not_warn(self):
        for previous in (None, "1"):
            with self.subTest(previous=previous), patch.dict(os.environ):
                os.environ.pop("NCCL_CUMEM_ENABLE", None)
                if previous is not None:
                    os.environ["NCCL_CUMEM_ENABLE"] = previous
                with self.assertNoLogs("sglang.srt.entrypoints.engine", "WARNING"):
                    _force_nccl_env(
                        "NCCL_CUMEM_ENABLE", "1", reason="--enable-symm-mem"
                    )
                self.assertEqual(os.environ["NCCL_CUMEM_ENABLE"], "1")


if __name__ == "__main__":
    unittest.main()
