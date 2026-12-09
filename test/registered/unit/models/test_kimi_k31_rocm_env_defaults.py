"""Kimi-K3.1's gfx950 env defaults must turn on the gates they name and keep a user's choice."""

import os
import unittest
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.models.kimi_k3_amd.env_defaults import (
    apply_kimi_k31_rocm_env_defaults,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_ROW_SHARDED = (
    envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT,
    envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM,
)


class TestKimiK31RocmEnvDefaults(CustomTestCase):
    def _apply(self, **user_env):
        # a set AITER_CONFIG_GEMM_BF16 skips installing the tuned GEMM table
        env = {"AITER_CONFIG_GEMM_BF16": "unset-by-test", **user_env}
        with patch.dict(os.environ, env):
            for gate in _ROW_SHARDED:
                if gate.name not in user_env:
                    os.environ.pop(gate.name, None)
            apply_kimi_k31_rocm_env_defaults()
            return [gate.get() for gate in _ROW_SHARDED]

    def test_row_sharded_prefill_is_on_by_default(self):
        """A misspelled name would set a variable no gate reads."""
        self.assertEqual(self._apply(), [True, True])

    def test_user_setting_wins(self):
        user = {gate.name: "0" for gate in _ROW_SHARDED}
        self.assertEqual(self._apply(**user), [False, False])


if __name__ == "__main__":
    unittest.main()
