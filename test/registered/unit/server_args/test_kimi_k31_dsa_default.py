# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Kimi-K3.1's default DSA backend on SM100.

prims_ts is the default on SM100/103/107, except where only flashmla_kv is
admitted: HiSparse and the unified memory pool.

    python -m pytest test/registered/unit/server_args/test_kimi_k31_dsa_default.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups import overrides
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _platform(device_sm: int, *, is_sm100: bool = True) -> SimpleNamespace:
    return SimpleNamespace(is_hip=False, is_sm100=is_sm100, device_sm=device_sm)


def _view(**fields) -> SimpleNamespace:
    defaults = dict(
        dsa_prefill_backend=None,
        dsa_decode_backend=None,
        enable_hisparse=False,
        enable_unified_memory=False,
    )
    return SimpleNamespace(**{**defaults, **fields})


class TestKimiK31DefaultDsaBackend(CustomTestCase):
    def _resolve(self, view, platform) -> dict:
        with patch.object(overrides, "get_platform", return_value=platform):
            return overrides._kimi_k31_dsa_backends(view)

    def test_sm100_defaults_to_prims_ts(self):
        for sm in (100, 103, 107):
            with self.subTest(sm=sm):
                self.assertEqual(
                    self._resolve(_view(), _platform(sm)),
                    {
                        "dsa_prefill_backend": "prims_ts",
                        "dsa_decode_backend": "prims_ts",
                    },
                )

    def test_unified_memory_defaults_to_flashmla_kv(self):
        self.assertEqual(
            self._resolve(_view(enable_unified_memory=True), _platform(103)),
            {
                "dsa_prefill_backend": "flashmla_kv",
                "dsa_decode_backend": "flashmla_kv",
            },
        )

    def test_hisparse_defaults_to_flashmla_kv(self):
        self.assertEqual(
            self._resolve(_view(enable_hisparse=True), _platform(100)),
            {
                "dsa_prefill_backend": "flashmla_kv",
                "dsa_decode_backend": "flashmla_kv",
            },
        )

    def test_non_sm100_defaults_to_flashmla_kv(self):
        self.assertEqual(
            self._resolve(_view(), _platform(90, is_sm100=False)),
            {
                "dsa_prefill_backend": "flashmla_kv",
                "dsa_decode_backend": "flashmla_kv",
            },
        )

    def test_explicit_backend_is_kept_under_unified_memory(self):
        # The default only fills unset fields; an explicit choice is left to
        # the unified-memory gate to accept or refuse.
        self.assertEqual(
            self._resolve(
                _view(enable_unified_memory=True, dsa_decode_backend="trtllm"),
                _platform(100),
            ),
            {"dsa_prefill_backend": "trtllm"},
        )


if __name__ == "__main__":
    unittest.main()
