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
"""Split prefill/decode MLA backends get the same startup validation as the
base backend: a prefill-only trtllm_mla/flashmla must not bypass the
Blackwell/kv-cache-dtype checks or the page-size snap."""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.overrides import (
    _backend_snapped_page_size,
    _mla_kv_cache_dtype_checks,
)
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _view(**overrides):
    fields = {
        "attention_backend": "triton",
        "prefill_attention_backend": None,
        "decode_attention_backend": None,
        "speculative_draft_attention_backend": None,
        "kv_cache_dtype": "auto",
        "page_size": 16,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestSplitBackendMlaValidation(unittest.TestCase):
    def test_prefill_trtllm_mla_rejected_off_blackwell(self):
        view = _view(
            prefill_attention_backend="trtllm_mla",
            decode_attention_backend="triton",
        )
        with (
            override_platform(is_blackwell=False),
            self.assertRaisesRegex(ValueError, "only supported on Blackwell"),
        ):
            _mla_kv_cache_dtype_checks(view)

    def test_prefill_trtllm_mla_rejects_fp8_e5m2_kv_cache(self):
        view = _view(
            prefill_attention_backend="trtllm_mla",
            decode_attention_backend="triton",
            kv_cache_dtype="fp8_e5m2",
        )
        with (
            override_platform(is_blackwell=True),
            self.assertRaisesRegex(ValueError, "only supports kv-cache-dtype"),
        ):
            _mla_kv_cache_dtype_checks(view)

    def test_prefill_trtllm_mla_accepts_fp8_e4m3_on_blackwell(self):
        view = _view(
            prefill_attention_backend="trtllm_mla",
            decode_attention_backend="triton",
            kv_cache_dtype="fp8_e4m3",
        )
        with override_platform(is_blackwell=True):
            self.assertEqual(_mla_kv_cache_dtype_checks(view), {})

    def test_prefill_mla_backends_snap_page_size(self):
        for backend in ("trtllm_mla", "flashmla"):
            view = _view(
                prefill_attention_backend=backend,
                decode_attention_backend="triton",
                page_size=16,
            )
            self.assertEqual(_backend_snapped_page_size(view), 64, backend)


if __name__ == "__main__":
    unittest.main()
