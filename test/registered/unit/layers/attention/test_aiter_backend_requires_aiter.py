"""AITER backend fails at construction, not at the first forward, without aiter."""

import unittest
from unittest.mock import patch

from sglang.srt.layers.attention import aiter_backend
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _PastGuard(Exception):
    pass


class TestAiterBackendRequiresAiter(CustomTestCase):
    def test_raises_actionable_error_when_aiter_is_missing(self):
        cause = ImportError("No module named 'aiter'")
        with patch.object(aiter_backend, "_AITER_IMPORT_ERROR", cause):
            with self.assertRaises(ImportError) as ctx:
                aiter_backend.AiterAttnBackend(model_runner=None)

        self.assertIn("attention_backend='aiter'", str(ctx.exception))
        self.assertIn("--attention-backend", str(ctx.exception))
        self.assertIs(ctx.exception.__cause__, cause)

    def test_guard_is_inert_when_aiter_imported(self):
        with (
            patch.object(aiter_backend, "_AITER_IMPORT_ERROR", None),
            patch.object(AttentionBackend, "__init__", side_effect=_PastGuard),
        ):
            with self.assertRaises(_PastGuard):
                aiter_backend.AiterAttnBackend(model_runner=None)


if __name__ == "__main__":
    unittest.main()
