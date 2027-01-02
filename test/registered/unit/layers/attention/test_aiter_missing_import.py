"""AITER backend without the aiter package: fail fast at construction.

Regression test for sgl-project/sglang#54722: selecting
--attention-backend aiter without aiter installed used to start the engine
and die with a NameError on the first forward pass. Constructing the backend
must now raise an ImportError with an actionable message instead.
"""

import importlib.util
import unittest

from sglang.srt.layers.attention import aiter_backend
from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_AITER_MISSING = importlib.util.find_spec("aiter") is None


class TestAiterImportErrorFlag(CustomTestCase):
    def test_import_error_flag_matches_package_presence(self):
        # The module records the aiter import outcome so the backend can
        # fail fast at construction instead of at the first forward pass.
        self.assertEqual(
            aiter_backend._AITER_IMPORT_ERROR is None,
            not _AITER_MISSING,
        )


@unittest.skipUnless(_AITER_MISSING, "requires the aiter package to be absent")
class TestAiterBackendMissingImport(CustomTestCase):
    def test_module_imports_without_aiter(self):
        # The module must still import so the failure surfaces at backend
        # construction, not at import time.
        self.assertIsNotNone(aiter_backend._AITER_IMPORT_ERROR)
        self.assertIsInstance(aiter_backend._AITER_IMPORT_ERROR, ImportError)
        self.assertIsNone(aiter_backend.mha_batch_prefill_func)
        self.assertIsNone(aiter_backend.paged_attention_ragged)
        self.assertIsNone(aiter_backend.unified_attention)
        self.assertFalse(aiter_backend._unified_attention_has_equal_seqlen_q)

    def test_backend_construction_raises_import_error(self):
        # The guard runs before any model_runner attribute is touched, so a
        # bare stub runner is enough to reach it.
        with self.assertRaisesRegex(ImportError, "aiter"):
            AiterAttnBackend(object())


if __name__ == "__main__":
    unittest.main()
