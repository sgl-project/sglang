"""NPU attention backends whose out-of-graph prep reads host lengths keep the
metadata glue graph eager."""

import unittest

from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (
    AscendDSAAttnBackend,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestNpuGlueGraphEagerMetadata(CustomTestCase):
    def test_host_sized_page_table_backends_require_eager_metadata(self):
        for backend_cls in (AscendAttnBackend, AscendDSAAttnBackend):
            with self.subTest(backend=backend_cls.__name__):
                backend = backend_cls.__new__(backend_cls)
                self.assertTrue(backend.requires_eager_metadata)
                self.assertTrue(backend.requires_eager_metadata_for(None))


if __name__ == "__main__":
    unittest.main()
